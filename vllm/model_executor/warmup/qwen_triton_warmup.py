# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm up Qwen Triton kernels from the loaded model's compile keys."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)

_QWEN_MODEL_TYPES = frozenset(
    {
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4_exp",
        "qwen4_moe",
        "qwen4_exp_text",
        "qwen4_moe_text",
    }
)

# Covers L=1 constexpr, non-divisible runtime L, and divisible runtime L.
_FLA_POST_CONV_WARMUP_LENGTHS = (1, 2, 16)


@dataclass(frozen=True, slots=True)
class _QwenGDNWarmupConfig:
    h: int
    hv: int
    k: int
    v: int
    conv_kernel_size: int
    conv_state: torch.Tensor
    conv_dtype: torch.dtype
    norm_weight_dtype: torch.dtype
    norm_before_gate: bool
    norm_activation: str
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    state_stride_token: int
    state_dtype: torch.dtype
    fused_spec_decode: bool = False
    # The FlashInfer prefill takes exp(g) straight from fused_post_conv_prep.
    post_conv_g_exp: bool = False

    @property
    def conv_dim(self) -> int:
        return 2 * self.h * self.k + self.hv * self.v


def _is_non_empty_tensor(value: object) -> bool:
    return isinstance(value, torch.Tensor) and value.numel() > 0


def _is_qwen_gdn_layer(module: object) -> bool:
    return all(
        hasattr(module, attr)
        for attr in (
            "num_k_heads",
            "num_v_heads",
            "head_k_dim",
            "head_v_dim",
            "conv_kernel_size",
            "tp_size",
            "kv_cache",
            "norm",
            "A_log",
            "dt_bias",
        )
    )


def _iter_qwen_gdn_layers(static_forward_context: object):
    if not isinstance(static_forward_context, dict):
        return

    for module in static_forward_context.values():
        if _is_qwen_gdn_layer(module):
            yield module


def _split_qwen_gdn_cache(kv_cache: object) -> tuple[torch.Tensor, torch.Tensor] | None:
    if isinstance(kv_cache, (list, tuple)) and len(kv_cache) >= 2:
        conv_cache, ssm_state = kv_cache[:2]
        if _is_non_empty_tensor(conv_cache) and _is_non_empty_tensor(ssm_state):
            return conv_cache, ssm_state

    if isinstance(kv_cache, torch.Tensor) and kv_cache.size(0) >= 2:
        conv_cache = kv_cache[0]
        ssm_state = kv_cache[1]
        if _is_non_empty_tensor(conv_cache) and _is_non_empty_tensor(ssm_state):
            return conv_cache, ssm_state
    return None


def _qwen_gdn_warmup_config(
    static_forward_context: object,
) -> _QwenGDNWarmupConfig | None:
    found_layer = False
    for layer in _iter_qwen_gdn_layers(static_forward_context):
        found_layer = True
        cache_tensors = _split_qwen_gdn_cache(getattr(layer, "kv_cache", None))
        if cache_tensors is None:
            continue

        conv_cache, ssm_state = cache_tensors
        from vllm.model_executor.layers.mamba.mamba_utils import (
            is_conv_state_dim_first,
        )

        conv_state = (
            conv_cache if is_conv_state_dim_first() else conv_cache.transpose(-1, -2)
        )
        tp_size = int(layer.tp_size)
        h = int(layer.num_k_heads) // tp_size
        hv = int(layer.num_v_heads) // tp_size
        norm = layer.norm

        return _QwenGDNWarmupConfig(
            h=h,
            hv=hv,
            k=int(layer.head_k_dim),
            v=int(layer.head_v_dim),
            conv_kernel_size=int(layer.conv_kernel_size),
            conv_state=conv_state,
            conv_dtype=conv_state.dtype,
            norm_weight_dtype=norm.weight.dtype,
            norm_before_gate=bool(norm.norm_before_gate),
            norm_activation=str(norm.activation),
            a_log=layer.A_log,
            dt_bias=layer.dt_bias,
            state_stride_token=int(ssm_state.stride(0)),
            state_dtype=ssm_state.dtype,
            fused_spec_decode=bool(
                getattr(layer, "enable_fused_gdn_spec_decode", False)
            ),
            post_conv_g_exp=getattr(layer, "gdn_prefill_backend", None) == "flashinfer",
        )

    if found_layer:
        logger.info("Skipping Qwen GDN Triton warmup: no bound Qwen GDN cache found.")
    else:
        logger.info("Skipping Qwen GDN Triton warmup: no Qwen GDN layer found.")
    return None


def _warm_gated_rms_norm_kernel(
    device: torch.device,
    config: _QwenGDNWarmupConfig,
    max_num_tokens: int,
    x_dtype: torch.dtype,
) -> None:
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        warmup_layer_norm_fwd,
    )

    # _rms_norm_gated_cuda: a row per token; RMSNormGated: a row per head.
    fused = config.fused_spec_decode
    warmup_layer_norm_fwd(
        max_num_tokens=max_num_tokens,
        rows_per_token=1 if fused else config.hv,
        groups_per_row=config.hv if fused else 1,
        group_size=config.v,
        x_dtype=x_dtype,
        weight_dtype=config.norm_weight_dtype,
        device=device,
        norm_before_gate=config.norm_before_gate,
        is_rms_norm=True,
        activation=config.norm_activation,
    )


def _warm_causal_conv1d_fwd_kernel(
    device: torch.device, config: _QwenGDNWarmupConfig
) -> None:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_fn,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

    x_storage = torch.empty(
        (1, config.conv_dim), dtype=config.conv_dtype, device=device
    )
    x = x_storage.t()
    weight = torch.empty(
        (config.conv_dim, config.conv_kernel_size),
        dtype=config.conv_dtype,
        device=device,
    )
    cache_indices = torch.full((1,), NULL_BLOCK_ID, dtype=torch.int32, device=device)
    has_initial_state = torch.empty(1, dtype=torch.bool, device=device)
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)

    causal_conv1d_fn(
        x,
        weight,
        None,
        config.conv_state,
        query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation="silu",
        pad_slot_id=PAD_SLOT_ID,
        null_block_id=NULL_BLOCK_ID,
        metadata=None,
        validate_data=False,
    )


def _warm_fused_post_conv_kernel(
    device: torch.device, config: _QwenGDNWarmupConfig
) -> None:
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (  # noqa: E501
        fused_post_conv_prep,
    )

    qkv_dim = 2 * config.h * config.k + config.hv * config.v
    for length in _FLA_POST_CONV_WARMUP_LENGTHS:
        conv_output = torch.empty(
            (length, qkv_dim), dtype=config.conv_dtype, device=device
        )
        a = torch.empty((length, config.hv), dtype=config.conv_dtype, device=device)
        b = torch.empty_like(a)

        fused_post_conv_prep(
            conv_output,
            a,
            b,
            config.a_log,
            config.dt_bias,
            config.h,
            config.k,
            config.v,
            apply_l2norm=True,
            output_g_exp=config.post_conv_g_exp,
        )


def _warm_fused_sigmoid_gating_delta_rule_update_kernel(
    device: torch.device,
    config: _QwenGDNWarmupConfig,
) -> None:
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update,
    )

    q = torch.empty((1, 1, config.h, config.k), dtype=config.conv_dtype, device=device)
    k = torch.empty_like(q)
    v = torch.empty((1, 1, config.hv, config.v), dtype=config.conv_dtype, device=device)
    a = torch.empty((1, 1, config.hv), dtype=config.conv_dtype, device=device)
    b = torch.empty_like(a)
    state = torch.empty(
        (1, config.state_stride_token),
        dtype=config.state_dtype,
        device=device,
    )
    cu_seqlens = torch.tensor([0, 1], dtype=torch.int32, device=device)
    ssm_state_indices = torch.empty((1, 1), dtype=torch.int32, device=device)
    ssm_state_indices.zero_()

    fused_sigmoid_gating_delta_rule_update(
        A_log=config.a_log,
        a=a,
        b=b,
        dt_bias=config.dt_bias,
        q=q,
        k=k,
        v=v,
        beta=1.0,
        threshold=20.0,
        initial_state=state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        use_qk_l2norm_in_kernel=True,
        is_kda=False,
    )


def _warm_fused_gdn_decode_post_conv_mtp_kernel(
    device: torch.device,
    config: _QwenGDNWarmupConfig,
    x_dtype: torch.dtype,
    num_spec_tokens: int,
    max_num_reqs: int,
) -> None:
    """Compile the ROCm Triton MTP decode kernels for every V tile size the
    request count can select, with the layer's packed QKVZ/BA layouts so the
    stride specializations match serving."""
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (  # noqa: E501
        fused_gdn_decode_post_conv_mtp_triton,
    )
    from vllm.utils.platform_utils import num_compute_units

    num_cus = num_compute_units(device.index)
    # Smallest request counts that select BV = 32, 64 and V (see the wrapper).
    request_counts = sorted({1, -(-num_cus // config.hv), 4 * num_cus // config.hv + 1})
    tokens_per_req = num_spec_tokens + 1
    norm_weight = torch.ones(config.v, dtype=config.norm_weight_dtype, device=device)
    state = torch.zeros(
        2 * config.state_stride_token, dtype=config.state_dtype, device=device
    ).as_strided(
        (2, config.hv, config.v, config.k),
        (config.state_stride_token, config.v * config.k, config.k, 1),
    )
    for num_reqs in request_counts:
        if num_reqs > max_num_reqs:
            continue
        num_tokens = num_reqs * tokens_per_req
        mixed_qkvz = torch.zeros(
            (num_tokens, config.conv_dim + config.hv * config.v),
            dtype=x_dtype,
            device=device,
        )
        mixed_qkv, output_gate = mixed_qkvz.split(
            [config.conv_dim, config.hv * config.v], dim=-1
        )
        ba = torch.zeros((num_tokens, 2 * config.hv), dtype=x_dtype, device=device)
        b, a = ba.chunk(2, dim=-1)
        fused_gdn_decode_post_conv_mtp_triton(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=config.a_log,
            dt_bias=config.dt_bias,
            state_indices=torch.zeros(
                (num_reqs, tokens_per_req), dtype=torch.int32, device=device
            ),
            cu_seqlens=torch.arange(
                0,
                num_tokens + 1,
                tokens_per_req,
                dtype=torch.int32,
                device=device,
            ),
            num_accepted_tokens=torch.ones(num_reqs, dtype=torch.int32, device=device),
            state=state,
            output_gate=output_gate.reshape(num_tokens, config.hv, config.v),
            norm_weight=norm_weight,
            out=torch.empty(
                (num_tokens, config.hv, config.v), dtype=x_dtype, device=device
            ),
            scale=config.k**-0.5,
            norm_eps=1e-6,
            output_gate_activation=config.norm_activation,
        )


def _warm_gdn_recoverssm_kernels(
    device: torch.device,
    config: _QwenGDNWarmupConfig,
    x_dtype: torch.dtype,
    num_spec_tokens: int,
    max_num_reqs: int,
) -> None:
    """Compile the GDN RecoverSSM verify, commit, and spec conv1d kernels."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_recoverssm import (
        GDNRecoverSSMCommitContext,
        GDNRecoverSSMRecords,
        fused_gdn_recoverssm_verify,
    )
    from vllm.utils.platform_utils import num_compute_units
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    num_cus = num_compute_units(device.index)
    request_counts = sorted({1, -(-num_cus // config.hv), 4 * num_cus // config.hv + 1})
    max_spec_q = num_spec_tokens + 1
    query_lens = sorted({1, max_spec_q})
    norm_weight = torch.ones(config.v, dtype=config.norm_weight_dtype, device=device)
    state = torch.zeros(
        2 * config.state_stride_token, dtype=config.state_dtype, device=device
    ).as_strided(
        (2, config.hv, config.v, config.k),
        (config.state_stride_token, config.v * config.k, config.k, 1),
    )
    max_warm_reqs = max(
        [n for n in request_counts if n <= max_num_reqs] or [1]
    )
    records = GDNRecoverSSMRecords.allocate(
        max_num_reqs=max_warm_reqs,
        num_k_heads=config.h,
        num_v_heads=config.hv,
        spec_query_len=max_spec_q,
        head_k_dim=config.k,
        head_v_dim=config.v,
        dtype=x_dtype,
        device=device,
    )
    dummy_layer = SimpleNamespace(
        recoverssm_records=records,
        kv_cache=(config.conv_state, state),
    )
    commit_ctx = GDNRecoverSSMCommitContext([dummy_layer], device)

    # Warm spec causal_conv1d_update for K=0 (q=1) and K>0 (q=1+num_spec).
    conv_weight = torch.zeros(
        (config.conv_dim, config.conv_kernel_size),
        dtype=config.conv_dtype,
        device=device,
    )
    for tokens_per_req in query_lens:
        causal_conv1d_update(
            torch.zeros((tokens_per_req, config.conv_dim), dtype=x_dtype, device=device),
            config.conv_state,
            conv_weight,
            None,
            "silu",
            conv_state_indices=torch.full(
                (1,), NULL_BLOCK_ID, dtype=torch.int32, device=device
            ),
            num_accepted_tokens=torch.ones(1, dtype=torch.int32, device=device),
            query_start_loc=torch.tensor(
                [0, tokens_per_req], dtype=torch.int32, device=device
            ),
            max_query_len=tokens_per_req,
            validate_data=False,
        )

    for num_reqs in request_counts:
        if num_reqs > max_num_reqs:
            continue
        state_indices = torch.full(
            (num_reqs, 1), NULL_BLOCK_ID, dtype=torch.int32, device=device
        )
        num_sampled = torch.ones(num_reqs, dtype=torch.int32, device=device)
        req_indices = torch.arange(num_reqs, dtype=torch.int32, device=device)
        for tokens_per_req in query_lens:
            num_tokens = num_reqs * tokens_per_req
            mixed_qkvz = torch.zeros(
                (num_tokens, config.conv_dim + config.hv * config.v),
                dtype=x_dtype,
                device=device,
            )
            mixed_qkv, output_gate = mixed_qkvz.split(
                [config.conv_dim, config.hv * config.v], dim=-1
            )
            ba = torch.zeros((num_tokens, 2 * config.hv), dtype=x_dtype, device=device)
            b, a = ba.chunk(2, dim=-1)
            cu_seqlens = torch.arange(
                0, num_tokens + 1, tokens_per_req, dtype=torch.int32, device=device
            )
            out = torch.empty(
                (num_tokens, config.hv, config.v), dtype=x_dtype, device=device
            )
            # Warm fused-norm (pure spec) and unfused (mixed prefill+spec) paths.
            for fuse_norm in (True, False):
                fused_gdn_recoverssm_verify(
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    A_log=config.a_log,
                    dt_bias=config.dt_bias,
                    state_indices=state_indices,
                    cu_seqlens=cu_seqlens,
                    state=state,
                    records=records,
                    out=out,
                    scale=config.k**-0.5,
                    max_query_len=tokens_per_req,
                    output_gate=(
                        output_gate.reshape(num_tokens, config.hv, config.v)
                        if fuse_norm
                        else None
                    ),
                    norm_weight=norm_weight if fuse_norm else None,
                    norm_eps=1e-6,
                    output_gate_activation=config.norm_activation,
                )
            if tokens_per_req > 1:
                for indices in (None, req_indices):
                    commit_ctx.commit(
                        num_sampled=num_sampled,
                        state_indices=state_indices[:, 0],
                        query_start_loc=cu_seqlens,
                        request_indices=indices,
                    )


def _warm_qsa_triton_kernels(
    runner: "GPUModelRunner",
    device: torch.device,
) -> None:
    """Warm Qwen4Exp QSA Triton kernels across decode/prefill split-K buckets."""
    static_ctx = runner.compilation_config.static_forward_context
    if not isinstance(static_ctx, dict):
        return

    qsa_layer = None
    for module in static_ctx.values():
        if (
            hasattr(module, "indexer")
            and hasattr(module, "kv_cache")
            and isinstance(module.kv_cache, torch.Tensor)
            and module.kv_cache.ndim == 5
            and module.kv_cache.numel() > 0
        ):
            qsa_layer = module
            break
    if qsa_layer is None:
        return

    try:
        from vllm.models.qwen4_exp.amd.ops.qsa import (
            expand_qsa_block_indices_cuda,
            qsa_mqa_paged,
            qsa_sparse_paged_attention,
            qsa_store_cache_rows,
        )
    except Exception:
        return

    kv_cache = qsa_layer.kv_cache
    kv_dtype = kv_cache.dtype
    if kv_dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
    ):
        return

    page_size = int(kv_cache.shape[2])
    num_kv_heads = int(kv_cache.shape[3])
    head_dim = int(kv_cache.shape[4])
    num_heads = int(qsa_layer.num_heads)
    indexer = qsa_layer.indexer
    output_width = int(indexer.output_width)

    # Read actual page_table_width from the runner's block tables so the
    # PAGE_TABLE_WIDTH constexpr matches serving exactly.
    attn_ptw = 1
    idx_ptw = 1
    kv_cfg = getattr(runner, "kv_cache_config", None)
    blk_tables = getattr(runner, "block_tables", None)
    if kv_cfg is not None and blk_tables is not None:
        layer_name = getattr(qsa_layer, "layer_name", None)
        idx_layer_name = getattr(
            getattr(indexer, "compressed_key_cache", None), "layer_name", None
        )
        for gid, group in enumerate(kv_cfg.kv_cache_groups):
            if layer_name in group.layer_names:
                attn_ptw = int(blk_tables.block_tables[gid].gpu.shape[1])
            if idx_layer_name in group.layer_names:
                idx_ptw = int(blk_tables.block_tables[gid].gpu.shape[1])

    k_dummy = torch.zeros(
        (1, page_size, num_kv_heads, head_dim), dtype=kv_dtype, device=device
    )
    v_dummy = torch.zeros_like(k_dummy)
    block_table = torch.zeros((1, attn_ptw), dtype=torch.int32, device=device)

    # Cover every base_programs = q_rows * num_kv_heads bucket in
    # qsa_sparse_paged_attention (<=4, <=8, <32, <=256, <=512, >512).
    target_programs = (2, 8, 16, 64, 300, 600)
    q_row_counts = sorted(
        {max(1, -(-bp // max(1, num_kv_heads))) for bp in target_programs}
    )
    for q_rows in q_row_counts:
        q = torch.zeros(
            (q_rows, num_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        logical_indices = torch.full(
            (q_rows, output_width), -1, dtype=torch.int32, device=device
        )
        token_to_req = torch.zeros(q_rows, dtype=torch.int32, device=device)
        qsa_sparse_paged_attention(
            q, k_dummy, v_dummy, logical_indices, block_table, token_to_req
        )

    # Warm indexer MQA scoring, index expansion, and cache store kernels.
    comp_cache = getattr(
        getattr(indexer, "compressed_key_cache", None), "kv_cache", None
    )
    if isinstance(comp_cache, torch.Tensor) and comp_cache.ndim == 4 and comp_cache.numel() > 0:
        idx_page_size = int(comp_cache.shape[1])
        idx_head_dim = int(comp_cache.shape[3])
        idx_dtype = comp_cache.dtype
        idx_n_heads = int(indexer.index_n_heads)
        compress_ratio = int(indexer.compress_ratio)
        token_topk = int(indexer.token_topk)
        block_topk = token_topk // compress_ratio

        k_idx_dummy = torch.zeros(
            (1, idx_page_size, 1, idx_head_dim), dtype=idx_dtype, device=device
        )
        idx_bt = torch.zeros((1, idx_ptw), dtype=torch.int32, device=device)
        q_idx = torch.zeros(
            (1, idx_n_heads, idx_head_dim), dtype=torch.bfloat16, device=device
        )
        t2r = torch.zeros(1, dtype=torch.int32, device=device)
        q_pos = torch.zeros(1, dtype=torch.int32, device=device)
        seq_lens = torch.ones(1, dtype=torch.int32, device=device)
        qsa_mqa_paged(
            q_idx,
            k_idx_dummy,
            idx_bt,
            t2r,
            q_pos,
            seq_lens,
            compress_ratio,
            num_columns=idx_page_size,
            single_row_decode=True,
        )
        blocks = torch.full((1, block_topk), -1, dtype=torch.int32, device=device)
        expand_qsa_block_indices_cuda(
            blocks, q_pos, seq_lens, t2r, compress_ratio, token_topk
        )
        qsa_store_cache_rows(
            k_idx_dummy,
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.zeros((1, idx_head_dim), dtype=idx_dtype, device=device),
        )


def _warm_state_gather_scatter_kernels(
    device: torch.device, config: "_QwenGDNWarmupConfig"
) -> None:
    """Compile the gather/scatter variants serving hits.

    Triton specializes on 16-byte pointer alignment and stride == 1; mixed
    batches slice the indices/mask at `num_decodes` and spec-decode block
    tables give stride-2 indices, so warm each combination.
    """
    from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
        gather_initial_states,
    )
    from vllm.model_executor.layers.mamba.ops.scatter_states import (
        scatter_states,
    )

    state = torch.zeros(
        2, config.hv, config.v, config.k, dtype=config.state_dtype, device=device
    )
    idx_pool = torch.zeros(6, dtype=torch.int32, device=device)
    has_pool = torch.zeros(2, dtype=torch.bool, device=device)
    for idx, has in (
        (idx_pool[:1], has_pool[:1]),  # aligned, contiguous
        (idx_pool[1:2], has_pool[1:2]),  # unaligned
        (idx_pool[4:5], has_pool[1:2]),  # aligned indices, unaligned mask
        (idx_pool[::2][:1], has_pool[:1]),  # strided (spec-decode block table)
    ):
        gathered = gather_initial_states(state, idx, has)
        scatter_states(state, gathered.to(torch.float32), idx)
        scatter_states(state, gathered, idx)


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.accelerator.synchronize(device)


@torch.inference_mode()
def qwen_triton_warmup(
    runner: "GPUModelRunner",
    model_config: "ModelConfig",
) -> None:
    """Warm Qwen GDN Triton kernels reported by the JIT monitor."""
    model_type = getattr(model_config.hf_text_config, "model_type", "") or getattr(
        model_config.hf_config, "model_type", ""
    )
    if model_type not in _QWEN_MODEL_TYPES:
        return

    device = runner.device
    logger.info("Warming up Qwen GDN Triton kernels for model_type=%s.", model_type)

    gdn_config = _qwen_gdn_warmup_config(
        runner.compilation_config.static_forward_context
    )
    if gdn_config is None:
        return

    max_num_tokens = max(1, int(runner.max_num_tokens))
    _warm_gated_rms_norm_kernel(device, gdn_config, max_num_tokens, model_config.dtype)
    _warm_causal_conv1d_fwd_kernel(device, gdn_config)
    _warm_fused_post_conv_kernel(device, gdn_config)
    # Pooling only runs full prefills; the decode update kernel is unused.
    if not runner.is_pooling_model:
        _warm_fused_sigmoid_gating_delta_rule_update_kernel(device, gdn_config)
    _warm_state_gather_scatter_kernels(device, gdn_config)
    # ROCm runs the Triton port of the fused MTP decode kernel (or GDN RecoverSSM).
    spec_config = runner.speculative_config
    if (
        getattr(runner.cache_config, "use_gdn_recoverssm", False)
        and spec_config is not None
        and spec_config.num_speculative_tokens
    ):
        _warm_gdn_recoverssm_kernels(
            device,
            gdn_config,
            model_config.dtype,
            spec_config.num_speculative_tokens,
            runner.max_num_reqs,
        )
    elif (
        current_platform.is_rocm()
        and gdn_config.fused_spec_decode
        and spec_config is not None
    ):
        _warm_fused_gdn_decode_post_conv_mtp_kernel(
            device,
            gdn_config,
            model_config.dtype,
            spec_config.num_speculative_tokens,
            runner.max_num_reqs,
        )
    try:
        _warm_qsa_triton_kernels(runner, device)
    except Exception as exc:
        logger.warning("QSA Triton warmup skipped: %s", exc)
    _synchronize_device(device)
