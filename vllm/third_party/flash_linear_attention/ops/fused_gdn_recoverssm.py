# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton GDN RecoverSSM speculative verify and accepted-state commit kernels.

Standard GDN speculative decoding reserves `num_speculative_tokens` extra
rollback state blocks per request in every GDN KV cache group (and writes
`1 + K` full `[HV, V, K]` recurrent states per layer per step). On memory-
constrained GPUs like the 48 GB Radeon PRO W7900D running Qwen4-35B-A3B, that
inflates per-request block usage by 3x (MTP-3) to 5.7x (DFlash2-7), capping
concurrency at ~30 requests.

GDN RecoverSSM eliminates ALL per-request rollback blocks (`num_speculative_blocks
= 0`):
  1. During speculative verify (`max_query_len > 1`), each layer reads the
     request's single persistent `ssm_state[slot]` once, runs the `1 + K`
     delta-rule steps in registers, emits the outputs (with optional fused
     gated RMSNorm), and writes only the compact rank-1 transition records
     (`correction`, `k_raw`, `decay` — ~80 KB/req/layer for K=3 vs 6.3 MB of
     rollback states). The persistent `ssm_state[slot]` is NOT overwritten.
  2. When a request has `query_len == 1` (e.g. Dynamic SD setting `K = 0` at
     high concurrency), the verify kernel updates `ssm_state[slot]` directly
     in-place and skips writing records altogether (zero commit overhead).
  3. After rejection sampling produces `num_sampled` on the GPU, a single
     multi-layer Triton commit kernel per GDN KV cache group reads
     `ssm_state[slot]` once, replays the `num_sampled` saved rank-1 updates
     in exact forward order (bit-exact to stock GDN spec decode), and writes
     `ssm_state[slot]` back once in-place.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (
    _gdn_mtp_gated_rmsnorm_kernel,
)
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units


@dataclass(slots=True)
class GDNRecoverSSMRecords:
    """Per-layer GDN RecoverSSM verify records (allocated outside KV cache).

    Only written on speculative rows with `query_len > 1` and consumed by
    `GDNRecoverSSMCommitContext.commit` right after rejection sampling.
    """

    correction: torch.Tensor  # [max_reqs, HV, Q, V] float32
    k_raw: torch.Tensor  # [max_reqs, H, Q, K] activation dtype (bf16/fp16)
    decay: torch.Tensor  # [max_reqs, HV, Q] float32

    @classmethod
    def allocate(
        cls,
        max_num_reqs: int,
        num_k_heads: int,
        num_v_heads: int,
        spec_query_len: int,
        head_k_dim: int,
        head_v_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> "GDNRecoverSSMRecords":
        return cls(
            correction=torch.empty(
                (max_num_reqs, num_v_heads, spec_query_len, head_v_dim),
                dtype=torch.float32,
                device=device,
            ),
            k_raw=torch.empty(
                (max_num_reqs, num_k_heads, spec_query_len, head_k_dim),
                dtype=dtype,
                device=device,
            ),
            decay=torch.empty(
                (max_num_reqs, num_v_heads, spec_query_len),
                dtype=torch.float32,
                device=device,
            ),
        )


@triton.jit
def _gdn_recoverssm_verify_kernel(
    mixed_qkv,
    b,
    a,
    A_log,
    dt_bias,
    state,
    state_indices,
    cu_seqlens,
    out,
    sum_sq,
    correction_cache,
    k_raw_cache,
    decay_cache,
    stride_qkv_row,
    stride_b_row,
    stride_a_row,
    stride_state_slot,
    stride_indices_row,
    stride_corr_req,
    stride_corr_hv,
    stride_corr_pos,
    stride_kraw_req,
    stride_kraw_h,
    stride_kraw_pos,
    stride_decay_req,
    stride_decay_hv,
    scale,
    beta_scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    COMPUTE_SUM_SQ: tl.constexpr,
):
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    NV: tl.constexpr = V // BV
    G: tl.constexpr = HV // H
    i_h = i_hv // G
    is_k_writer = (i_v == 0) & ((i_hv % G) == 0)
    is_decay_writer = i_v == 0

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    num_tokens = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if num_tokens <= 0:
        return

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    p_out = out + (bos * HV + i_hv) * V + o_v
    if COMPUTE_SUM_SQ:
        p_sum_sq = sum_sq + (bos * HV + i_hv) * NV + i_v

    src = tl.load(state_indices + i_n * stride_indices_row).to(tl.int64)
    if src <= 0:
        for t in range(num_tokens):
            tl.store(p_out + t * HV * V, tl.zeros([BV], dtype=out.dtype.element_ty))
            if COMPUTE_SUM_SQ:
                tl.store(p_sum_sq + t * HV * NV, 0.0)
        return

    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    state_ptrs = state + src * stride_state_slot + p_state
    b_h = tl.load(state_ptrs).to(tl.float32)
    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)

    # Single-token decode (K=0): update persistent state directly in-place and
    # skip writing RecoverSSM records completely.
    if num_tokens == 1:
        p_qkv = mixed_qkv + bos * stride_qkv_row
        b_q = tl.load(p_qkv + i_h * K + o_k).to(tl.float32)
        b_k = tl.load(p_qkv + (H + i_h) * K + o_k).to(tl.float32)
        b_v = tl.load(p_qkv + 2 * H * K + i_hv * V + o_v).to(tl.float32)
        x = tl.load(a + bos * stride_a_row + i_hv).to(tl.float32) + bias
        decay = tl.exp(neg_A * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x))
        beta = tl.sigmoid(tl.load(b + bos * stride_b_row + i_hv).to(tl.float32)) * beta_scale

        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_h *= decay
        b_v = (b_v - tl.sum(b_h * b_k[None, :], 1)) * beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1).to(out.dtype.element_ty)
        tl.store(p_out, b_o)
        if COMPUTE_SUM_SQ:
            b_o_f32 = b_o.to(tl.float32)
            tl.store(p_sum_sq, tl.sum(b_o_f32 * b_o_f32))
        tl.store(state_ptrs, b_h.to(state.dtype.element_ty))
        return

    corr_base = correction_cache + i_n * stride_corr_req + i_hv * stride_corr_hv
    kraw_base = k_raw_cache + i_n * stride_kraw_req + i_h * stride_kraw_h
    decay_base = decay_cache + i_n * stride_decay_req + i_hv * stride_decay_hv

    for t in range(num_tokens):
        row = bos + t
        p_qkv = mixed_qkv + row * stride_qkv_row
        b_q = tl.load(p_qkv + i_h * K + o_k).to(tl.float32)
        b_k_raw = tl.load(p_qkv + (H + i_h) * K + o_k)
        b_k = b_k_raw.to(tl.float32)
        b_v = tl.load(p_qkv + 2 * H * K + i_hv * V + o_v).to(tl.float32)
        x = tl.load(a + row * stride_a_row + i_hv).to(tl.float32) + bias
        decay = tl.exp(neg_A * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x))
        beta = tl.sigmoid(tl.load(b + row * stride_b_row + i_hv).to(tl.float32)) * beta_scale

        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_h *= decay
        b_v = (b_v - tl.sum(b_h * b_k[None, :], 1)) * beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1).to(out.dtype.element_ty)
        tl.store(p_out + t * HV * V, b_o)
        if COMPUTE_SUM_SQ:
            b_o_f32 = b_o.to(tl.float32)
            tl.store(p_sum_sq + t * HV * NV, tl.sum(b_o_f32 * b_o_f32))

        tl.store(corr_base + t * stride_corr_pos + o_v, b_v)
        if is_k_writer:
            tl.store(kraw_base + t * stride_kraw_pos + o_k, b_k_raw)
        if is_decay_writer:
            tl.store(decay_base + t, decay)


@triton.heuristics(
    {
        "HAS_REQUEST_INDICES": lambda args: args["request_indices_ptr"] is not None,
    }
)
@triton.jit
def _commit_gdn_state_kernel(
    state_ref_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    corr_base_addrs_ptr,
    kraw_ref_ptr,
    kraw_base_addrs_ptr,
    decay_base_addrs_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    num_sampled_ptr,
    request_indices_ptr,
    stride_indices_row,
    stride_corr_req,
    stride_corr_hv,
    stride_corr_pos,
    stride_kraw_req,
    stride_kraw_h,
    stride_kraw_pos,
    stride_decay_req,
    stride_decay_hv,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
):
    """Replay `num_sampled` rank-1 transitions across all GDN layers in a group."""
    i_v = tl.program_id(0)
    i_n = tl.program_id(1)
    i_lhv = tl.program_id(2)
    i_l = i_lhv // HV
    i_hv = i_lhv % HV
    G: tl.constexpr = HV // H
    i_h = i_hv // G

    src = tl.load(state_indices_ptr + i_n * stride_indices_row).to(tl.int64)
    if src <= 0:
        return

    bos = tl.load(query_start_loc_ptr + i_n).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + i_n + 1).to(tl.int64)
    query_len = (eos - bos).to(tl.int32)
    # Single-token decode rows were already committed in-place during verify.
    if query_len <= 1:
        return

    req_idx = i_n
    if HAS_REQUEST_INDICES:
        req_idx = tl.load(request_indices_ptr + i_n).to(tl.int64)
    num_accepted = tl.load(num_sampled_ptr + req_idx).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(num_accepted, 0), query_len)
    if commit_len <= 0:
        return

    state_base_addr = tl.load(state_base_addrs_ptr + i_l)
    state_block_stride = tl.load(state_block_strides_ptr + i_l)
    state_ptr = state_base_addr.to(tl.pointer_type(state_ref_ptr.dtype.element_ty))

    corr_base_addr = tl.load(corr_base_addrs_ptr + i_l)
    corr_ptr = corr_base_addr.to(tl.pointer_type(tl.float32))
    corr_ptr += i_n * stride_corr_req + i_hv * stride_corr_hv

    kraw_base_addr = tl.load(kraw_base_addrs_ptr + i_l)
    kraw_ptr = kraw_base_addr.to(tl.pointer_type(kraw_ref_ptr.dtype.element_ty))
    kraw_ptr += i_n * stride_kraw_req + i_h * stride_kraw_h

    decay_base_addr = tl.load(decay_base_addrs_ptr + i_l)
    decay_ptr = decay_base_addr.to(tl.pointer_type(tl.float32))
    decay_ptr += i_n * stride_decay_req + i_hv * stride_decay_hv

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    state_ptrs = state_ptr + src * state_block_stride + p_state
    b_h = tl.load(state_ptrs).to(tl.float32)

    for t in range(commit_len):
        b_k = tl.load(kraw_ptr + t * stride_kraw_pos + o_k).to(tl.float32)
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_v = tl.load(corr_ptr + t * stride_corr_pos + o_v)
        decay = tl.load(decay_ptr + t)
        b_h = b_h * decay + b_v[:, None] * b_k[None, :]

    tl.store(state_ptrs, b_h.to(state_ref_ptr.dtype.element_ty))


def _select_bv(num_requests: int, num_v_heads: int, v_dim: int, device_index: int) -> int:
    heads = num_requests * num_v_heads
    num_cus = num_compute_units(device_index)
    return 32 if heads < num_cus else 64 if heads <= 4 * num_cus else v_dim


def fused_gdn_recoverssm_verify(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state: torch.Tensor,
    records: GDNRecoverSSMRecords,
    out: torch.Tensor,
    scale: float,
    *,
    max_query_len: int,
    output_gate: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    output_gate_activation: str = "silu",
    beta_scale: float = 1.0,
) -> torch.Tensor:
    """Run GDN RecoverSSM verify with optional fused gated RMSNorm epilogue.

    `state_indices` is `[num_requests]` or `[num_requests, 1]` (slot 0 only).
    """
    HV, V = out.shape[-2:]
    K = state.shape[-1]
    H = (mixed_qkv.shape[-1] - HV * V) // (2 * K)
    num_requests = cu_seqlens.numel() - 1
    if num_requests == 0:
        return out

    if state_indices.ndim == 2:
        state_indices_1d = state_indices[:, 0]
    else:
        state_indices_1d = state_indices

    assert K == triton.next_power_of_2(K) and V == triton.next_power_of_2(V) >= 64
    assert H > 0 and HV % H == 0 and mixed_qkv.shape[-1] == 2 * H * K + HV * V
    assert num_requests <= records.correction.shape[0], (
        f"GDN RecoverSSM records capacity ({records.correction.shape[0]}) "
        f"< num_requests ({num_requests})"
    )
    assert max_query_len <= records.correction.shape[2], (
        f"GDN RecoverSSM records query len ({records.correction.shape[2]}) "
        f"< max_query_len ({max_query_len})"
    )

    BV = _select_bv(num_requests, HV, V, out.device.index)
    fuse_norm = output_gate is not None and norm_weight is not None
    if fuse_norm:
        sum_sq = torch.empty(
            (out.shape[0], HV, V // BV), dtype=torch.float32, device=out.device
        )
    else:
        # Unused placeholder (guarded by COMPUTE_SUM_SQ=False).
        sum_sq = out

    _gdn_recoverssm_verify_kernel[(V // BV, num_requests, HV)](
        mixed_qkv,
        b,
        a,
        A_log,
        dt_bias,
        state,
        state_indices_1d,
        cu_seqlens,
        out,
        sum_sq,
        records.correction,
        records.k_raw,
        records.decay,
        mixed_qkv.stride(0),
        b.stride(0),
        a.stride(0),
        state.stride(0),
        state_indices_1d.stride(0),
        records.correction.stride(0),
        records.correction.stride(1),
        records.correction.stride(2),
        records.k_raw.stride(0),
        records.k_raw.stride(1),
        records.k_raw.stride(2),
        records.decay.stride(0),
        records.decay.stride(1),
        scale,
        float(beta_scale),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BV=BV,
        COMPUTE_SUM_SQ=fuse_norm,
        num_warps=4,
    )
    if fuse_norm:
        assert output_gate is not None and norm_weight is not None
        _gdn_mtp_gated_rmsnorm_kernel[(num_requests, HV, max_query_len)](
            out,
            sum_sq,
            output_gate,
            norm_weight,
            cu_seqlens,
            output_gate.stride(0),
            norm_eps,
            HV=HV,
            V=V,
            NV=V // BV,
            SIGMOID_GATE=output_gate_activation == "sigmoid",
            num_warps=2,
        )
    return out


class GDNRecoverSSMCommitContext:
    """Multi-layer commit context for one GDN KV cache group.

    Pre-caches GPU pointer arrays for every GDN layer in the group so
    post-sampling commit executes in a single Triton launch with zero CPU-GPU
    synchronization.
    """

    def __init__(
        self,
        layers: Sequence[object],
        device: torch.device,
    ) -> None:
        assert len(layers) > 0
        self.layers = tuple(layers)
        self.device = device
        first = self.layers[0]
        first_rec: GDNRecoverSSMRecords = first.recoverssm_records  # type: ignore[attr-defined]
        self.H = first_rec.k_raw.shape[1]
        self.HV = first_rec.correction.shape[1]
        self.K = first_rec.k_raw.shape[3]
        self.V = first_rec.correction.shape[3]
        self.num_layers = len(self.layers)

        self.corr_strides = (
            first_rec.correction.stride(0),
            first_rec.correction.stride(1),
            first_rec.correction.stride(2),
        )
        self.kraw_strides = (
            first_rec.k_raw.stride(0),
            first_rec.k_raw.stride(1),
            first_rec.k_raw.stride(2),
        )
        self.decay_strides = (
            first_rec.decay.stride(0),
            first_rec.decay.stride(1),
        )
        self.kraw_ref = first_rec.k_raw
        self.corr_base_addrs = torch.tensor(
            [
                layer.recoverssm_records.correction.data_ptr()  # type: ignore[attr-defined]
                for layer in self.layers
            ],
            dtype=torch.int64,
            device=device,
        )
        self.kraw_base_addrs = torch.tensor(
            [
                layer.recoverssm_records.k_raw.data_ptr()  # type: ignore[attr-defined]
                for layer in self.layers
            ],
            dtype=torch.int64,
            device=device,
        )
        self.decay_base_addrs = torch.tensor(
            [
                layer.recoverssm_records.decay.data_ptr()  # type: ignore[attr-defined]
                for layer in self.layers
            ],
            dtype=torch.int64,
            device=device,
        )
        # Populated lazily on first commit (after KV cache tensors are bound).
        self.state_ref: torch.Tensor | None = None
        self.state_base_addrs: torch.Tensor | None = None
        self.state_block_strides: torch.Tensor | None = None
        self._bound_state_keys: tuple[tuple[int, int], ...] = ()

    def _ensure_bound(self) -> None:
        keys = tuple(
            (
                layer.kv_cache[1].data_ptr(),  # type: ignore[attr-defined]
                layer.kv_cache[1].stride(0),  # type: ignore[attr-defined]
            )
            for layer in self.layers
        )
        if keys == self._bound_state_keys and self.state_base_addrs is not None:
            return
        self._bound_state_keys = keys
        first_state: torch.Tensor = self.layers[0].kv_cache[1]  # type: ignore[attr-defined]
        self.state_ref = first_state
        self.state_base_addrs = torch.tensor(
            [ptr for ptr, _ in keys], dtype=torch.int64, device=self.device
        )
        self.state_block_strides = torch.tensor(
            [stride for _, stride in keys], dtype=torch.int64, device=self.device
        )

    def commit(
        self,
        num_sampled: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
    ) -> None:
        num_spec_decodes = query_start_loc.numel() - 1
        if num_spec_decodes <= 0:
            return
        self._ensure_bound()
        assert self.state_ref is not None
        assert self.state_base_addrs is not None
        assert self.state_block_strides is not None

        if state_indices.ndim == 2:
            state_indices_1d = state_indices[:, 0]
        else:
            state_indices_1d = state_indices

        # Multi-layer launch already has num_layers * HV programs per request.
        total_heads = num_spec_decodes * self.num_layers * self.HV
        num_cus = num_compute_units(self.device.index)
        BV = 32 if total_heads < num_cus else 64 if total_heads <= 4 * num_cus else self.V

        _commit_gdn_state_kernel[(self.V // BV, num_spec_decodes, self.num_layers * self.HV)](
            self.state_ref,
            self.state_base_addrs,
            self.state_block_strides,
            self.corr_base_addrs,
            self.kraw_ref,
            self.kraw_base_addrs,
            self.decay_base_addrs,
            state_indices_1d,
            query_start_loc,
            num_sampled,
            request_indices,
            state_indices_1d.stride(0),
            self.corr_strides[0],
            self.corr_strides[1],
            self.corr_strides[2],
            self.kraw_strides[0],
            self.kraw_strides[1],
            self.kraw_strides[2],
            self.decay_strides[0],
            self.decay_strides[1],
            H=self.H,
            HV=self.HV,
            K=self.K,
            V=self.V,
            BV=BV,
            num_warps=4,
        )
