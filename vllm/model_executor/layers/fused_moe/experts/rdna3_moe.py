# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE W4A16 experts on RDNA3 (gfx1100) HIP kernels.

Routes dynamically by tokens-per-expert density (`avg_m = M * top_k / E`) across:
  - Small-M decode: `moe_gptq_gemm_rdna3` (scalar v_dot2, block_size_m=1/4)
  - Medium/large-M batch & prefill: `moe_gptq_gemm_rdna3_wmma` (Wave32 16x16x16
    WMMA, K_SPLIT=1, block_size_m in {16, 32, 64})

Weight format (per expert, shared across both scalar and WMMA paths):
  - Packed int32 `[E, K/8, N]` with exllama shuffle
  - Scales `[E, groups, N]` in activation dtype
  - Zero points `[E, groups, N/8]` packed int32 (synthesized, symmetric only)
"""

import os

import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt4Static,
    kInt4Static32,
)
from vllm.platforms import current_platform


def rdna3_moe_kernel_available() -> bool:
    """Whether the fused RDNA3 MoE HIP kernel is built into this binary."""
    if not current_platform.is_rocm():
        return False

    from vllm.platforms.rocm import on_gfx1100

    return (
        on_gfx1100()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna3")
    )


def rdna3_moe_wmma_available() -> bool:
    """Whether the RDNA3 WMMA MoE HIP kernel is built into this binary."""
    return hasattr(torch.ops, "_rocm_C") and hasattr(
        torch.ops._rocm_C, "moe_gptq_gemm_rdna3_wmma"
    )


def _get_rdna3_moe_mode() -> str:
    return os.environ.get("VLLM_RDNA3_MOE_MODE", "auto").strip().lower()


def _get_rdna3_moe_w2_mode() -> str:
    return os.environ.get("VLLM_RDNA3_MOE_W2_MODE", "moe_sum").strip().lower()


def _select_rdna3_moe_kernel(
    M: int,
    E: int,
    top_k: int,
    wmma_eligible: bool,
) -> tuple[bool, int]:
    """Select (use_wmma, block_size_m) purely from static shape integers.

    CUDA-Graph safe: no device syncs or dynamic tensor inspections.
    """
    mode = _get_rdna3_moe_mode()
    if mode == "scalar":
        return False, (1 if M <= 4 else 4)
    if mode in ("scalar1", "scalar2", "scalar4", "scalar8"):
        return False, int(mode[6:])
    if mode in ("wmma16", "wmma32", "wmma64") and wmma_eligible:
        return True, int(mode[4:])

    avg_m = (M * top_k) / max(E, 1)
    if wmma_eligible:
        if avg_m >= 40.0:
            return True, 64
        if avg_m >= 12.0:
            return True, 32
        if avg_m >= 2.0:
            return True, 16
        if avg_m >= 0.75:
            return False, 4
        return False, 1

    return False, (1 if M <= 4 else 4)


class Rdna3WNA16Experts(mk.FusedMoEExpertsModular):
    """W4A16 experts backed by RDNA3 scalar + WMMA HIP kernels (gfx1100).

    The small-M scalar path accumulates atomically and fuses the top-k
    reduction via `output_topk`. The WMMA path uses `K_SPLIT=1` (zero split-K
    atomics on GEMM 1) and reduces GEMM 2 via `ops.moe_sum` (default), native
    FP32 `atomicAdd`, or pair-shuffled packed CAS depending on
    `VLLM_RDNA3_MOE_W2_MODE`. Either way the output is already reduced over
    top-k, hence `TopKWeightAndReduceNoOP`.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        assert quant_config.use_int4_w4a16, "Supports only int4_w4a16"
        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )
        self._empty_topk_weights: torch.Tensor | None = None
        self._empty_qzeros: torch.Tensor | None = None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def _supports_current_device() -> bool:
        return rdna3_moe_kernel_available()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # Symmetric int4 weights only: the kernel consumes synthesized zero
        # points and has no path for checkpoint zero points.
        return activation_key is None and weight_key in (kInt4Static, kInt4Static32)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # Weights are packed K-first: w1 is [E, K // 8, w13_shards * N] and
        # w2 is [E, N // 8, K], so neither N nor K can be read off a trailing
        # dimension the way the base implementation does.
        assert w1.dim() == 3 and w2.dim() == 3
        assert a1.dim() == 2
        assert topk_ids.size(0) == a1.size(0), f"{topk_ids.size(0)} != {a1.size(0)}"
        return w1.size(0), a1.size(0), w2.size(1) * 8, a1.size(-1), topk_ids.size(1)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # The modular kernel provisions the output buffer out of workspace13,
        # so GEMM-1 and GEMM-2 scratch buffers live in workspace2. Placing
        # `act_out` first lets GEMM-2's temporary buffer reuse `gate_up_out`'s
        # space once activation finishes.
        gate_up = N if not activation.is_gated else 2 * N
        rows = M * topk
        ws2_elems = rows * (N + gate_up)
        w2_mode = _get_rdna3_moe_w2_mode()
        if w2_mode == "moe_sum":
            ws2_elems = max(ws2_elems, rows * (N + K))
        elif w2_mode == "atomic_f32":
            f32_off = ((rows * N + 1) // 2) * 2
            ws2_elems = max(ws2_elems, f32_off + 2 * M * K)
        return ((M, K), (ws2_elems,), (M, K))

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.w1_zp is not None and self.w2_zp is not None

        E, M, N, K, top_k = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        if M == 0:
            return
        if global_num_experts == -1:
            global_num_experts = E

        gate_up = w1.size(2)
        act_n = self.adjust_N_for_activation(gate_up, activation)
        rows = M * top_k

        w1_groups = self.w1_scale.size(1)
        w2_groups = self.w2_scale.size(1)
        wmma_eligible = (
            rdna3_moe_wmma_available()
            and gate_up % 16 == 0
            and K % 32 == 0
            and act_n % 32 == 0
            and w1_groups > 0
            and K % (w1_groups * 32) == 0
            and w2_groups > 0
            and act_n % (w2_groups * 32) == 0
        )
        use_wmma, block_size_m = _select_rdna3_moe_kernel(
            M, global_num_experts, top_k, wmma_eligible
        )

        # Layout in workspace2: [act_out (rows*act_n), gate_up_out (rows*gate_up)]
        # Placing act_out first lets GEMM 2 reuse the trailing region cleanly.
        scratch = workspace2.view(-1)
        act_end = rows * act_n
        act_out = scratch[:act_end].view(rows, act_n)
        gate_up_out = scratch[act_end : act_end + rows * gate_up].view(rows, gate_up)

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            block_size_m,
            global_num_experts,
            expert_map,
            pad_sorted_ids=True,
        )

        if (
            self._empty_topk_weights is None
            or self._empty_topk_weights.device != hidden_states.device
        ):
            self._empty_topk_weights = torch.empty(
                0, dtype=torch.float32, device=hidden_states.device
            )
        if (
            self._empty_qzeros is None
            or self._empty_qzeros.device != hidden_states.device
        ):
            self._empty_qzeros = torch.empty(
                0, dtype=torch.int32, device=hidden_states.device
            )
        topk_weights_f32 = topk_weights.reshape(-1).float()
        no_topk_weights = self._empty_topk_weights

        if use_wmma:
            use_qzeros = os.environ.get("VLLM_RDNA3_MOE_USE_QZEROS", "0") == "1"
            w1_zp_arg = self.w1_zp if use_qzeros else self._empty_qzeros
            w2_zp_arg = self.w2_zp if use_qzeros else self._empty_qzeros

            # GEMM 1: K_SPLIT=1 direct store (zero atomics). Only zero when
            # expert_map may mask out rows that silu_and_mul will still read.
            if expert_map is not None:
                gate_up_out.zero_()
            ops.moe_gptq_gemm_rdna3_wmma(
                hidden_states,
                gate_up_out,
                w1,
                self.w1_scale,
                w1_zp_arg,
                topk_weights_f32 if apply_router_weight_on_input else no_topk_weights,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                top_k,
                block_size_m,
                apply_router_weight_on_input,
                output_topk=0,
            )

            self.activation(activation, act_out, gate_up_out)

            # GEMM 2: configurable reduction path for W7900D A/B calibration.
            w2_mode = _get_rdna3_moe_w2_mode()
            w2_tw = no_topk_weights if apply_router_weight_on_input else topk_weights_f32
            w2_mul_tw = not apply_router_weight_on_input
            f32_off = ((act_end + 1) // 2) * 2

            if w2_mode == "moe_sum" and scratch.numel() >= act_end + rows * K:
                w2_tmp = scratch[act_end : act_end + rows * K].view(rows, K)
                ops.moe_gptq_gemm_rdna3_wmma(
                    act_out,
                    w2_tmp,
                    w2,
                    self.w2_scale,
                    w2_zp_arg,
                    w2_tw,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    1,
                    block_size_m,
                    w2_mul_tw,
                    output_topk=0,
                )
                if expert_map is not None:
                    ops.moe_sum(w2_tmp.view(M, top_k, K), output, topk_ids, expert_map)
                else:
                    ops.moe_sum(w2_tmp.view(M, top_k, K), output)
            elif (
                w2_mode in ("atomic_f32", "moe_sum")
                and scratch.numel() >= f32_off + 2 * M * K
            ):
                fp32_out = (
                    scratch[f32_off : f32_off + 2 * M * K]
                    .view(torch.float32)
                    .view(M, K)
                )
                fp32_out.zero_()
                ops.moe_gptq_gemm_rdna3_wmma(
                    act_out,
                    fp32_out,
                    w2,
                    self.w2_scale,
                    w2_zp_arg,
                    w2_tw,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    1,
                    block_size_m,
                    w2_mul_tw,
                    output_topk=top_k,
                )
                output.copy_(fp32_out)
            else:
                output.zero_()
                ops.moe_gptq_gemm_rdna3_wmma(
                    act_out,
                    output,
                    w2,
                    self.w2_scale,
                    w2_zp_arg,
                    w2_tw,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    1,
                    block_size_m,
                    w2_mul_tw,
                    output_topk=top_k,
                )
            return

        gate_up_out.zero_()
        ops.moe_gptq_gemm_rdna3(
            hidden_states,
            gate_up_out,
            w1,
            self.w1_scale,
            self.w1_zp,
            topk_weights_f32 if apply_router_weight_on_input else no_topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            top_k,
            block_size_m,
            apply_router_weight_on_input,
        )

        self.activation(activation, act_out, gate_up_out)

        # output_topk=top_k makes the kernel accumulate into out[token_id],
        # fusing the top-k reduction into the atomic write-back.
        output.zero_()
        ops.moe_gptq_gemm_rdna3(
            act_out,
            output,
            w2,
            self.w2_scale,
            self.w2_zp,
            no_topk_weights if apply_router_weight_on_input else topk_weights_f32,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            1,
            block_size_m,
            not apply_router_weight_on_input,
            output_topk=top_k,
        )
