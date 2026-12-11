"""Enable M2 sequence parallelism with the Triton MoE backend."""


def enable_triton_sp():
    """Use M2's SP stack and collectives with Triton experts."""
    from vllm.model_executor.layers import m2_sequence_parallel
    from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
        make_unquantized_moe_kernel,
    )
    from vllm.model_executor.models.iquest_moe_m2_v10 import M2MoE

    native_threshold = m2_sequence_parallel.token_threshold

    def triton_threshold(config):
        # Preserve the native SP eligibility checks except for the HPC
        # kernel selection, which is handled by triton_experts below.
        kernel = config.kernel_config
        backend = kernel.moe_backend
        try:
            kernel.moe_backend = "hpc"
            return native_threshold(config)
        finally:
            kernel.moe_backend = backend

    def triton_experts(layer, x, ids, scores, _ep_rank):
        experts = layer.experts
        kernel = getattr(layer, "_memory_profile_sp_kernel", None)
        if kernel is None:
            # The SP stack already dispatches and reduces across ranks.
            # Use local modular Triton experts to preserve the configured SiTU
            # parameters and filter routed IDs through this rank's expert map.
            kernel = make_unquantized_moe_kernel(
                backend=UnquantizedMoeBackend.TRITON,
                quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
                moe_config=experts.moe_config,
            )
            layer._memory_profile_sp_kernel = kernel
        return kernel(
            hidden_states=x.contiguous(), w1=experts.w13_weight, w2=experts.w2_weight,
            topk_weights=scores.contiguous(), topk_ids=ids.contiguous(),
            activation=experts.moe_config.activation, apply_router_weight_on_input=False,
            global_num_experts=layer.num_experts,
            expert_map=experts.expert_map if experts.use_ep else None,
        )

    m2_sequence_parallel.token_threshold = triton_threshold
    M2MoE._run_sp_experts = triton_experts
