"""Install and trace the 8K TP8/SP+EP8 Hopper BF16 experiment."""

import os
import sys
from functools import partial

import torch


def _route(layer, x, local):
    from vllm.distributed import get_ep_group
    from vllm.model_executor.models.iquest_moe_m2_v10 import m2_ops

    scale = 1.0 if layer.topk_scaling_factor is None else layer.topk_scaling_factor
    dtype = getattr(get_ep_group(), 'm2_sp_indices_dtype', torch.int32)
    if layer._ubiq_gemm is not None:
        (hi, lo), sink, floor = layer._ubiq_gemm
        scores, _, ids = m2_ops.auto_router(
            x, layer.gate.weight, hi, lo, sink, layer.top_k, floor, True,
            dtype, local, scale=scale,
        )
    else:
        logits = m2_ops.router_forward_fp32(x.float(), layer.gate.weight)
        if layer._ubiq_tail:
            scores, _, ids = m2_ops.ubiq_route(logits, None, layer.top_k, dtype, scale=scale)
        else:
            packet, _ = m2_ops.split_topk(logits, layer.num_experts, layer.top_k, True)
            scores, ids = m2_ops.packed_routing(
                hidden_states=local, gating_output=packet, topk=layer.top_k,
                renormalize=True,
            )
            if scale != 1.0:
                scores = scores * scale
    return scores, ids


def _forward(layer, buffer, projections, x, bf16_input):
    from deep_gemm.mega.bf16_latent import sm90_bf16_mega_moe_latent
    from vllm.model_executor.layers import m2_sequence_parallel as sequence

    local = x.to(torch.bfloat16) if bf16_input is None else bf16_input
    rows = local.size(0)
    if rows != 1024:
        raise RuntimeError(f'DeepGEMM experiment requires 1024 local rows, got {rows}')
    scores, ids = _route(layer, x, local)
    padding = sequence.local_padding_mask(rows, local.device)
    if padding is not None:
        ids = ids.masked_fill(padding[:, None], -1)
    buffer.topk_idx[:rows].copy_(ids)
    buffer.topk_weights[:rows].copy_(scores)
    experts = layer.experts
    shared_act = layer.shared_experts.shared_experts[0].act_fn
    layer._deepgemm_calls += 1
    return sm90_bf16_mega_moe_latent(
        local, experts.w13_weight, experts.w2_weight, *projections, buffer,
        situ_beta=experts.moe_config.activation_beta,
        situ_linear_beta=experts.moe_config.activation_linear_beta,
        shared_beta=shared_act.beta,
        shared_linear_beta=shared_act.linear_beta,
        fast_math=False,
    )


@torch.inference_mode()
def install(worker):
    import deep_gemm
    from deep_gemm.mega.bf16_latent import pack_sm90_bf16_latent_weights
    from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
    from vllm.model_executor.layers.activation import SituAndMul
    from vllm.model_executor.models.iquest_moe_m2_v10 import M2MoE

    ep = get_ep_group()
    assert ep.world_size == get_tp_group().world_size == 8 and get_dp_group().world_size == 1
    layers = worker.model_runner.get_model().model.layers
    moe_layers = [layer.mlp for layer in layers if isinstance(layer.mlp, M2MoE)]
    assert len(layers) == 88 and len(moe_layers) == 87
    for layer in moe_layers:
        experts = layer.experts
        shared, = layer.shared_experts.shared_experts
        assert experts.use_ep and layer.router_has_sink
        assert shared.interleaved and isinstance(shared.act_fn, SituAndMul)
        assert not shared.intermediate_clip_thr and not layer.intermediate_clip_thr
        assert layer.sink_gate_value == 0.125 and layer.top_k == 12
        assert experts.w13_weight.shape == (64, 3072, 1536)
        assert experts.w2_weight.shape == (64, 1536, 1536)
        assert experts.moe_config.activation_beta == experts.moe_config.activation_linear_beta == 10.0

    buffer = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
        ep.device_group, 512, 1024, 12, 1536, 1536,
        use_fp8_dispatch=False, activation='situ',
    )
    torch.cuda.reset_peak_memory_stats(worker.device)
    for layer in moe_layers:
        experts = layer.experts
        projections = pack_sm90_bf16_latent_weights(
            layer.fc1_latent_proj.weight.detach(), layer.fc2_latent_proj.weight.detach(),
            layer._sp_gate_up, layer._sp_down, sink_gate=layer.sink_gate_value,
        )
        packed_l1, packed_l2 = deep_gemm.transform_weights_for_bf16_mega_moe_sm90(
            experts.w13_weight.detach(), experts.w2_weight.detach(),
        )
        experts.w13_weight.data = packed_l1
        assert packed_l2.data_ptr() == experts.w2_weight.data_ptr()
        layer._deepgemm_calls = 0
        layer.forward_sp = partial(_forward, layer, buffer, projections)
    torch.cuda.synchronize(worker.device)

    def require_sp(_layer, _args, kwargs):
        if not kwargs.get('sequence_parallel', False):
            raise RuntimeError('The benchmark has repacked its expert weights for the SP path')

    for layer in moe_layers:
        layer.register_forward_pre_hook(require_sp, with_kwargs=True)
    free, total = torch.cuda.mem_get_info(worker.device)
    return {
        'moe_backend': 'deepgemm-sm90-bf16-situ-latent',
        'moe_layers': len(moe_layers),
        'gpu_free_after_packing': free,
        'gpu_total_bytes': total,
        'packed_peak_allocated_bytes': torch.cuda.max_memory_allocated(worker.device),
        'deepgemm_commit': os.environ.get('IQUEST_PROFILE_DEEPGEMM_COMMIT'),
    }


def calls(worker):
    layers = worker.model_runner.get_model().model.layers
    return [layer.mlp._deepgemm_calls for layer in layers if hasattr(layer.mlp, '_deepgemm_calls')]


def mark_modules(worker):
    from vllm.model_executor.layers import m2_sequence_parallel as sequence

    def mark(owner, name, label):
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            with torch.cuda.nvtx.range(label):
                return original(*args, **kwargs)

        setattr(owner, name, timed)

    model = worker.model_runner.get_model()
    mark(model, 'forward', 'm2_model')
    mark(model, 'compute_logits', 'm2_logits')
    mark(model.model, 'embed_input_ids', 'm2_embedding')
    mark(model.model.norm, 'forward', 'm2_final_norm')
    mark(sequence, 'gather', 'm2_tp_gather')
    mark(sequence, 'project_and_scatter', 'm2_project_and_scatter')
    mark(sys.modules[__name__], '_route', 'm2_router')
    for layer in model.model.layers:
        mark(layer.self_attn, 'forward', 'm2_attention')
        mark(layer.input_layernorm, 'forward', 'm2_input_norm')
        mark(layer.input_layernorm, 'forward_dual', 'm2_input_norm')
        mark(layer.post_self_attention_layernorm, 'forward', 'm2_post_attention_norm')
        mark(layer.pre_mlp_layernorm, 'forward', 'm2_pre_ffn_norm')
        mark(layer.pre_mlp_layernorm, 'forward_dual', 'm2_pre_ffn_norm')
        if layer.use_sandwich_norm:
            mark(layer.post_mlp_layernorm, 'forward', 'm2_post_ffn_norm')
        mark(layer.mlp, 'forward', 'm2_ffn')
        if hasattr(layer.mlp, '_deepgemm_calls'):
            mark(layer.mlp, 'forward_sp', 'm2_deepgemm_moe')
