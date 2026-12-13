"""Validate Hopper MegaMoE latent fusion against four unfused projections."""

import os

import torch
import torch.distributed as dist
from torch.nn import functional as F

import deep_gemm
from deep_gemm.mega.fp8_latent import (
    pack_sm90_fp8_latent_weights,
    quantize_sm90_fp8_weights,
    sm90_fp8_mega_moe_latent,
)
from test_sm90_bf16_mega_moe import all_ranks, reference
from deep_gemm.utils import per_token_cast_to_fp8
from deep_gemm.testing import calc_diff
from test_mega_moe_sm90 import _reference_fused


def run(rows, hidden, latent, shared, local_experts, topk, *, empty_rank=False):
    rank, world = dist.get_rank(), dist.get_world_size()

    def weight(out_features, in_features, *prefix):
        return torch.randn(
            (*prefix, out_features, in_features), dtype=torch.bfloat16, device='cuda'
        ) / in_features**0.5

    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device='cuda')
    experts = world * local_experts
    ids = torch.rand((rows, experts), device='cuda').topk(topk).indices
    scores = torch.rand((rows, topk), device='cuda').softmax(dim=-1)
    ids[::17, -1] = -1
    active = 0 if empty_rank and rank == world - 1 else rows
    ids[active:] = -1
    w1 = weight(2 * latent, latent, local_experts)
    w2 = weight(latent, latent, local_experts)
    latent_down = weight(latent, hidden)
    latent_up = weight(hidden, latent)
    shared_gate_up = weight(2 * shared, hidden)
    shared_down = weight(hidden, shared)

    beta, linear_beta = 10.0, 10.0
    sink_gate = 0.125
    latent_x = F.linear(x, latent_down)
    q1, sf1 = quantize_sm90_fp8_weights(w1)
    q2, sf2 = quantize_sm90_fp8_weights(w2)
    # Independent unfused FP8 oracle includes both dynamic activation casts,
    # route weighting before L2 quantization, and per-slot BF16 combination.
    xq, xs = per_token_cast_to_fp8(latent_x[:active], use_ue8m0=False,
                                  gran_k=128, use_packed_ue8m0=False)
    routed = _reference_fused(
        xq, xs, ids[:active], scores[:active], q1, sf1, q2, sf2,
        rank, world, dist.group.WORLD, experts, topk, latent, latent,
        None, activation='situ', situ_beta=beta, situ_linear_beta=linear_beta,
    )
    bf16_routed = reference(
        all_ranks(latent_x), all_ranks(ids), all_ranks(scores), w1, w2,
        (beta, linear_beta),
    )[:active]
    gate_up = F.linear(x[:active], shared_gate_up).float()
    gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
    shared_x = (beta * (gate / beta).tanh() * gate.sigmoid()
                * linear_beta * (up / linear_beta).tanh()).bfloat16()
    expected = F.linear(routed, latent_up) + sink_gate * F.linear(shared_x, shared_down)

    bf16_expected = F.linear(bf16_routed, latent_up) + sink_gate * F.linear(shared_x, shared_down)

    buffer = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
        dist.group.WORLD, experts, rows, topk, latent, latent,
        use_fp8_dispatch=True, activation='situ',
    )
    front, tail = pack_sm90_fp8_latent_weights(
        latent_down, latent_up, shared_gate_up, shared_down, sink_gate=sink_gate,
    )
    l1, l2 = deep_gemm.transform_weights_for_mega_moe_sm90((q1, sf1), (q2, sf2))
    buffer.topk_idx[:rows].copy_(ids)
    buffer.topk_weights[:rows].copy_(scores)
    for _ in range(2):
        result = sm90_fp8_mega_moe_latent(
            x[:active], l1, l2, front, tail, buffer, fast_math=False,
            situ_beta=beta, situ_linear_beta=linear_beta,
            shared_beta=beta, shared_linear_beta=linear_beta,
        )
        assert result.dtype == torch.bfloat16 and torch.isfinite(result).all()
        if active:
            # Check the fused quantizer against the unfused projection/cast.
            from test_mega_moe_sm90 import _dequant_per_token_per_128_k
            actual_x = _dequant_per_token_per_128_k(buffer.x[:active], buffer.x_sf[:active])
            expected_x = _dequant_per_token_per_128_k(xq, xs)
            assert calc_diff(actual_x, expected_x) < 0.001
            assert calc_diff(result, expected) < 0.01
            torch.testing.assert_close(result, expected, atol=0.06, rtol=0.15)
            nrmse = ((result.float() - bf16_expected.float()).square().mean()
                     / bf16_expected.float().square().mean().clamp_min(1e-12)).sqrt().item()
            assert nrmse < 0.12, nrmse
            if rank == 0:
                print(f'FP8 vs BF16 NRMSE={nrmse:.6f}; FP8 oracle calc_diff={calc_diff(result, expected):.6f}', flush=True)
    if rank == 0:
        print(f'Hopper FP8 latent fusion: {world} ranks, {rows} rows, H={hidden}, '
              f'L={latent}, shared={shared}, topk={topk}, empty_rank={empty_rank} PASS', flush=True)
    dist.barrier()
    buffer.destroy()


def main():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.manual_seed(100 + int(os.environ['RANK']))
    dist.init_process_group('nccl')
    torch.backends.cuda.matmul.allow_tf32 = False
    assert dist.get_world_size() == 8
    run(63, 256, 256, 256, 4, 3, empty_rank=True)
    run(4, 256, 256, 256, 4, 3)
    run(63, 256, 256, 256, 4, 3)
    run(1024, 3072, 1536, 3072, 64, 12)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
