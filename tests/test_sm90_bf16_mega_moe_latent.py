"""Validate Hopper MegaMoE latent fusion against four unfused projections."""

import os

import torch
import torch.distributed as dist
from torch.nn import functional as F

import deep_gemm
from deep_gemm.mega.bf16_latent import (
    pack_sm90_bf16_latent_weights,
    sm90_bf16_mega_moe_latent,
)
from test_sm90_bf16_mega_moe import all_ranks, reference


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
    routed = reference(
        all_ranks(latent_x), all_ranks(ids), all_ranks(scores), w1, w2,
        (beta, linear_beta),
    )[:active]
    gate_up = F.linear(x[:active], shared_gate_up).float()
    gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
    shared_x = (beta * (gate / beta).tanh() * gate.sigmoid()
                * linear_beta * (up / linear_beta).tanh()).bfloat16()
    expected = F.linear(routed, latent_up) + sink_gate * F.linear(shared_x, shared_down)

    buffer = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
        dist.group.WORLD, experts, rows, topk, latent, latent,
        use_fp8_dispatch=False, activation='situ',
    )
    front, tail = pack_sm90_bf16_latent_weights(
        latent_down, latent_up, shared_gate_up, shared_down, sink_gate=sink_gate,
    )
    l1, l2 = deep_gemm.transform_weights_for_bf16_mega_moe_sm90(w1, w2)
    buffer.topk_idx[:rows].copy_(ids)
    buffer.topk_weights[:rows].copy_(scores)
    for _ in range(2):
        result = sm90_bf16_mega_moe_latent(
            x[:active], l1, l2, front, tail, buffer, fast_math=False,
            situ_beta=beta, situ_linear_beta=linear_beta,
            shared_beta=beta, shared_linear_beta=linear_beta,
        )
        torch.testing.assert_close(buffer.x[:active], latent_x[:active], atol=0.004, rtol=0.008)
        torch.testing.assert_close(result, expected, atol=0.012, rtol=0.05)
    if rank == 0:
        print(f'Hopper BF16 latent fusion: {world} ranks, {rows} rows, H={hidden}, '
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
    run(1024, 3072, 1536, 3072, 64, 12)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
