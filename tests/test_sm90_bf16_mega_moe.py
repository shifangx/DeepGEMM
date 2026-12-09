"""Compare routed Hopper BF16 MegaMoE with explicit PyTorch expert GEMMs."""

import argparse
import os

import torch
import torch.distributed as dist
from torch.nn import functional as F

import deep_gemm


def all_ranks(value):
    output = value.new_empty((dist.get_world_size() * value.size(0), *value.shape[1:]))
    dist.all_gather_into_tensor(output, value)
    return output


def reference(x, ids, scores, w1, w2, situ):
    slots = torch.zeros((*ids.shape, x.size(1)), dtype=torch.float32, device=x.device)
    base = dist.get_rank() * w1.size(0)
    for expert in range(w1.size(0)):
        token, slot = torch.where(ids == base + expert)
        if not token.numel():
            continue
        gate, up = F.linear(x[token], w1[expert]).float().chunk(2, dim=-1)
        if situ is None:
            value = F.silu(gate) * up
        else:
            beta, linear_beta = situ
            value = gate.sigmoid() * beta * torch.tanh(gate / beta) * linear_beta * torch.tanh(up / linear_beta)
        value = value.bfloat16()
        expert_output = F.linear(value.float(), w2[expert].float())
        slots[token, slot] = (expert_output * scores[token, slot, None]).bfloat16().float()
    out = slots.sum(dim=1)
    dist.all_reduce(out)
    return out.chunk(dist.get_world_size())[dist.get_rank()].bfloat16()


def run(hidden, intermediate, local_experts, tokens, topk, *, empty_rank=False, situ=None):
    rank, world = dist.get_rank(), dist.get_world_size()
    experts = local_experts * world
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda")
    ids = torch.rand((tokens, experts), device="cuda").topk(topk).indices
    scores = torch.rand((tokens, topk), device="cuda").softmax(dim=-1)
    ids[::11, -1] = -1
    ids[::29] = -1
    active = 0 if empty_rank and rank == world - 1 else tokens
    ids[active:] = -1
    w1 = torch.randn((local_experts, 2 * intermediate, hidden), dtype=torch.bfloat16, device="cuda") / hidden**0.5
    w2 = torch.randn((local_experts, hidden, intermediate), dtype=torch.bfloat16, device="cuda") / intermediate**0.5
    l1, l2 = deep_gemm.transform_weights_for_bf16_mega_moe_sm90(w1, w2)
    activation = "swiglu" if situ is None else "situ"
    buffer = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
        dist.group.WORLD, experts, tokens, topk, hidden, intermediate, use_fp8_dispatch=False,
        activation=activation,
    )
    assert buffer.x.dtype == buffer.l1_acts.dtype == buffer.l2_acts.dtype == torch.bfloat16
    assert buffer.x_sf.numel() == buffer.l1_acts_sf.numel() == buffer.l2_acts_sf.numel() == 0
    buffer.x[:tokens].copy_(x)
    buffer.topk_idx[:tokens].copy_(ids)
    buffer.topk_weights[:tokens].copy_(scores)
    output = torch.empty_like(x[:active])
    stats = torch.zeros(local_experts, device="cuda", dtype=torch.int32)
    inputs = all_ranks(x), all_ranks(ids), all_ranks(scores)
    expected = reference(*inputs, w1, w2, situ)[:active]
    expected_counts = torch.bincount(inputs[1][inputs[1] >= 0], minlength=experts)
    expected_counts = expected_counts.chunk(world)[rank]
    for step in (1, 2):
        deep_gemm.sm90_bf16_mega_moe(
            output, l1, l2, buffer, stats, fast_math=False, activation=activation,
            situ_beta=(situ[0] if situ else None), situ_linear_beta=(situ[1] if situ else None),
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(stats, (step * expected_counts).int())
        torch.testing.assert_close(output, expected, rtol=0.04, atol=0.008)
        assert torch.count_nonzero(output[::29]) == 0
    if rank == 0:
        print(f"SM90 BF16 MegaMoE: {world} ranks, {tokens} rows, H={hidden}, I={intermediate}, topk={topk}, empty_rank={empty_rank}, activation={activation} PASS", flush=True)
    dist.barrier()
    buffer.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m2-shape", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    assert torch.cuda.get_device_capability()[0] == 9
    torch.manual_seed(42 + int(os.environ["RANK"]))
    dist.init_process_group("nccl")
    torch.backends.cuda.matmul.allow_tf32 = False
    run(256, 128, 4, 63, 3)
    if dist.get_world_size() > 1:
        run(256, 128, 4, 63, 3, empty_rank=True)
    run(256, 128, 4, 63, 3, situ=(2.0, 1.5))
    if args.m2_shape:
        assert dist.get_world_size() == 8
        run(1536, 1536, 64, 1024, 12)
        run(1536, 1536, 64, 1024, 12, situ=(10.0, 10.0))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
