"""Time the standalone FP8 latent/shared MegaMoE path at the 8K prefill shape."""

import argparse
import os
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 1 or args.iterations < 1:
        parser.error("warmup and iterations must be positive")

    import torch
    import torch.distributed as dist
    import deep_gemm
    from deep_gemm.mega.fp8_latent import (
        pack_sm90_fp8_latent_weights,
        prepare_sm90_fp8_expert_weights,
        sm90_fp8_mega_moe_latent,
    )

    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise SystemExit("Hopper SM90 GPUs are required.")
    if int(os.environ["WORLD_SIZE"]) != 8:
        raise SystemExit("Launch eight ranks with torch.distributed.run.")
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.manual_seed(100 + rank)

    rows, hidden, latent, shared, local_experts, topk = 1024, 3072, 1536, 3072, 64, 12
    experts = dist.get_world_size() * local_experts

    def weight(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16) / shape[-1] ** 0.5

    x = weight(rows, hidden)
    w1 = weight(local_experts, 2 * latent, latent)
    w2 = weight(local_experts, latent, latent)
    front, tail = pack_sm90_fp8_latent_weights(
        weight(latent, hidden), weight(hidden, latent),
        weight(2 * shared, hidden), weight(hidden, shared), sink_gate=0.125,
    )
    packed_w1, packed_w2 = prepare_sm90_fp8_expert_weights(w1, w2)
    buffer = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
        dist.group.WORLD, experts, rows, topk, latent, latent,
        use_fp8_dispatch=True, activation="situ",
    )
    routing_logits = torch.rand((rows, experts), device="cuda")
    values, indices = routing_logits.topk(topk)
    buffer.topk_idx[:rows].copy_(indices)
    buffer.topk_weights[:rows].copy_(values.softmax(dim=-1))

    def forward():
        return sm90_fp8_mega_moe_latent(
            x, packed_w1, packed_w2, front, tail, buffer,
            situ_beta=10.0, situ_linear_beta=10.0,
            shared_beta=10.0, shared_linear_beta=10.0, fast_math=False,
        )

    for _ in range(args.warmup):
        result = forward()
    torch.cuda.synchronize()
    if not torch.isfinite(result).all().item():
        raise RuntimeError("MegaMoE output contains non-finite values")

    times = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(args.iterations):
        dist.barrier(device_ids=[device])
        start.record()
        forward()
        end.record()
        end.synchronize()
        elapsed = torch.tensor(start.elapsed_time(end), device="cuda")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        times.append(elapsed.item())
    if rank == 0:
        print(f"Synthetic 8K FP8 MegaMoE layer, median of rank-max GPU time: {median(times):.3f} ms")
    dist.barrier(device_ids=[device])
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
