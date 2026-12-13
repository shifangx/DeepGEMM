# Hopper FP8 latent MegaMoE for IQuest-M2

This branch extends `shifang/megamoe-h200-situ-bf16-2026-12-09`.
`deep_gemm.mega.fp8_latent.sm90_fp8_mega_moe_latent` implements the same
bias-free latent/shared MoE with FP8 routed experts. It reuses the SM90 FP8
MegaMoE L1/L2 kernels and their SiTU epilogue.

| Stage | Precision |
| --- | --- |
| Input/output, fused latent/shared front and tail projections | BF16 |
| Shared expert SiTU | FP32 arithmetic, BF16 storage |
| Routed L1/L2 weights | E4M3, natural block-(128,128) FP32 scales |
| Latent dispatch | E4M3, dynamic per-token/per-128-channel FP32 scales |
| Routed SiTU and router weighting | Existing SM90 SiTU epilogue |
| L2 input | E4M3, dynamic per-64-channel scales in the existing epilogue |
| Combine slots/output | BF16 |

The front pack kernel computes shared SiTU and quantizes the latent input in
one launch. Quantization and internal expert communication are included in the
forward timing. `prepare_sm90_fp8_expert_weights` converts BF16 expert weights
before timing, one expert at a time to bound packing memory. Packed weights
and scales must remain alive through all calls and graph replays.

The caller supplies an FP8 `SM90SymmBuffer` with `activation='situ'`, preloads
routing IDs/weights, and retains the buffer across calls. Empty ranks still
call the function to serve remote expert work. Latent/shared projections are
packed with `pack_sm90_fp8_latent_weights` and a power-of-two sink gate. The
module does not modify a model's attention, router, embeddings or norms.

After building/installing with the desired PyTorch/CUDA ABI, run from outside
the source directory (to avoid shadowing the installed extension):

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  /path/to/DeepGEMM/tests/test_sm90_fp8_mega_moe_latent.py
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  /path/to/DeepGEMM/scripts/benchmark_sm90_fp8_latent.py
```

The test compares against independent unfused FP8 projections, quantization,
expert GEMMs and distributed combination. It also reports FP8 versus the BF16
oracle's normalized RMSE. Cases include 63 rows with an empty rank, repeated
buffer use, and the production shape: 1,024 rows/rank, hidden 3,072, latent
and intermediate 1,536, shared 3,072, 64 local experts and top-12 on eight
ranks. These are synthetic numerical/performance tests, not model quality tests.
