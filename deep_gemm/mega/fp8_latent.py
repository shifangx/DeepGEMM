"""Hopper FP8 routed experts with BF16 latent/shared projections and I/O.

Only the routed L1/L2 weights and activations are FP8. Router, shared SiTU,
latent projections and output accumulation retain the BF16 case's precision.
"""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .. import _C
from . import SM90SymmBuffer, fp8_mega_moe, transform_weights_for_mega_moe_sm90
from .bf16_latent import pack_sm90_bf16_latent_weights

# These projections deliberately have exactly the BF16 baseline's layout.
pack_sm90_fp8_latent_weights = pack_sm90_bf16_latent_weights


def quantize_sm90_fp8_weights(weight: torch.Tensor):
    """Quantize natural (E,N,K) BF16 weights with FP32 block-(128,128) scales.

    Process one expert at a time to bound the FP32 packing workspace. Call
    before timing; the returned tensors own their storage.
    """
    if (weight.ndim != 3 or weight.dtype != torch.bfloat16
            or not weight.is_contiguous() or any(s <= 0 for s in weight.shape)
            or weight.size(1) % 128 or weight.size(2) % 128):
        raise ValueError('Expected contiguous BF16 (E,N,K) weights with N/K divisible by 128')
    experts, n, k = weight.shape
    packed = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scales = torch.empty((experts, n // 128, k // 128), device=weight.device, dtype=torch.float32)
    for expert in range(experts):
        blocks = weight[expert].view(n // 128, 128, k // 128, 128).float()
        sf = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-4) / 448.0
        packed[expert].copy_((blocks / sf[:, None, :, None]).to(packed.dtype).view(n, k))
        scales[expert].copy_(sf)
    return packed, scales


def prepare_sm90_fp8_expert_weights(l1: torch.Tensor, l2: torch.Tensor):
    """Quantize then interleave gate/up; block scales stay in natural layout."""
    return transform_weights_for_mega_moe_sm90(
        quantize_sm90_fp8_weights(l1), quantize_sm90_fp8_weights(l2))


@triton.jit
def _pack_latent_fp8_and_shared(
    front, latent, latent_sf, tail,
    LATENT: tl.constexpr, SHARED: tl.constexpr,
    BETA: tl.constexpr, LINEAR_BETA: tl.constexpr,
):
    row = tl.program_id(0)
    block = tl.program_id(1)
    col = block * 128 + tl.arange(0, 128)
    front_row = front + row * (LATENT + 2 * SHARED)
    # Each latent block has one FP32 scale for 128 contiguous K elements.
    if block < LATENT // 128:
        value = tl.load(front_row + col).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(value), 0), 1e-4) / 448.0
        tl.store(latent + row * LATENT + col, value / scale)
        tl.store(latent_sf + row * (LATENT // 128) + block, scale)
    else:
        shared_col = col - LATENT
        mask = shared_col < SHARED
        gate = tl.load(front_row + LATENT + 2 * shared_col, mask, other=0).to(tl.float32)
        up = tl.load(front_row + LATENT + 2 * shared_col + 1, mask, other=0).to(tl.float32)
        gate = BETA * libdevice.tanh(gate / BETA) / (1.0 + tl.exp(-gate))
        up = LINEAR_BETA * libdevice.tanh(up / LINEAR_BETA)
        tl.store(tail + row * (LATENT + SHARED) + col, gate * up, mask)


def sm90_fp8_mega_moe_latent(
    x: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    front_weight: torch.Tensor,
    tail_weight: torch.Tensor,
    sym_buffer: SM90SymmBuffer,
    *,
    situ_beta: float,
    situ_linear_beta: float,
    shared_beta: float,
    shared_linear_beta: float,
    fast_math: bool = True,
) -> torch.Tensor:
    """Run BF16 front -> FP8 routed SiTU MegaMoE -> BF16 tail.

    Routing must be preloaded in ``topk_idx`` / ``topk_weights``. Empty ranks
    still participate in expert communication. Quantization of latent input
    and shared SiTU packing is included in the forward, as is L2 requantization.
    """
    if not isinstance(sym_buffer, SM90SymmBuffer) or not sym_buffer.use_fp8_dispatch:
        raise ValueError('FP8 latent fusion requires an FP8 SM90SymmBuffer')
    if sym_buffer.activation != 'situ':
        raise ValueError('FP8 latent fusion requires a SiTU symmetric buffer')
    if (x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or x.device != sym_buffer.buffer.device):
        raise ValueError('Input must be contiguous BF16 on the symmetric buffer device')
    rows, hidden = x.shape
    latent = sym_buffer.hidden
    shared = tail_weight.size(1) - latent
    if (rows > sym_buffer.num_max_tokens_per_rank or shared <= 0
            or tail_weight.shape != (hidden, latent + shared)
            or front_weight.shape != (latent + 2 * shared, hidden)):
        raise ValueError('Packed projections do not match the input or symmetric buffer')
    for weight in (front_weight, tail_weight):
        if weight.dtype != x.dtype or weight.device != x.device or not weight.is_contiguous():
            raise ValueError('Packed projections must be contiguous BF16 on the input device')
    if not all(math.isfinite(b) and b > 0 for b in
               (situ_beta, situ_linear_beta, shared_beta, shared_linear_beta)):
        raise ValueError('SiTU betas must be positive and finite')
    result = x.new_empty((rows, hidden))
    if rows:
        front = x.new_empty((rows, latent + 2 * shared))
        tail = x.new_empty((rows, latent + shared))
        _C.bf16_gemm_nt(x, front_weight, front)
        _pack_latent_fp8_and_shared[(rows, triton.cdiv(latent + shared, 128))](
            front, sym_buffer.x, sym_buffer.x_sf, tail,
            latent, shared, shared_beta, shared_linear_beta,
        )
    routed = x.new_empty((rows, latent))
    fp8_mega_moe(
        routed, l1_weights, l2_weights, sym_buffer, fast_math=fast_math,
        recipe=(128, 128, 128), activation='situ',
        situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
    )
    if rows:
        tail[:, :latent].copy_(routed)
        _C.bf16_gemm_nt(tail, tail_weight, result)
    return result
