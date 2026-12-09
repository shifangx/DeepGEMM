"""Fused latent and shared expert projections around Hopper BF16 MegaMoE."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .. import _C
from . import SM90SymmBuffer, sm90_bf16_mega_moe


@triton.jit
def _pack_latent_and_shared(
    front, latent, tail, latent_stride: tl.constexpr,
    LATENT: tl.constexpr, SHARED: tl.constexpr, BETA: tl.constexpr,
    LINEAR_BETA: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    front_row = front + row * (LATENT + 2 * SHARED)
    latent_col = col < LATENT
    latent_value = tl.load(front_row + col, latent_col, other=0)
    tl.store(latent + row * latent_stride + col, latent_value, latent_col)

    shared_col = col - LATENT
    shared_mask = (shared_col >= 0) & (shared_col < SHARED)
    gate = tl.load(front_row + LATENT + 2 * shared_col, shared_mask, other=0).to(tl.float32)
    up = tl.load(front_row + LATENT + 2 * shared_col + 1, shared_mask, other=0).to(tl.float32)
    gate = BETA * libdevice.tanh(gate / BETA) / (1.0 + tl.exp(-gate))
    up = LINEAR_BETA * libdevice.tanh(up / LINEAR_BETA)
    tl.store(tail + row * (LATENT + SHARED) + col, gate * up, shared_mask)


def pack_sm90_bf16_latent_weights(
    latent_down: torch.Tensor,
    latent_up: torch.Tensor,
    shared_gate_up: torch.Tensor,
    shared_down: torch.Tensor,
    *,
    sink_gate: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack bias-free BF16 projections. Shared FC1 uses adjacent gate/up rows."""
    weights = (latent_down, latent_up, shared_gate_up, shared_down)
    if any(w.ndim != 2 or w.dtype != torch.bfloat16 or w.device != latent_down.device for w in weights):
        raise ValueError('Latent and shared weights must be two-dimensional BF16 tensors on the same device')
    latent, hidden = latent_down.shape
    shared = shared_down.size(1)
    if (latent_up.shape != (hidden, latent) or shared_gate_up.shape != (2 * shared, hidden)
            or shared_down.shape != (hidden, shared)):
        raise ValueError('Latent and shared projection shapes do not match')
    if not (math.isfinite(sink_gate) and 0 < sink_gate <= 1 and math.frexp(sink_gate)[0] == 0.5):
        raise ValueError('Fused BF16 shared FC2 requires a fixed power-of-two sink gate in (0, 1]')
    front = torch.cat((latent_down, shared_gate_up), dim=0).contiguous()
    tail = torch.cat((latent_up, shared_down * sink_gate), dim=1).contiguous()
    return front, tail


def sm90_bf16_mega_moe_latent(
    x: torch.Tensor,
    l1_weights: torch.Tensor,
    l2_weights: torch.Tensor,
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
    """Run the fused front, routed experts and fused tail with preloaded routing."""
    rows, hidden = x.shape
    latent = sym_buffer.hidden
    shared = tail_weight.size(1) - latent
    if (rows > sym_buffer.num_max_tokens_per_rank or shared <= 0
            or tail_weight.size(0) != hidden or front_weight.shape != (latent + 2 * shared, hidden)):
        raise ValueError('Packed latent projections do not match the input or symmetric buffer')
    if not all(math.isfinite(beta) and beta > 0 for beta in (shared_beta, shared_linear_beta)):
        raise ValueError('Shared SiTU betas must be positive and finite')
    result = x.new_empty((rows, hidden))
    if rows:
        front = x.new_empty((rows, latent + 2 * shared))
        tail = x.new_empty((rows, latent + shared))
        _C.bf16_gemm_nt(x, front_weight, front)
        block = 256
        _pack_latent_and_shared[(rows, triton.cdiv(latent + shared, block))](
            front, sym_buffer.x, tail, sym_buffer.x.stride(0), latent, shared,
            shared_beta, shared_linear_beta, block,
        )
    routed = x.new_empty((rows, latent))
    sm90_bf16_mega_moe(
        routed, l1_weights, l2_weights, sym_buffer, fast_math=fast_math,
        activation='situ', situ_beta=situ_beta, situ_linear_beta=situ_linear_beta,
    )
    if rows:
        tail[:, :latent].copy_(routed)
        _C.bf16_gemm_nt(tail, tail_weight, result)
    return result
