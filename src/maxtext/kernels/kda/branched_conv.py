# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""2-Core TPU v4 Pallas fused kernel for branched causal depthwise conv + SiLU + optional L2-norm.

Implements `kda_branched_conv_silu_l2norm` with exact `f32` accumulation, `@jax.custom_vjp`,
zero HBM materialization of `acc` / `silu(acc)`, and zero XLA `scatter` ops on the full sequence.

Architecture (TPU v4 2-core MegaCore):
  1. Time-split 2-core grid `(B, 2, n_half)` with `dimension_semantics=("parallel", "parallel", "arbitrary")`,
     splitting `[0, T/2)` on core 0 and `[T/2, T)` on core 1 (`B_T in {128, 256, 512}`). Works at 100%
     2-core utilization even when `B == 1, C == 128` (`v_f`) while keeping full `head_dim` on-core for
     zero-communication L2-norm (`qk_f`, `C = 2 * dk = 512`).
  2. Single-pass aligned `T(8, 128)` linear causal depthwise conv via an 8-row VMEM halo + `pltpu.roll`,
     matching `olmoe3.sparse_branched_causal_depthwise_conv` bit-for-bit (`tap 3 / lag 0` unconditional,
     `tap 2 / lag 1` bit 2, `tap 1 / lag 2` bit 1, `tap 0 / lag 3` bit 0).
  3. Mosaic-safe sparse branch-jump patching (`M <= 4096`): pre-sorts jumps by `dst` with binary-searched
     per-block ranges in SMEM and executes aligned 8-row HBM `async_copy` reads only on the `<1%` of tiles
     that actually contain jumps, accumulating multiple jumps per `dst` in `f32` VMEM.
  4. In-VMEM `SiLU` + optional per-head `_l2_normalize(..., eps=1e-6)` (`q` scaled by `q_scale`, `k` unit),
     streaming `(q, k)` directly as two separate tensors when `l2_norm=True` (zero HBM concat/slice).
  5. Single-pass reverse-sweep `@jax.custom_vjp` backward (`t_rev = 0 .. n_half - 1`):
     - Recomputes `acc` and `silu` in VMEM (saves ONLY inputs + tiny int32 jump plan, zero `acc` saved).
     - Exact `T/2` boundary epilogue on core 0 (`t_rev == 0`) including branch jumps targeting `[T/2, T/2 + 8)`.
     - Streams linear `dx` directly via Mosaic `BlockSpec` with only 48 KB of reverse carry state.
     - Accumulates per-core `dw` in `f32` VMEM and emits jump gradients into core-disjoint 8-row slabs.
     - Applies jump gradients to `dx` via a 2-core in-place (`input_output_aliases`) sorted-`src` Pallas pass
       that accumulates all sibling branches per 8-row slab in exact `f32` before casting back to `x.dtype`.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

_KERNEL_SIZE = 4
_SUBLANE = 8
_LANE = 128
_VALID_BLOCK_TS = (128, 256, 512)
_MAX_DIM = 1024
_MAX_TILE_ELEMS = 131072
_MAX_SMEM_BYTES = 512 * 1024


class ConvJumpPlan(NamedTuple):
  """Pre-sorted sparse branch-jump metadata for `kda_branched_conv_silu_l2norm`.

  All fields are compact `int32` arrays (`<= ~80 KB` total at `B=1, T=262144, M=4096`)
  that can be computed once per batch via `prepare_conv_jump_plan` or automatically
  inside `kda_branched_conv_silu_l2norm`.
  """

  dst_s: jax.Array          # int32[B, M]: dst sorted ascending (invalid = T)
  src_s: jax.Array          # int32[B, M]: src in dst-sorted order (invalid = T)
  tap_s: jax.Array          # int32[B, M]: tap in dst-sorted order (invalid = 0)
  block_start: jax.Array    # int32[B, n_total]: first jump index per block
  block_count: jax.Array    # int32[B, n_total]: jump count per block
  src_by_src: jax.Array     # int32[B, M]: src sorted ascending (invalid = T)
  dval_slot_by_src: jax.Array  # int32[B, M]: slot index in d_jump_val[B, M_pad, C]
  src_ranges: jax.Array     # int32[B, 3]: [0, src_split_at_half_t, n_valid]


def _is_tpu_context() -> bool:
  if jax.default_backend() == "tpu":
    return True
  mesh = jax.sharding.get_abstract_mesh()
  if mesh is not None and getattr(mesh, "abstract_device", None) is not None:
    return getattr(mesh.abstract_device, "platform", None) == "tpu"
  return False


def _choose_block_t(seq_len: int, dim: int, block_t: int | None) -> int | None:
  """Select a 2-core Mosaic-legal time tile size `B_T`, or `None` if unsupported."""
  if seq_len < 2 * _LANE or dim < _LANE or dim > _MAX_DIM:
    return None
  if block_t is not None:
    if (
        block_t in _VALID_BLOCK_TS
        and _SUBLANE % (block_t // _LANE) == 0
        and seq_len % (2 * block_t) == 0
        and block_t * dim <= _MAX_TILE_ELEMS
    ):
      return block_t
    return None
  if dim <= 256:
    candidates = (512, 256, 128)
  elif dim <= 512:
    candidates = (256, 128)
  else:
    candidates = (128,)
  for cand in candidates:
    if seq_len % (2 * cand) == 0 and cand * dim <= _MAX_TILE_ELEMS:
      return cand
  return None


def _can_use_tpu_pallas(
    x: jax.Array,
    conv_w: jax.Array,
    conv_linear_mask: jax.Array,
    *,
    num_jumps: int,
    l2_norm: bool,
    head_dim: int | None,
    output_dtype: jnp.dtype,
    block_t: int | None,
    interpret: bool | pltpu.InterpretParams,
) -> tuple[bool, int | None]:
  """Check whether all shapes/dtypes satisfy TPU v4 2-core Mosaic VMEM/SMEM constraints."""
  if x.ndim != 3 or conv_w.ndim != 2 or conv_linear_mask.ndim != 2:
    return False, None
  bsz, seq_len, dim = x.shape
  if (
      bsz < 1
      or seq_len < 2 * _LANE
      or dim < _LANE
      or dim > _MAX_DIM
      or conv_w.shape != (dim, _KERNEL_SIZE)
      or conv_linear_mask.shape != (bsz, seq_len)
  ):
    return False, None
  if dim % _LANE != 0:
    return False, None
  if x.dtype not in (jnp.bfloat16, jnp.float32) or conv_w.dtype not in (jnp.bfloat16, jnp.float32):
    return False, None
  if output_dtype not in (jnp.bfloat16, jnp.float32):
    return False, None
  if l2_norm:
    if dim % 2 != 0:
      return False, None
    half_c = dim // 2
    hd = half_c if head_dim is None else int(head_dim)
    if hd <= 0 or half_c % _LANE != 0 or hd % _LANE != 0 or half_c % hd != 0:
      return False, None
  chosen_bt = _choose_block_t(seq_len, dim, block_t)
  if chosen_bt is None:
    return False, None
  if num_jumps > 0:
    n_total = seq_len // chosen_bt
    smem_fwd_bwd1 = bsz * (3 * num_jumps + 2 * n_total) * 4 + 4
    smem_bwd2 = bsz * (2 * num_jumps + 3) * 4 + 8
    if max(smem_fwd_bwd1, smem_bwd2) > _MAX_SMEM_BYTES:
      return False, None
  if bool(interpret) or _is_tpu_context():
    return True, chosen_bt
  return False, None


def _dval_padded_rows(num_jumps: int) -> int:
  """Smallest multiple of 8 guaranteed to fit core-0 + 8-row-aligned core-1 jump slabs."""
  return ((num_jumps + _SUBLANE - 2) // _SUBLANE + 1) * _SUBLANE


def prepare_conv_jump_plan(
    jump_dst: jax.Array,
    jump_src: jax.Array,
    jump_tap: jax.Array,
    jump_valid: jax.Array | None = None,
    *,
    seq_len: int,
    block_t: int,
) -> ConvJumpPlan:
  """Pre-sort `[B, M]` sparse branch jumps into `dst`-ordered and `src`-ordered metadata.

  Can be called once per batch and reused across layers, or invoked automatically inside
  `kda_branched_conv_silu_l2norm`. Uses zero `scatter` ops (`argsort` + `searchsorted`).
  """
  bsz, num_jumps = jump_dst.shape
  n_total = seq_len // block_t
  n_half = n_total // 2
  half_t = seq_len // 2

  dst = jump_dst.astype(jnp.int32)
  src = jump_src.astype(jnp.int32)
  tap = jump_tap.astype(jnp.int32)
  valid = (dst >= 0) & (dst < seq_len) & (src >= 0) & (src < seq_len) & (tap >= 0) & (tap < _KERNEL_SIZE)
  if jump_valid is not None:
    valid = valid & jump_valid.astype(jnp.bool_)

  dst_clean = jnp.where(valid, dst, jnp.int32(seq_len))
  src_clean = jnp.where(valid, src, jnp.int32(seq_len))
  tap_clean = jnp.where(valid, tap, jnp.int32(0))

  b_idx = jnp.arange(bsz, dtype=jnp.int32)[:, None]
  order_dst = jnp.argsort(dst_clean, axis=-1, stable=True)
  dst_s = dst_clean[b_idx, order_dst]
  src_s = src_clean[b_idx, order_dst]
  tap_s = tap_clean[b_idx, order_dst]
  valid_s = valid[b_idx, order_dst]

  blk_s = jnp.where(valid_s, lax.div(dst_s, jnp.int32(block_t)), jnp.int32(n_total))
  block_ids = jnp.arange(n_total, dtype=jnp.int32)
  block_start = jax.vmap(lambda a: jnp.searchsorted(a, block_ids, side="left"))(blk_s).astype(jnp.int32)
  block_end = jax.vmap(lambda a: jnp.searchsorted(a, block_ids, side="right"))(blk_s).astype(jnp.int32)
  block_count = (block_end - block_start).astype(jnp.int32)

  # Core 0 owns dst < T/2 (indices [0, c0_count)); core 1 owns dst >= T/2 (indices [c0_count, n_valid)).
  # Shift core 1's d_jump_val slab start up to the next multiple of 8 so core 0 and core 1 write
  # strictly disjoint 8-row HBM slabs in BWD Kernel 1.
  c0_count = block_start[:, n_half]  # [B]
  pad_shift = lax.rem(jnp.int32(_SUBLANE) - lax.rem(c0_count, jnp.int32(_SUBLANE)), jnp.int32(_SUBLANE))
  j_arange = jnp.arange(num_jumps, dtype=jnp.int32)[None, :]
  dval_slot_dst = jnp.where(j_arange < c0_count[:, None], j_arange, j_arange + pad_shift[:, None]).astype(jnp.int32)

  order_src = jnp.argsort(src_s, axis=-1, stable=True)
  src_by_src = src_s[b_idx, order_src]
  dval_slot_by_src = dval_slot_dst[b_idx, order_src]
  src_split = jax.vmap(lambda a: jnp.searchsorted(a, jnp.int32(half_t), side="left"))(src_by_src).astype(jnp.int32)
  n_valid = jax.vmap(lambda a: jnp.searchsorted(a, jnp.int32(seq_len), side="left"))(src_by_src).astype(jnp.int32)
  zeros_b = jnp.zeros((bsz,), dtype=jnp.int32)
  src_ranges = jnp.stack([zeros_b, src_split, n_valid], axis=-1)  # [B, 3]

  return ConvJumpPlan(
      dst_s=dst_s,
      src_s=src_s,
      tap_s=tap_s,
      block_start=block_start,
      block_count=block_count,
      src_by_src=src_by_src,
      dval_slot_by_src=dval_slot_by_src,
      src_ranges=src_ranges,
  )


def _unpack_mask_tile(
    mtile: jax.Array,
    g_t: jax.Array,
    *,
    block_t: int,
    dim: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Unpack `(8, 128)` int32 tile into `(m0, m1, m2)` each `f32[block_t, dim]` (f32 sum & transpose)."""
  n_mrows_per_tile = block_t // _LANE
  tiles_per_mblk = _SUBLANE // n_mrows_per_tile
  sub = lax.rem(g_t, jnp.int32(tiles_per_mblk)) * jnp.int32(n_mrows_per_tile)
  row_iota = lax.broadcasted_iota(jnp.int32, (_SUBLANE, _LANE), 0)
  # Mask to 3 bits [0..7] so float32 represents every mask value exactly through f32 reduce & XLU transpose.
  mtile_f = lax.bitwise_and(mtile, jnp.int32(7)).astype(jnp.float32)
  chunks = []
  for k in range(n_mrows_per_tile):
    row_k = jnp.sum(jnp.where(row_iota == (sub + k), mtile_f, jnp.float32(0.0)), axis=0, keepdims=True)
    col_128 = jnp.transpose(jnp.broadcast_to(row_k, (_LANE, _LANE)))
    chunks.append(col_128)
  m_bt_128 = (chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=0)).astype(jnp.int32)
  m0_128 = lax.bitwise_and(m_bt_128, jnp.int32(1)).astype(jnp.float32)
  m1_128 = lax.bitwise_and(lax.shift_right_logical(m_bt_128, jnp.int32(1)), jnp.int32(1)).astype(jnp.float32)
  m2_128 = lax.bitwise_and(lax.shift_right_logical(m_bt_128, jnp.int32(2)), jnp.int32(1)).astype(jnp.float32)
  n_rep = dim // _LANE
  if n_rep == 1:
    return m0_128, m1_128, m2_128
  return (
      jnp.concatenate([m0_128] * n_rep, axis=1),
      jnp.concatenate([m1_128] * n_rep, axis=1),
      jnp.concatenate([m2_128] * n_rep, axis=1),
  )


def _unpack_mid_mask_8(mid_m_8_128: jax.Array, *, dim: int) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Unpack `(8, 128)` int32 boundary mask into `(m0, m1, m2)` each `f32[8, dim]`."""
  m0_128 = lax.bitwise_and(mid_m_8_128, jnp.int32(1)).astype(jnp.float32)
  m1_128 = lax.bitwise_and(lax.shift_right_logical(mid_m_8_128, jnp.int32(1)), jnp.int32(1)).astype(jnp.float32)
  m2_128 = lax.bitwise_and(lax.shift_right_logical(mid_m_8_128, jnp.int32(2)), jnp.int32(1)).astype(jnp.float32)
  n_rep = dim // _LANE
  if n_rep == 1:
    return m0_128, m1_128, m2_128
  return (
      jnp.concatenate([m0_128] * n_rep, axis=1),
      jnp.concatenate([m1_128] * n_rep, axis=1),
      jnp.concatenate([m2_128] * n_rep, axis=1),
  )


def _l2_norm_half_fwd(
    y_half: jax.Array,
    *,
    head_dim: int,
    scale: float,
    eps: float,
) -> jax.Array:
  """Apply per-head `rsqrt(sum(y^2) + eps) * scale` in `f32` to `[N, half_c]`."""
  half_c = y_half.shape[-1]
  n_heads = half_c // head_dim
  eps_f = jnp.float32(eps)
  scale_f = jnp.float32(scale)
  if n_heads == 1:
    inv = lax.rsqrt(jnp.sum(y_half * y_half, axis=-1, keepdims=True) + eps_f)
    return y_half * (inv * scale_f) if scale != 1.0 else y_half * inv
  parts = []
  for h in range(n_heads):
    yh = y_half[:, h * head_dim : (h + 1) * head_dim]
    inv = lax.rsqrt(jnp.sum(yh * yh, axis=-1, keepdims=True) + eps_f)
    parts.append(yh * (inv * scale_f) if scale != 1.0 else yh * inv)
  return jnp.concatenate(parts, axis=-1)


def _l2_norm_half_bwd(
    y_half: jax.Array,
    d_out: jax.Array,
    *,
    head_dim: int,
    scale: float,
    eps: float,
) -> jax.Array:
  """Exact `f32` VJP of `_l2_norm_half_fwd` for `[N, half_c]`."""
  half_c = y_half.shape[-1]
  n_heads = half_c // head_dim
  eps_f = jnp.float32(eps)
  scale_f = jnp.float32(scale)
  if n_heads == 1:
    inv = lax.rsqrt(jnp.sum(y_half * y_half, axis=-1, keepdims=True) + eps_f)
    y_unit = y_half * inv
    g = d_out * scale_f if scale != 1.0 else d_out
    dot = jnp.sum(g * y_unit, axis=-1, keepdims=True)
    return inv * (g - y_unit * dot)
  parts = []
  for h in range(n_heads):
    sl = slice(h * head_dim, (h + 1) * head_dim)
    yh = y_half[:, sl]
    dh = d_out[:, sl]
    inv = lax.rsqrt(jnp.sum(yh * yh, axis=-1, keepdims=True) + eps_f)
    y_unit = yh * inv
    g = dh * scale_f if scale != 1.0 else dh
    dot = jnp.sum(g * y_unit, axis=-1, keepdims=True)
    parts.append(inv * (g - y_unit * dot))
  return jnp.concatenate(parts, axis=-1)


def _silu_l2norm_bwd_tile(
    acc: jax.Array,
    dy_or_dq: jax.Array,
    dk_opt: jax.Array | None,
    *,
    l2_norm: bool,
    head_dim: int,
    q_scale: float,
    eps: float,
) -> jax.Array:
  """Compute `d_acc` (`f32[N, C]`) from `acc` and upstream output cotangent(s)."""
  sig = jax.nn.sigmoid(acc)
  if l2_norm:
    y = acc * sig
    half_c = acc.shape[-1] // 2
    dy_q = _l2_norm_half_bwd(y[:, :half_c], dy_or_dq, head_dim=head_dim, scale=q_scale, eps=eps)
    dy_k = _l2_norm_half_bwd(y[:, half_c:], dk_opt, head_dim=head_dim, scale=1.0, eps=eps)
    dy = jnp.concatenate([dy_q, dy_k], axis=-1)
  else:
    dy = dy_or_dq
  d_silu = sig * (jnp.float32(1.0) + acc * (jnp.float32(1.0) - sig))
  return dy * d_silu


def _fwd_pallas_impl(
    x: jax.Array,
    conv_w: jax.Array,
    conv_linear_mask: jax.Array,
    jump_plan: ConvJumpPlan | None,
    *,
    l2_norm: bool,
    head_dim: int,
    q_scale: float,
    eps: float,
    output_dtype: jnp.dtype,
    block_t: int,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """2-core TPU v4 Pallas forward kernel for branched causal depthwise conv + SiLU + optional L2-norm."""
  bsz, seq_len, dim = x.shape
  half_t = seq_len // 2
  n_half = half_t // block_t
  n_mrows_total = seq_len // _LANE
  n_mrows_pad = ((n_mrows_total + _SUBLANE - 1) // _SUBLANE) * _SUBLANE
  mask_blk_rows = _SUBLANE
  tiles_per_mblk = mask_blk_rows // (block_t // _LANE)
  has_jumps = jump_plan is not None and jump_plan.dst_s.shape[1] > 0

  w_8c = jnp.pad(jnp.transpose(conv_w.astype(jnp.float32)), ((0, _SUBLANE - _KERNEL_SIZE), (0, 0)))
  mask_3d = conv_linear_mask.astype(jnp.int32).reshape(bsz, n_mrows_total, _LANE)
  if n_mrows_pad > n_mrows_total:
    mask_3d = jnp.pad(mask_3d, ((0, 0), (0, n_mrows_pad - n_mrows_total), (0, 0)))
  mid_halo = x[:, half_t - _SUBLANE : half_t, :]  # [B, 8, C]

  if l2_norm:
    half_c = dim // 2
    out_shape = (
        jax.ShapeDtypeStruct((bsz, seq_len, half_c), output_dtype),
        jax.ShapeDtypeStruct((bsz, seq_len, half_c), output_dtype),
    )
    out_specs = (
        pl.BlockSpec((1, block_t, half_c), lambda b, c, t, *_: (b, c * n_half + t, 0)),
        pl.BlockSpec((1, block_t, half_c), lambda b, c, t, *_: (b, c * n_half + t, 0)),
    )
  else:
    out_shape = jax.ShapeDtypeStruct((bsz, seq_len, dim), output_dtype)
    out_specs = pl.BlockSpec((1, block_t, dim), lambda b, c, t, *_: (b, c * n_half + t, 0))

  def _kernel(*args):
    idx = 0
    if has_jumps:
      dst_s_ref = args[idx]; idx += 1
      src_s_ref = args[idx]; idx += 1
      tap_s_ref = args[idx]; idx += 1
      block_start_ref = args[idx]; idx += 1
      block_count_ref = args[idx]; idx += 1
    x_tile_ref = args[idx]; idx += 1
    mask_ref = args[idx]; idx += 1
    w_ref = args[idx]; idx += 1
    mid_halo_ref = args[idx]; idx += 1
    if has_jumps:
      x_hbm_ref = args[idx]; idx += 1
    if l2_norm:
      q_out_ref = args[idx]; idx += 1
      k_out_ref = args[idx]; idx += 1
    else:
      y_out_ref = args[idx]; idx += 1
    halo_ref = args[idx]; idx += 1
    if has_jumps:
      acc_vmem_ref = args[idx]; idx += 1
      jump_slab_ref = args[idx]; idx += 1
      sem_jump = args[idx]; idx += 1

    b = pl.program_id(0)
    core = pl.program_id(1)
    t = pl.program_id(2)
    g_t = core * n_half + t

    @pl.when(t == 0)
    def _init_halo():
      @pl.when(core == 0)
      def _c0():
        halo_ref[...] = jnp.zeros((_SUBLANE, dim), dtype=jnp.float32)

      @pl.when(core == 1)
      def _c1():
        halo_ref[...] = mid_halo_ref[0].astype(jnp.float32)

    x_cur = x_tile_ref[0].astype(jnp.float32)  # (block_t, dim)
    cat = jnp.concatenate([halo_ref[...], x_cur], axis=0)  # (block_t + 8, dim)
    halo_ref[...] = x_cur[block_t - _SUBLANE :, :]

    x_lag1 = pltpu.roll(cat, 1, axis=0)[_SUBLANE:, :]
    x_lag2 = pltpu.roll(cat, 2, axis=0)[_SUBLANE:, :]
    x_lag3 = pltpu.roll(cat, 3, axis=0)[_SUBLANE:, :]

    m0, m1, m2 = _unpack_mask_tile(mask_ref[0], g_t, block_t=block_t, dim=dim)
    iota8 = lax.broadcasted_iota(jnp.int32, (_SUBLANE, dim), 0)
    w_all = w_ref[...]
    w0 = jnp.sum(jnp.where(iota8 == jnp.int32(0), w_all, jnp.float32(0.0)), axis=0, keepdims=True)
    w1 = jnp.sum(jnp.where(iota8 == jnp.int32(1), w_all, jnp.float32(0.0)), axis=0, keepdims=True)
    w2 = jnp.sum(jnp.where(iota8 == jnp.int32(2), w_all, jnp.float32(0.0)), axis=0, keepdims=True)
    w3 = jnp.sum(jnp.where(iota8 == jnp.int32(3), w_all, jnp.float32(0.0)), axis=0, keepdims=True)

    acc = x_cur * w3 + (m2 * x_lag1) * w2 + (m1 * x_lag2) * w1 + (m0 * x_lag3) * w0

    if has_jumps:
      j_count = block_count_ref[b, g_t]
      acc_vmem_ref[...] = acc

      @pl.when(j_count > 0)
      def _apply_jumps():
        j_start = block_start_ref[b, g_t]
        tile_start = g_t * jnp.int32(block_t)

        def _j_body(k, _):
          j = j_start + k
          dst_j = dst_s_ref[b, j]
          src_j = src_s_ref[b, j]
          tap_j = tap_s_ref[b, j]
          s_base = pl.multiple_of(lax.div(src_j, jnp.int32(_SUBLANE)) * jnp.int32(_SUBLANE), _SUBLANE)
          s_off = lax.rem(src_j, jnp.int32(_SUBLANE))
          pltpu.make_async_copy(x_hbm_ref.at[b, pl.ds(s_base, _SUBLANE), :], jump_slab_ref, sem_jump).start()
          pltpu.make_async_copy(x_hbm_ref.at[b, pl.ds(s_base, _SUBLANE), :], jump_slab_ref, sem_jump).wait()
          x_row = jnp.sum(
              jnp.where(iota8 == s_off, jump_slab_ref[...].astype(jnp.float32), jnp.float32(0.0)),
              axis=0,
              keepdims=True,
          )
          w_row = jnp.sum(jnp.where(iota8 == tap_j, w_all, jnp.float32(0.0)), axis=0, keepdims=True)
          patch = jnp.broadcast_to(x_row * w_row, (_SUBLANE, dim))
          d_rel = dst_j - tile_start
          d_base = pl.multiple_of(lax.div(d_rel, jnp.int32(_SUBLANE)) * jnp.int32(_SUBLANE), _SUBLANE)
          d_off = lax.rem(d_rel, jnp.int32(_SUBLANE))
          acc_vmem_ref[pl.ds(d_base, _SUBLANE), :] = acc_vmem_ref[pl.ds(d_base, _SUBLANE), :] + jnp.where(
              iota8 == d_off, patch, jnp.float32(0.0)
          )
          return None

        lax.fori_loop(0, j_count, _j_body, None)

      acc = acc_vmem_ref[...]

    y = acc * jax.nn.sigmoid(acc)
    if l2_norm:
      half_c = dim // 2
      q_out_ref[0] = _l2_norm_half_fwd(y[:, :half_c], head_dim=head_dim, scale=q_scale, eps=eps).astype(output_dtype)
      k_out_ref[0] = _l2_norm_half_fwd(y[:, half_c:], head_dim=head_dim, scale=1.0, eps=eps).astype(output_dtype)
    else:
      y_out_ref[0] = y.astype(output_dtype)

  in_specs = [
      pl.BlockSpec((1, block_t, dim), lambda b, c, t, *_: (b, c * n_half + t, 0)),
      pl.BlockSpec((1, mask_blk_rows, _LANE), lambda b, c, t, *_: (b, lax.div(c * n_half + t, tiles_per_mblk), 0)),
      pl.BlockSpec((_SUBLANE, dim), lambda *_: (0, 0)),
      pl.BlockSpec((1, _SUBLANE, dim), lambda b, *_: (b, 0, 0)),
  ]
  scratch_shapes = [pltpu.VMEM((_SUBLANE, dim), jnp.float32)]
  call_args = [x, mask_3d, w_8c, mid_halo]
  num_scalar_prefetch = 0

  if has_jumps:
    num_scalar_prefetch = 5
    in_specs.append(pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM))
    scratch_shapes += [
        pltpu.VMEM((block_t, dim), jnp.float32),
        pltpu.VMEM((_SUBLANE, dim), x.dtype),
        pltpu.SemaphoreType.DMA,
    ]
    call_args = [
        jump_plan.dst_s,
        jump_plan.src_s,
        jump_plan.tap_s,
        jump_plan.block_start,
        jump_plan.block_count,
        x,
        mask_3d,
        w_8c,
        mid_halo,
        x,
    ]

  return pl.pallas_call(
      _kernel,
      out_shape=out_shape,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=num_scalar_prefetch,
          grid=(bsz, 2, n_half),
          in_specs=in_specs,
          out_specs=out_specs,
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
      interpret=interpret,
  )(*call_args)


def _bwd_patch_dx_pallas_impl(
    dx: jax.Array,
    d_jump_val: jax.Array,
    jump_plan: ConvJumpPlan,
    *,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
  """2-core in-place (`input_output_aliases`) sorted-`src` `f32`-accumulated jump gradient patcher."""
  bsz, seq_len, dim = dx.shape
  x_dtype = dx.dtype

  def _kernel(
      src_by_src_ref,
      dval_slot_ref,
      src_ranges_ref,
      dx_in_hbm,
      dval_hbm,
      dx_out_hbm,
      dx_slab_f32,
      dx_slab_io,
      v_slab_f32,
      cur_slab_ref,
      last_v_slab_ref,
      sem_dx,
      sem_v,
  ):
    b = pl.program_id(0)
    core = pl.program_id(1)
    k_start = src_ranges_ref[b, core]
    k_end = src_ranges_ref[b, core + 1]

    @pl.when(k_start < k_end)
    def _run():
      cur_slab_ref[0] = jnp.int32(-1)
      last_v_slab_ref[0] = jnp.int32(-1)
      iota8 = lax.broadcasted_iota(jnp.int32, (_SUBLANE, dim), 0)

      def _body(k, _):
        s = src_by_src_ref[b, k]
        slot = dval_slot_ref[b, k]
        s_slab = lax.div(s, jnp.int32(_SUBLANE))
        s_off = lax.rem(s, jnp.int32(_SUBLANE))
        cur_s = cur_slab_ref[0]

        @pl.when(s_slab != cur_s)
        def _switch_dx_slab():
          @pl.when(cur_s >= 0)
          def _store_prev():
            dx_slab_io[...] = dx_slab_f32[...].astype(x_dtype)
            cur_s_off = pl.multiple_of(cur_s * jnp.int32(_SUBLANE), _SUBLANE)
            pltpu.make_async_copy(
                dx_slab_io,
                dx_out_hbm.at[b, pl.ds(cur_s_off, _SUBLANE), :],
                sem_dx,
            ).start()
            pltpu.make_async_copy(
                dx_slab_io,
                dx_out_hbm.at[b, pl.ds(cur_s_off, _SUBLANE), :],
                sem_dx,
            ).wait()

          s_slab_off = pl.multiple_of(s_slab * jnp.int32(_SUBLANE), _SUBLANE)
          pltpu.make_async_copy(
              dx_in_hbm.at[b, pl.ds(s_slab_off, _SUBLANE), :],
              dx_slab_io,
              sem_dx,
          ).start()
          pltpu.make_async_copy(
              dx_in_hbm.at[b, pl.ds(s_slab_off, _SUBLANE), :],
              dx_slab_io,
              sem_dx,
          ).wait()
          dx_slab_f32[...] = dx_slab_io[...].astype(jnp.float32)
          cur_slab_ref[0] = s_slab

        v_slab = lax.div(slot, jnp.int32(_SUBLANE))
        v_off = lax.rem(slot, jnp.int32(_SUBLANE))

        @pl.when(v_slab != last_v_slab_ref[0])
        def _load_v_slab():
          v_slab_off = pl.multiple_of(v_slab * jnp.int32(_SUBLANE), _SUBLANE)
          pltpu.make_async_copy(
              dval_hbm.at[b, pl.ds(v_slab_off, _SUBLANE), :],
              v_slab_f32,
              sem_v,
          ).start()
          pltpu.make_async_copy(
              dval_hbm.at[b, pl.ds(v_slab_off, _SUBLANE), :],
              v_slab_f32,
              sem_v,
          ).wait()
          last_v_slab_ref[0] = v_slab

        g_row = jnp.sum(jnp.where(iota8 == v_off, v_slab_f32[...], jnp.float32(0.0)), axis=0, keepdims=True)
        dx_slab_f32[...] = dx_slab_f32[...] + jnp.where(
            iota8 == s_off, jnp.broadcast_to(g_row, (_SUBLANE, dim)), jnp.float32(0.0)
        )
        return None

      lax.fori_loop(k_start, k_end, _body, None)

      final_s = cur_slab_ref[0]

      @pl.when(final_s >= 0)
      def _flush_last():
        dx_slab_io[...] = dx_slab_f32[...].astype(x_dtype)
        final_s_off = pl.multiple_of(final_s * jnp.int32(_SUBLANE), _SUBLANE)
        pltpu.make_async_copy(
            dx_slab_io,
            dx_out_hbm.at[b, pl.ds(final_s_off, _SUBLANE), :],
            sem_dx,
        ).start()
        pltpu.make_async_copy(
            dx_slab_io,
            dx_out_hbm.at[b, pl.ds(final_s_off, _SUBLANE), :],
            sem_dx,
        ).wait()

  # Scalar prefetches occupy args 0, 1, 2 -> dx_in_hbm is arg 3 -> alias input 3 to output 0.
  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct((bsz, seq_len, dim), x_dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=3,
          grid=(bsz, 2),
          in_specs=[
              pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
              pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
          ],
          out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
          scratch_shapes=[
              pltpu.VMEM((_SUBLANE, dim), jnp.float32),
              pltpu.VMEM((_SUBLANE, dim), x_dtype),
              pltpu.VMEM((_SUBLANE, dim), jnp.float32),
              pltpu.SMEM((1,), jnp.int32),
              pltpu.SMEM((1,), jnp.int32),
              pltpu.SemaphoreType.DMA,
              pltpu.SemaphoreType.DMA,
          ],
      ),
      input_output_aliases={3: 0},
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
      interpret=interpret,
  )(jump_plan.src_by_src, jump_plan.dval_slot_by_src, jump_plan.src_ranges, dx, d_jump_val)


def _bwd_pallas_impl(
    x: jax.Array,
    conv_w: jax.Array,
    conv_linear_mask: jax.Array,
    jump_plan: ConvJumpPlan | None,
    dy: jax.Array | tuple[jax.Array, jax.Array],
    *,
    l2_norm: bool,
    head_dim: int,
    q_scale: float,
    eps: float,
    block_t: int,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, jax.Array]:
  """Single-pass 2-core reverse-sweep Pallas backward + optional 2-core in-place jump patch."""
  bsz, seq_len, dim = x.shape
  half_t = seq_len // 2
  n_half = half_t // block_t
  n_mrows_total = seq_len // _LANE
  n_mrows_pad = ((n_mrows_total + _SUBLANE - 1) // _SUBLANE) * _SUBLANE
  mask_blk_rows = _SUBLANE
  tiles_per_mblk = mask_blk_rows // (block_t // _LANE)
  has_jumps = jump_plan is not None and jump_plan.dst_s.shape[1] > 0
  num_jumps = jump_plan.dst_s.shape[1] if has_jumps else 0
  m_pad = _dval_padded_rows(num_jumps) if has_jumps else 0
  x_dtype = x.dtype

  w_8c = jnp.pad(jnp.transpose(conv_w.astype(jnp.float32)), ((0, _SUBLANE - _KERNEL_SIZE), (0, 0)))
  mask_3d = conv_linear_mask.astype(jnp.int32).reshape(bsz, n_mrows_total, _LANE)
  if n_mrows_pad > n_mrows_total:
    mask_3d = jnp.pad(mask_3d, ((0, 0), (0, n_mrows_pad - n_mrows_total), (0, 0)))
  # Broadcast the 8 boundary mask entries [T/2, T/2 + 8) across 128 lanes -> native T(8, 128) tile (4 KB).
  mid_mask_8_128 = jnp.broadcast_to(
      conv_linear_mask[:, half_t : half_t + _SUBLANE, None].astype(jnp.int32),
      (bsz, _SUBLANE, _LANE),
  )

  if l2_norm:
    dq, dk = dy
    half_c = dim // 2
    mid_dq = dq[:, half_t : half_t + _SUBLANE, :]
    mid_dk = dk[:, half_t : half_t + _SUBLANE, :]
  else:
    mid_dy = dy[:, half_t : half_t + _SUBLANE, :]

  def _rev_tile_map(b, c, t_rev, *_):
    return (b, c * n_half + (n_half - 1 - t_rev), 0)

  def _rev_mask_map(b, c, t_rev, *_):
    return (b, lax.div(c * n_half + (n_half - 1 - t_rev), tiles_per_mblk), 0)

  def _kernel(*args):
    idx = 0
    if has_jumps:
      dst_s_ref = args[idx]; idx += 1
      src_s_ref = args[idx]; idx += 1
      tap_s_ref = args[idx]; idx += 1
      block_start_ref = args[idx]; idx += 1
      block_count_ref = args[idx]; idx += 1
    x_tile_ref = args[idx]; idx += 1
    if l2_norm:
      dq_tile_ref = args[idx]; idx += 1
      dk_tile_ref = args[idx]; idx += 1
      mid_dq_ref = args[idx]; idx += 1
      mid_dk_ref = args[idx]; idx += 1
    else:
      dy_tile_ref = args[idx]; idx += 1
      mid_dy_ref = args[idx]; idx += 1
    mask_ref = args[idx]; idx += 1
    mid_mask_ref = args[idx]; idx += 1
    w_ref = args[idx]; idx += 1
    x_hbm_ref = args[idx]; idx += 1

    dx_out_ref = args[idx]; idx += 1
    dw_hbm_ref = args[idx]; idx += 1
    if has_jumps:
      dval_hbm_ref = args[idx]; idx += 1

    next_md0_ref = args[idx]; idx += 1
    next_md1_ref = args[idx]; idx += 1
    next_md2_ref = args[idx]; idx += 1
    dw_vmem_ref = args[idx]; idx += 1
    x_halo_io_ref = args[idx]; idx += 1
    sem_halo = args[idx]; idx += 1
    sem_dw = args[idx]; idx += 1
    if has_jumps:
      buf_vmem_ref = args[idx]; idx += 1
      jump_slab_ref = args[idx]; idx += 1
      jbuf_vmem_ref = args[idx]; idx += 1
      jbuf_slab_ref = args[idx]; idx += 1
      sem_jump = args[idx]; idx += 1
      sem_jout = args[idx]; idx += 1

    b = pl.program_id(0)
    core = pl.program_id(1)
    t_rev = pl.program_id(2)
    t_blk = (n_half - 1) - t_rev
    g_t = core * n_half + t_blk
    tile_start = g_t * jnp.int32(block_t)

    iota8 = lax.broadcasted_iota(jnp.int32, (_SUBLANE, dim), 0)
    w_all = w_ref[...]
    w0 = jnp.sum(jnp.where(iota8 == jnp.int32(0), w_all, jnp.float32(0.0)), axis=0, keepdims=True)
    w1 = jnp.sum(jnp.where(iota8 == jnp.int32(1), w_all, jnp.float32(0.0)), axis=0, keepdims=True)
    w2 = jnp.sum(jnp.where(iota8 == jnp.int32(2), w_all, jnp.float32(0.0)), axis=0, keepdims=True)
    w3 = jnp.sum(jnp.where(iota8 == jnp.int32(3), w_all, jnp.float32(0.0)), axis=0, keepdims=True)
    x_cur = x_tile_ref[0].astype(jnp.float32)  # (block_t, dim)

    @pl.when(t_rev == 0)
    def _init_bwd():
      dw_vmem_ref[...] = jnp.zeros((_SUBLANE, dim), dtype=jnp.float32)
      if has_jumps:
        jbuf_slab_ref[0] = jnp.int32(-1)

      @pl.when(core == 1)
      def _init_c1():
        z8 = jnp.zeros((_SUBLANE, dim), dtype=jnp.float32)
        next_md0_ref[...] = z8
        next_md1_ref[...] = z8
        next_md2_ref[...] = z8

      @pl.when(core == 0)
      def _init_c0_boundary():
        # Exact 8-row epilogue for rows [T/2, T/2 + 8) so core 0's boundary at T/2 - 3..T/2 - 1 is exact.
        pltpu.make_async_copy(
            x_hbm_ref.at[b, pl.ds(jnp.int32(half_t), _SUBLANE), :],
            x_halo_io_ref,
            sem_halo,
        ).start()
        m0_8, m1_8, m2_8 = _unpack_mid_mask_8(mid_mask_ref[0], dim=dim)
        pltpu.make_async_copy(
            x_hbm_ref.at[b, pl.ds(jnp.int32(half_t), _SUBLANE), :],
            x_halo_io_ref,
            sem_halo,
        ).wait()
        x_prev8 = x_cur[block_t - _SUBLANE :, :]
        x_next8 = x_halo_io_ref[...].astype(jnp.float32)
        cat_mid = jnp.concatenate([x_prev8, x_next8], axis=0)  # (16, dim)
        lag1_mid = pltpu.roll(cat_mid, 1, axis=0)[_SUBLANE:, :]
        lag2_mid = pltpu.roll(cat_mid, 2, axis=0)[_SUBLANE:, :]
        lag3_mid = pltpu.roll(cat_mid, 3, axis=0)[_SUBLANE:, :]
        acc_mid8 = x_next8 * w3 + (m2_8 * lag1_mid) * w2 + (m1_8 * lag2_mid) * w1 + (m0_8 * lag3_mid) * w0

        if has_jumps:
          c1_j0 = block_start_ref[b, n_half]
          c1_end = c1_j0 + block_count_ref[b, n_half]
          # Reuse jbuf_vmem_ref as temporary 8-row accumulator (jbuf_slab_ref == -1, not active yet).
          jbuf_vmem_ref[...] = acc_mid8

          def _mid_cond(j):
            in_range = j < c1_end
            safe_j = jnp.minimum(j, jnp.int32(num_jumps - 1))
            return in_range & (dst_s_ref[b, safe_j] < jnp.int32(half_t + _SUBLANE))

          def _mid_body(j):
            d_off = dst_s_ref[b, j] - jnp.int32(half_t)
            src_j = src_s_ref[b, j]
            tap_j = tap_s_ref[b, j]
            s_base = pl.multiple_of(lax.div(src_j, jnp.int32(_SUBLANE)) * jnp.int32(_SUBLANE), _SUBLANE)
            s_off = lax.rem(src_j, jnp.int32(_SUBLANE))
            pltpu.make_async_copy(x_hbm_ref.at[b, pl.ds(s_base, _SUBLANE), :], jump_slab_ref, sem_jump).start()
            pltpu.make_async_copy(x_hbm_ref.at[b, pl.ds(s_base, _SUBLANE), :], jump_slab_ref, sem_jump).wait()
            x_row = jnp.sum(
                jnp.where(iota8 == s_off, jump_slab_ref[...].astype(jnp.float32), jnp.float32(0.0)),
                axis=0,
                keepdims=True,
            )
            w_row = jnp.sum(jnp.where(iota8 == tap_j, w_all, jnp.float32(0.0)), axis=0, keepdims=True)
            patch = jnp.broadcast_to(x_row * w_row, (_SUBLANE, dim))
            jbuf_vmem_ref[...] = jbuf_vmem_ref[...] + jnp.where(iota8 == d_off, patch, jnp.float32(0.0))
            return j + jnp.int32(1)

          lax.while_loop(_mid_cond, _mid_body, c1_j0)
          acc_mid8 = jbuf_vmem_ref[...]

        if l2_norm:
          d_acc_mid8 = _silu_l2norm_bwd_tile(
              acc_mid8,
              mid_dq_ref[0].astype(jnp.float32),
              mid_dk_ref[0].astype(jnp.float32),
              l2_norm=True,
              head_dim=head_dim,
              q_scale=q_scale,
              eps=eps,
          )
        else:
          d_acc_mid8 = _silu_l2norm_bwd_tile(
              acc_mid8,
              mid_dy_ref[0].astype(jnp.float32),
              None,
              l2_norm=False,
              head_dim=head_dim,
              q_scale=q_scale,
              eps=eps,
          )
        next_md0_ref[...] = m0_8 * d_acc_mid8
        next_md1_ref[...] = m1_8 * d_acc_mid8
        next_md2_ref[...] = m2_8 * d_acc_mid8

    # Load 8-row causal halo [tile_start - 8, tile_start), overlapped with mask unpacking.
    halo_start = pl.multiple_of(tile_start - jnp.int32(_SUBLANE), _SUBLANE)

    @pl.when(tile_start > 0)
    def _start_halo():
      pltpu.make_async_copy(
          x_hbm_ref.at[b, pl.ds(halo_start, _SUBLANE), :],
          x_halo_io_ref,
          sem_halo,
      ).start()

    m0, m1, m2 = _unpack_mask_tile(mask_ref[0], g_t, block_t=block_t, dim=dim)

    @pl.when(tile_start > 0)
    def _wait_halo():
      pltpu.make_async_copy(
          x_hbm_ref.at[b, pl.ds(halo_start, _SUBLANE), :],
          x_halo_io_ref,
          sem_halo,
      ).wait()

    @pl.when(tile_start == 0)
    def _zero_halo():
      x_halo_io_ref[...] = jnp.zeros((_SUBLANE, dim), dtype=x_dtype)

    cat = jnp.concatenate([x_halo_io_ref[...].astype(jnp.float32), x_cur], axis=0)
    x_lag1_eff = m2 * pltpu.roll(cat, 1, axis=0)[_SUBLANE:, :]
    x_lag2_eff = m1 * pltpu.roll(cat, 2, axis=0)[_SUBLANE:, :]
    x_lag3_eff = m0 * pltpu.roll(cat, 3, axis=0)[_SUBLANE:, :]
    acc = x_cur * w3 + x_lag1_eff * w2 + x_lag2_eff * w1 + x_lag3_eff * w0

    if has_jumps:
      j_count = block_count_ref[b, g_t]
      buf_vmem_ref[...] = acc

      @pl.when(j_count > 0)
      def _apply_fwd_jumps():
        j_start = block_start_ref[b, g_t]

        def _j_fwd_body(k, _):
          j = j_start + k
          dst_j = dst_s_ref[b, j]
          src_j = src_s_ref[b, j]
          tap_j = tap_s_ref[b, j]
          s_base = pl.multiple_of(lax.div(src_j, jnp.int32(_SUBLANE)) * jnp.int32(_SUBLANE), _SUBLANE)
          s_off = lax.rem(src_j, jnp.int32(_SUBLANE))
          pltpu.make_async_copy(x_hbm_ref.at[b, pl.ds(s_base, _SUBLANE), :], jump_slab_ref, sem_jump).start()
          pltpu.make_async_copy(x_hbm_ref.at[b, pl.ds(s_base, _SUBLANE), :], jump_slab_ref, sem_jump).wait()
          x_row = jnp.sum(
              jnp.where(iota8 == s_off, jump_slab_ref[...].astype(jnp.float32), jnp.float32(0.0)),
              axis=0,
              keepdims=True,
          )
          w_row = jnp.sum(jnp.where(iota8 == tap_j, w_all, jnp.float32(0.0)), axis=0, keepdims=True)
          patch = jnp.broadcast_to(x_row * w_row, (_SUBLANE, dim))
          d_rel = dst_j - tile_start
          d_base = pl.multiple_of(lax.div(d_rel, jnp.int32(_SUBLANE)) * jnp.int32(_SUBLANE), _SUBLANE)
          d_off = lax.rem(d_rel, jnp.int32(_SUBLANE))
          buf_vmem_ref[pl.ds(d_base, _SUBLANE), :] = buf_vmem_ref[pl.ds(d_base, _SUBLANE), :] + jnp.where(
              iota8 == d_off, patch, jnp.float32(0.0)
          )
          return None

        lax.fori_loop(0, j_count, _j_fwd_body, None)

      acc = buf_vmem_ref[...]

    if l2_norm:
      d_acc = _silu_l2norm_bwd_tile(
          acc,
          dq_tile_ref[0].astype(jnp.float32),
          dk_tile_ref[0].astype(jnp.float32),
          l2_norm=True,
          head_dim=head_dim,
          q_scale=q_scale,
          eps=eps,
      )
    else:
      d_acc = _silu_l2norm_bwd_tile(
          acc,
          dy_tile_ref[0].astype(jnp.float32),
          None,
          l2_norm=False,
          head_dim=head_dim,
          q_scale=q_scale,
          eps=eps,
      )

    # Accumulate linear dw in exact f32 via 4 sublane selects (zero non-8-aligned axis-0 concat).
    dw0 = jnp.sum(d_acc * x_lag3_eff, axis=0, keepdims=True)
    dw1 = jnp.sum(d_acc * x_lag2_eff, axis=0, keepdims=True)
    dw2 = jnp.sum(d_acc * x_lag1_eff, axis=0, keepdims=True)
    dw3 = jnp.sum(d_acc * x_cur, axis=0, keepdims=True)
    dw_lin = jnp.where(iota8 == jnp.int32(0), jnp.broadcast_to(dw0, (_SUBLANE, dim)), jnp.float32(0.0))
    dw_lin = jnp.where(iota8 == jnp.int32(1), jnp.broadcast_to(dw1, (_SUBLANE, dim)), dw_lin)
    dw_lin = jnp.where(iota8 == jnp.int32(2), jnp.broadcast_to(dw2, (_SUBLANE, dim)), dw_lin)
    dw_lin = jnp.where(iota8 == jnp.int32(3), jnp.broadcast_to(dw3, (_SUBLANE, dim)), dw_lin)
    dw_vmem_ref[...] = dw_vmem_ref[...] + dw_lin

    # Emit jump dw and staged 8-row d_jump_val slabs in strictly descending j order per core.
    if has_jumps:
      @pl.when(j_count > 0)
      def _apply_bwd_jumps():
        buf_vmem_ref[...] = d_acc
        j_start = block_start_ref[b, g_t]
        j_last = j_start + j_count - jnp.int32(1)
        c0_cnt = block_start_ref[b, n_half]
        pad_shift = lax.rem(jnp.int32(_SUBLANE) - lax.rem(c0_cnt, jnp.int32(_SUBLANE)), jnp.int32(_SUBLANE))
        slot_offset = jnp.where(core == 0, jnp.int32(0), pad_shift)

        def _j_bwd_body(k, _):
          j = j_last - k
          dst_j = dst_s_ref[b, j]
          src_j = src_s_ref[b, j]
          tap_j = tap_s_ref[b, j]
          s_base = pl.multiple_of(lax.div(src_j, jnp.int32(_SUBLANE)) * jnp.int32(_SUBLANE), _SUBLANE)
          s_off = lax.rem(src_j, jnp.int32(_SUBLANE))
          pltpu.make_async_copy(x_hbm_ref.at[b, pl.ds(s_base, _SUBLANE), :], jump_slab_ref, sem_jump).start()

          d_rel = dst_j - tile_start
          d_base = pl.multiple_of(lax.div(d_rel, jnp.int32(_SUBLANE)) * jnp.int32(_SUBLANE), _SUBLANE)
          d_off = lax.rem(d_rel, jnp.int32(_SUBLANE))
          d_acc_row = jnp.sum(
              jnp.where(iota8 == d_off, buf_vmem_ref[pl.ds(d_base, _SUBLANE), :], jnp.float32(0.0)),
              axis=0,
              keepdims=True,
          )
          w_row = jnp.sum(jnp.where(iota8 == tap_j, w_all, jnp.float32(0.0)), axis=0, keepdims=True)
          d_jump_row = d_acc_row * w_row

          pltpu.make_async_copy(x_hbm_ref.at[b, pl.ds(s_base, _SUBLANE), :], jump_slab_ref, sem_jump).wait()
          x_row = jnp.sum(
              jnp.where(iota8 == s_off, jump_slab_ref[...].astype(jnp.float32), jnp.float32(0.0)),
              axis=0,
              keepdims=True,
          )
          dw_vmem_ref[...] = dw_vmem_ref[...] + jnp.where(
              iota8 == tap_j, jnp.broadcast_to(d_acc_row * x_row, (_SUBLANE, dim)), jnp.float32(0.0)
          )

          slot = j + slot_offset
          slab = lax.div(slot, jnp.int32(_SUBLANE))
          off = lax.rem(slot, jnp.int32(_SUBLANE))
          cur_slab = jbuf_slab_ref[0]

          @pl.when(slab != cur_slab)
          def _switch_jbuf():
            @pl.when(cur_slab >= 0)
            def _flush_jbuf():
              cur_off = pl.multiple_of(cur_slab * jnp.int32(_SUBLANE), _SUBLANE)
              pltpu.make_async_copy(
                  jbuf_vmem_ref,
                  dval_hbm_ref.at[b, pl.ds(cur_off, _SUBLANE), :],
                  sem_jout,
              ).start()
              pltpu.make_async_copy(
                  jbuf_vmem_ref,
                  dval_hbm_ref.at[b, pl.ds(cur_off, _SUBLANE), :],
                  sem_jout,
              ).wait()

            jbuf_vmem_ref[...] = jnp.zeros((_SUBLANE, dim), dtype=jnp.float32)
            jbuf_slab_ref[0] = slab

          jbuf_vmem_ref[...] = jnp.where(
              iota8 == off, jnp.broadcast_to(d_jump_row, (_SUBLANE, dim)), jbuf_vmem_ref[...]
          )
          return None

        lax.fori_loop(0, j_count, _j_bwd_body, None)

    # Reverse-shifted linear dx using only 3 x 8-row carries (48 KB).
    md0 = m0 * d_acc
    md1 = m1 * d_acc
    md2 = m2 * d_acc
    ext_len = block_t + _SUBLANE
    dx_cur = (
        d_acc * w3
        + pltpu.roll(jnp.concatenate([md2, next_md2_ref[...]], axis=0), ext_len - 1, axis=0)[:block_t, :] * w2
        + pltpu.roll(jnp.concatenate([md1, next_md1_ref[...]], axis=0), ext_len - 2, axis=0)[:block_t, :] * w1
        + pltpu.roll(jnp.concatenate([md0, next_md0_ref[...]], axis=0), ext_len - 3, axis=0)[:block_t, :] * w0
    )
    next_md0_ref[...] = md0[:_SUBLANE, :]
    next_md1_ref[...] = md1[:_SUBLANE, :]
    next_md2_ref[...] = md2[:_SUBLANE, :]
    dx_out_ref[0] = dx_cur.astype(x_dtype)

    @pl.when(t_rev == n_half - 1)
    def _finalize_core():
      pltpu.make_async_copy(dw_vmem_ref, dw_hbm_ref.at[b, core, :, :], sem_dw).start()
      pltpu.make_async_copy(dw_vmem_ref, dw_hbm_ref.at[b, core, :, :], sem_dw).wait()
      if has_jumps:
        last_slab = jbuf_slab_ref[0]

        @pl.when(last_slab >= 0)
        def _flush_final_jbuf():
          last_off = pl.multiple_of(last_slab * jnp.int32(_SUBLANE), _SUBLANE)
          pltpu.make_async_copy(
              jbuf_vmem_ref,
              dval_hbm_ref.at[b, pl.ds(last_off, _SUBLANE), :],
              sem_jout,
          ).start()
          pltpu.make_async_copy(
              jbuf_vmem_ref,
              dval_hbm_ref.at[b, pl.ds(last_off, _SUBLANE), :],
              sem_jout,
          ).wait()

  in_specs = [pl.BlockSpec((1, block_t, dim), _rev_tile_map)]
  call_args = [x]
  if l2_norm:
    in_specs += [
        pl.BlockSpec((1, block_t, half_c), _rev_tile_map),
        pl.BlockSpec((1, block_t, half_c), _rev_tile_map),
        pl.BlockSpec((1, _SUBLANE, half_c), lambda b, *_: (b, 0, 0)),
        pl.BlockSpec((1, _SUBLANE, half_c), lambda b, *_: (b, 0, 0)),
    ]
    call_args += [dq, dk, mid_dq, mid_dk]
  else:
    in_specs += [
        pl.BlockSpec((1, block_t, dim), _rev_tile_map),
        pl.BlockSpec((1, _SUBLANE, dim), lambda b, *_: (b, 0, 0)),
    ]
    call_args += [dy, mid_dy]

  in_specs += [
      pl.BlockSpec((1, mask_blk_rows, _LANE), _rev_mask_map),
      pl.BlockSpec((1, _SUBLANE, _LANE), lambda b, *_: (b, 0, 0)),
      pl.BlockSpec((_SUBLANE, dim), lambda *_: (0, 0)),
      pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
  ]
  call_args += [mask_3d, mid_mask_8_128, w_8c, x]

  out_shape_list = [
      jax.ShapeDtypeStruct((bsz, seq_len, dim), x_dtype),
      jax.ShapeDtypeStruct((bsz, 2, _SUBLANE, dim), jnp.float32),
  ]
  out_specs_list = [
      pl.BlockSpec((1, block_t, dim), _rev_tile_map),
      pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
  ]
  scratch_shapes = [
      pltpu.VMEM((_SUBLANE, dim), jnp.float32),
      pltpu.VMEM((_SUBLANE, dim), jnp.float32),
      pltpu.VMEM((_SUBLANE, dim), jnp.float32),
      pltpu.VMEM((_SUBLANE, dim), jnp.float32),
      pltpu.VMEM((_SUBLANE, dim), x_dtype),
      pltpu.SemaphoreType.DMA,
      pltpu.SemaphoreType.DMA,
  ]
  num_scalar_prefetch = 0

  if has_jumps:
    num_scalar_prefetch = 5
    call_args = [
        jump_plan.dst_s,
        jump_plan.src_s,
        jump_plan.tap_s,
        jump_plan.block_start,
        jump_plan.block_count,
    ] + call_args
    out_shape_list.append(jax.ShapeDtypeStruct((bsz, m_pad, dim), jnp.float32))
    out_specs_list.append(pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM))
    scratch_shapes += [
        pltpu.VMEM((block_t, dim), jnp.float32),
        pltpu.VMEM((_SUBLANE, dim), x_dtype),
        pltpu.VMEM((_SUBLANE, dim), jnp.float32),
        pltpu.SMEM((1,), jnp.int32),
        pltpu.SemaphoreType.DMA,
        pltpu.SemaphoreType.DMA,
    ]

  outs = pl.pallas_call(
      _kernel,
      out_shape=tuple(out_shape_list),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=num_scalar_prefetch,
          grid=(bsz, 2, n_half),
          in_specs=in_specs,
          out_specs=tuple(out_specs_list),
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
      interpret=interpret,
  )(*call_args)

  if has_jumps:
    dx, dw_per_core, d_jump_val = outs
    dx = _bwd_patch_dx_pallas_impl(dx, d_jump_val, jump_plan, interpret=interpret)
  else:
    dx, dw_per_core = outs

  d_conv_w = jnp.transpose(jnp.sum(dw_per_core[:, :, :_KERNEL_SIZE, :], axis=(0, 1))).astype(conv_w.dtype)
  return dx, d_conv_w


def _reference_branched_conv_silu_l2norm(
    x: jax.Array,
    conv_w: jax.Array,
    conv_linear_mask: jax.Array,
    jump_dst: jax.Array | None,
    jump_src: jax.Array | None,
    jump_tap: jax.Array | None,
    jump_valid: jax.Array | None,
    *,
    l2_norm: bool,
    head_dim: int | None,
    q_scale: float | None,
    eps: float,
    output_dtype: jnp.dtype,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """Exact `f32` reference matching `olmoe3.sparse_branched_causal_depthwise_conv` + `_l2_normalize`."""
  seq_len = x.shape[1]
  kernel_size = conv_w.shape[-1]
  x_f = x.astype(jnp.float32)
  w_f = conv_w.astype(jnp.float32)
  acc = x_f * w_f[:, kernel_size - 1]
  if kernel_size > 1:
    for tap in range(kernel_size - 1):
      lag = kernel_size - 1 - tap
      shifted = jnp.pad(x_f, ((0, 0), (lag, 0), (0, 0)))[:, :seq_len, :]
      lin_ok = ((conv_linear_mask >> tap) & 1) != 0
      acc = acc + jnp.where(lin_ok[..., None], shifted, jnp.float32(0.0)) * w_f[:, tap]

    if jump_dst is not None and jump_dst.shape[1] > 0:
      dst = jump_dst.astype(jnp.int32)
      src = jump_src.astype(jnp.int32)
      tap_i = jump_tap.astype(jnp.int32)
      valid = (dst >= 0) & (dst < seq_len) & (src >= 0) & (src < seq_len) & (tap_i >= 0) & (tap_i < kernel_size)
      if jump_valid is not None:
        valid = valid & jump_valid.astype(jnp.bool_)
      dummy_idx = (jnp.arange(dst.shape[1], dtype=jnp.int32) % max(seq_len, 1))[None, :]
      safe_src = jnp.where(valid, src, dummy_idx)
      safe_dst = jnp.where(valid, dst, dummy_idx)
      safe_tap = jnp.where(valid, tap_i, jnp.int32(0))
      b_idx = jnp.arange(x.shape[0])[:, None]
      x_src = x_f[b_idx, safe_src]
      w_t = jnp.swapaxes(w_f, 0, 1)[safe_tap]
      patch = jnp.where(valid[..., None], x_src * w_t, jnp.float32(0.0))
      acc = acc.at[b_idx, safe_dst].add(patch)

  y = jax.nn.silu(acc)
  if not l2_norm:
    return y.astype(output_dtype)

  half_c = y.shape[-1] // 2
  hd = half_c if head_dim is None else int(head_dim)
  if y.shape[-1] % 2 != 0 or hd <= 0 or half_c % hd != 0:
    raise ValueError(f"l2_norm=True requires even C ({y.shape[-1]}) and positive head_dim ({hd}) dividing C//2 ({half_c}).")
  qs = float(hd) ** -0.5 if q_scale is None else float(q_scale)
  y_q = y[..., :half_c].reshape(*y.shape[:-1], half_c // hd, hd)
  y_k = y[..., half_c:].reshape(*y.shape[:-1], half_c // hd, hd)
  q_out = (y_q * lax.rsqrt(jnp.sum(y_q * y_q, axis=-1, keepdims=True) + jnp.float32(eps))) * jnp.float32(qs)
  k_out = y_k * lax.rsqrt(jnp.sum(y_k * y_k, axis=-1, keepdims=True) + jnp.float32(eps))
  return q_out.reshape(*y.shape[:-1], half_c).astype(output_dtype), k_out.reshape(*y.shape[:-1], half_c).astype(
      output_dtype
  )


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12, 13, 14))
def _kda_branched_conv_custom_vjp(
    x: jax.Array,
    conv_w: jax.Array,
    conv_linear_mask: jax.Array,
    jump_dst: jax.Array | None,
    jump_src: jax.Array | None,
    jump_tap: jax.Array | None,
    jump_valid: jax.Array | None,
    jump_plan: ConvJumpPlan | None,
    l2_norm: bool,
    head_dim: int | None,
    q_scale: float | None,
    eps: float,
    output_dtype: jnp.dtype,
    block_t: int | None,
    interpret: bool | pltpu.InterpretParams,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  num_jumps = jump_plan.dst_s.shape[1] if jump_plan is not None else (jump_dst.shape[1] if jump_dst is not None else 0)
  use_pallas, chosen_bt = _can_use_tpu_pallas(
      x,
      conv_w,
      conv_linear_mask,
      num_jumps=num_jumps,
      l2_norm=l2_norm,
      head_dim=head_dim,
      output_dtype=output_dtype,
      block_t=block_t,
      interpret=interpret,
  )
  if not use_pallas:
    if jump_plan is not None:
      eff_dst, eff_src, eff_tap, eff_valid = jump_plan.dst_s, jump_plan.src_s, jump_plan.tap_s, None
    else:
      eff_dst, eff_src, eff_tap, eff_valid = jump_dst, jump_src, jump_tap, jump_valid
    return _reference_branched_conv_silu_l2norm(
        x,
        conv_w,
        conv_linear_mask,
        eff_dst,
        eff_src,
        eff_tap,
        eff_valid,
        l2_norm=l2_norm,
        head_dim=head_dim,
        q_scale=q_scale,
        eps=eps,
        output_dtype=output_dtype,
    )
  plan = jump_plan
  if plan is not None:
    expected_blocks = x.shape[1] // chosen_bt
    if plan.block_start.shape != (x.shape[0], expected_blocks):
      raise ValueError(
          f"jump_plan.block_start has shape {plan.block_start.shape}, expected {(x.shape[0], expected_blocks)} "
          f"for seq_len={x.shape[1]}, block_t={chosen_bt}."
      )
  elif jump_dst is not None and jump_dst.shape[1] > 0:
    plan = prepare_conv_jump_plan(
        jump_dst, jump_src, jump_tap, jump_valid, seq_len=x.shape[1], block_t=chosen_bt
    )
  half_c = x.shape[-1] // 2
  hd = half_c if head_dim is None else int(head_dim)
  qs = float(hd) ** -0.5 if q_scale is None else float(q_scale)
  return _fwd_pallas_impl(
      x,
      conv_w,
      conv_linear_mask,
      plan,
      l2_norm=l2_norm,
      head_dim=hd,
      q_scale=qs,
      eps=eps,
      output_dtype=output_dtype,
      block_t=chosen_bt,
      interpret=interpret,
  )


def _kda_branched_conv_fwd(
    x,
    conv_w,
    conv_linear_mask,
    jump_dst,
    jump_src,
    jump_tap,
    jump_valid,
    jump_plan,
    l2_norm,
    head_dim,
    q_scale,
    eps,
    output_dtype,
    block_t,
    interpret,
):
  num_jumps = jump_plan.dst_s.shape[1] if jump_plan is not None else (jump_dst.shape[1] if jump_dst is not None else 0)
  use_pallas, chosen_bt = _can_use_tpu_pallas(
      x,
      conv_w,
      conv_linear_mask,
      num_jumps=num_jumps,
      l2_norm=l2_norm,
      head_dim=head_dim,
      output_dtype=output_dtype,
      block_t=block_t,
      interpret=interpret,
  )
  if not use_pallas:
    if jump_plan is not None:
      eff_dst, eff_src, eff_tap, eff_valid = jump_plan.dst_s, jump_plan.src_s, jump_plan.tap_s, None
    else:
      eff_dst, eff_src, eff_tap, eff_valid = jump_dst, jump_src, jump_tap, jump_valid

    def _ref_fn(x_, w_):
      return _reference_branched_conv_silu_l2norm(
          x_,
          w_,
          conv_linear_mask,
          eff_dst,
          eff_src,
          eff_tap,
          eff_valid,
          l2_norm=l2_norm,
          head_dim=head_dim,
          q_scale=q_scale,
          eps=eps,
          output_dtype=output_dtype,
      )
    out, ref_vjp = jax.vjp(_ref_fn, x, conv_w)
    return out, (False, ref_vjp)

  plan = jump_plan
  if plan is not None:
    expected_blocks = x.shape[1] // chosen_bt
    if plan.block_start.shape != (x.shape[0], expected_blocks):
      raise ValueError(
          f"jump_plan.block_start has shape {plan.block_start.shape}, expected {(x.shape[0], expected_blocks)} "
          f"for seq_len={x.shape[1]}, block_t={chosen_bt}."
      )
  elif jump_dst is not None and jump_dst.shape[1] > 0:
    plan = prepare_conv_jump_plan(
        jump_dst, jump_src, jump_tap, jump_valid, seq_len=x.shape[1], block_t=chosen_bt
    )
  half_c = x.shape[-1] // 2
  hd = half_c if head_dim is None else int(head_dim)
  qs = float(hd) ** -0.5 if q_scale is None else float(q_scale)
  out = _fwd_pallas_impl(
      x,
      conv_w,
      conv_linear_mask,
      plan,
      l2_norm=l2_norm,
      head_dim=hd,
      q_scale=qs,
      eps=eps,
      output_dtype=output_dtype,
      block_t=chosen_bt,
      interpret=interpret,
  )
  # Save ONLY primal inputs + tiny int32 jump plan (ZERO acc or silu(acc) saved!).
  return out, (True, chosen_bt, hd, qs, x, conv_w, conv_linear_mask, plan)


def _kda_branched_conv_bwd(
    l2_norm,
    head_dim,
    q_scale,
    eps,
    output_dtype,
    block_t,
    interpret,
    res,
    dy,
):
  del head_dim, q_scale, output_dtype, block_t
  if not res[0]:
    _, ref_vjp = res
    dx, d_conv_w = ref_vjp(dy)
    return (dx, d_conv_w, None, None, None, None, None, None)

  _, chosen_bt, hd, qs, x, conv_w, conv_linear_mask, plan = res
  dx, d_conv_w = _bwd_pallas_impl(
      x,
      conv_w,
      conv_linear_mask,
      plan,
      dy,
      l2_norm=l2_norm,
      head_dim=hd,
      q_scale=qs,
      eps=eps,
      block_t=chosen_bt,
      interpret=interpret,
  )
  return (dx, d_conv_w, None, None, None, None, None, None)


_kda_branched_conv_custom_vjp.defvjp(_kda_branched_conv_fwd, _kda_branched_conv_bwd)


def kda_branched_conv_silu_l2norm(
    x: jax.Array,
    conv_w: jax.Array,
    conv_linear_mask: jax.Array,
    jump_dst: jax.Array | None = None,
    jump_src: jax.Array | None = None,
    jump_tap: jax.Array | None = None,
    jump_valid: jax.Array | None = None,
    *,
    l2_norm: bool = False,
    head_dim: int | None = None,
    q_scale: float | None = None,
    eps: float = 1e-6,
    output_dtype: jnp.dtype = jnp.float32,
    block_t: int | None = None,
    jump_plan: ConvJumpPlan | None = None,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
  """2-Core TPU v4 Pallas fused branched causal depthwise conv + SiLU + optional L2-norm.

  Matches `olmoe3.sparse_branched_causal_depthwise_conv` + optional `_l2_normalize(..., eps=1e-6)`
  with exact `f32` accumulation, zero HBM materialization of `acc`/`silu(acc)`, and zero full-sequence
  XLA `scatter` ops.

  Args:
    x: Input tensor `[B, T, C]` (`bfloat16` or `float32`).
    conv_w: Depthwise convolution weights `[C, 4]` (`float32` or `bfloat16`). Tap `3` is lag `0`
      (unconditional), tap `2` is lag `1` (mask bit `2`), tap `1` is lag `2` (mask bit `1`), and
      tap `0` is lag `3` (mask bit `0`).
    conv_linear_mask: Packed `int32[B, T]` tap mask matching `olmoe3.py`.
    jump_dst: Optional `int32[B, M]` jump destination token indices (`>= T` or `< 0` marks invalid).
    jump_src: Optional `int32[B, M]` jump source token indices (required if `jump_dst` is provided).
    jump_tap: Optional `int32[B, M]` jump tap indices in `{0, 1, 2, 3}` (required if `jump_dst` is provided).
    jump_valid: Optional `bool[B, M]` explicit validity mask (combined with in-bounds checks).
    l2_norm: If `True`, splits `silu(acc)` into `(q, k)` along `C` (`[B, T, C//2]` each), applies
      per-head L2-normalization with `eps` in VMEM, scales `q` by `q_scale`, and returns `(q, k)`.
      If `False`, returns `silu(acc)` as `[B, T, C]`.
    head_dim: Per-head channel width when `l2_norm=True`. Defaults to `C // 2`.
    q_scale: Scalar multiplier applied to normalized `q` when `l2_norm=True`. Defaults to `head_dim ** -0.5`.
    eps: Epsilon added inside `rsqrt(sum(y^2) + eps)` when `l2_norm=True`. Defaults to `1e-6`.
    output_dtype: Output tensor dtype (`float32` default, or `bfloat16`).
    block_t: Optional time tile size (`128`, `256`, or `512`). Auto-selected when `None`.
    jump_plan: Optional precomputed `ConvJumpPlan` from `prepare_conv_jump_plan`.
    interpret: Pallas TPU interpret flag or `pltpu.InterpretParams` for host testing / race detection.

  Returns:
    `y` (`[B, T, C]`) when `l2_norm=False`, or `(q, k)` (each `[B, T, C // 2]`) when `l2_norm=True`.
  """
  if (jump_dst is None) != (jump_src is None) or (jump_dst is None) != (jump_tap is None):
    raise ValueError("jump_dst, jump_src, and jump_tap must either all be None or all be provided.")
  if jump_plan is not None and (
      jump_dst is not None or jump_src is not None or jump_tap is not None or jump_valid is not None
  ):
    raise ValueError(
        "Pass either (jump_dst, jump_src, jump_tap[, jump_valid]) or precomputed jump_plan, not both."
    )
  if l2_norm:
    if x.ndim == 3:
      dim = x.shape[-1]
      half_c = dim // 2
      hd = half_c if head_dim is None else int(head_dim)
      if dim % 2 != 0 or hd <= 0 or half_c % hd != 0:
        raise ValueError(
            f"l2_norm=True requires even C ({dim}) and positive head_dim ({hd}) dividing C//2 ({half_c})."
        )
  return _kda_branched_conv_custom_vjp(
      x,
      conv_w,
      conv_linear_mask,
      jump_dst,
      jump_src,
      jump_tap,
      jump_valid,
      jump_plan,
      bool(l2_norm),
      head_dim,
      q_scale,
      float(eps),
      jnp.dtype(output_dtype),
      block_t,
      interpret,
  )
