# Copyright 2023-2026 Google LLC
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

"""Fused Pallas TPU kernels for the sub-block KDA core: one kernel per direction for the whole chunk pipeline.

Per (batch x head, chunk) grid step the forward kernel forms, in VMEM,

    scores, kk         intra-chunk matrices (`intra.intra_fwd_rows`, sub-block pivots + exact diagonal)
    m = mask(kk) beta  and its inverse X = (I + m)^-1   (exact block doubling, f32 matmuls at `precision`)
    vb, kb, qg, kc     the WY operands from q, k, v, g, beta and the segment layout
    delta = X vb - (X kb) S,   out = qg S + scores delta,   S <- dl S + kc^T delta

and the backward kernel walks the chunks in reverse (the VJP's forward also saves X, kk and the scores, so the
bwd recomputes only the cheap elementwise operands) and returns the gradients of q, k, v, g and beta summed
over every use, so no per-chunk intermediate or partial gradient goes through HBM. The math is that of
`models/olmoe3._delta_rule_chunked_subblock`; the intermediate cotangents stay f32. The per-chunk decay `dl` is
an input (computed in XLA, which also differentiates it).

Residuals of the VJP (all per batch x head and chunk): the chunk states S (`[dk, dv]`, f32 with `state_f32`,
else bf16), delta (`[C, dv]` bf16), X and kk packed into one `[C, C]` f32 matrix (`_pack_x_kk`: kk is strictly
lower, X is unit lower, so kk + (X - I)^T keeps both exactly) and the scores (`[C, C]` bf16). With
`residual_name` they (and the output) are tagged with `jax.ad_checkpoint.checkpoint_name`, so a remat policy
that saves the name keeps them and the remat recompute skips this kernel entirely. `state_stride` controls the
state residual: 1 saves every chunk's state; 2 saves every other one (even chunks), and the bwd kernel rebuilds
an odd chunk's state from the saved even one and the previous chunk's k, decay and delta (one `[dk, C] x [C, dv]`
matmul); 0 saves none, and `_states_call`, a separate light forward pass, rebuilds them all from the deltas. All
three use the forward's own arithmetic for the recurrence, so they are bit-identical.
"""

# pylint: disable=missing-function-docstring,unnecessary-lambda-assignment,use-dict-literal,unbalanced-tuple-unpacking

import functools

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from maxtext.kernels.kda import intra as kda_intra

_SUB_BLOCK = 8
_BRANCH_LOAD_SAVED = 1
_BRANCH_SAVE_AFTER = 2
_BRANCH_SKIP_EMPTY = 4


def _branch_flag(branch_op, bit):
  return jax.lax.bitwise_and(branch_op, jnp.int32(bit)) != 0


@jax.tree_util.register_pytree_node_class
class _StaticShapes:
  """Zero-buffer pytree carrying caller shapes across `custom_vjp` without retaining HBM tensors."""

  def __init__(self, shapes):
    self.shapes = tuple(shapes)

  def tree_flatten(self):
    return (), self.shapes

  @classmethod
  def tree_unflatten(cls, aux_data, children):
    del children
    return cls(aux_data)


def _to_row_tile(x):
  """Normalize `[..., d, 1]` to lane-aligned `[..., 1, d]` (no-op if already `[..., 1, d]`)."""
  if x.shape[-1] == 1 and x.shape[-2] != 1:
    return x.reshape(*x.shape[:-2], 1, x.shape[-2])
  return x


def _row_to_col(x_row):
  """Convert `[1, D]` f32 row to `[D, 1]` f32 in VMEM via one unpadded `[M, D] -> [D, M]` transpose."""
  d = x_row.shape[1]
  m = min(d, 128)
  col = jax.lax.broadcasted_iota(jnp.int32, (1, m), 1)
  mat = jnp.transpose(jnp.broadcast_to(x_row, (m, d)))
  return jnp.sum(jnp.where(col == 0, mat, 0.0), axis=1, keepdims=True)


def _col_to_row(x_col):
  """Convert `[D, 1]` f32 column to `[1, D]` f32 in VMEM via one unpadded `[D, M] -> [M, D]` transpose."""
  d = x_col.shape[0]
  m = min(d, 128)
  return jnp.transpose(jnp.broadcast_to(x_col, (d, m)))[0:1, :]


def _scale_rows_by_row(x, row_vec):
  """Scale rows of `[D, K]` f32 `x` by `[1, D]` f32 `row_vec` (bit-exact `x * row_vec.T`)."""
  d, k = x.shape
  if k == min(d, 128):
    return x * jnp.transpose(jnp.broadcast_to(row_vec, (k, d)))
  return x * _row_to_col(row_vec)


def _seg_mats(segr_ref):
  """From `[1, C]` int32 `segr_ref`, return `(seg_rr, seg_cc)` f32 `[C, C]` (exact for segment ids <= 2^24)."""
  c = segr_ref.shape[1]
  seg_rr = jnp.broadcast_to(segr_ref[...], (c, c)).astype(jnp.float32)
  return seg_rr, jnp.transpose(seg_rr)


def _seg_col_from_cc(seg_cc):
  """Extract `[C, 1]` f32 column 0 from `[C, C]` f32 `seg_cc` where `seg_cc[i, j] == val[i]`."""
  c = seg_cc.shape[0]
  col = jax.lax.broadcasted_iota(jnp.int32, (1, c), 1)
  return jnp.sum(jnp.where(col == 0, seg_cc, 0.0), axis=1, keepdims=True)


def _view(ref):
  return ref.at[(0,) * (len(ref.shape) - 2)]


def _nt(a, b):
  return jax.lax.dot_general(a, b, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)


def _tn(a, b):
  return jax.lax.dot_general(a, b, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)


def _mm(a, b, precision, contract=((1,), (0,))):
  return jax.lax.dot_general(a, b, (contract, ((), ())), preferred_element_type=jnp.float32, precision=precision)


def _inverse(m, eye, precision):
  """(I + m)^-1 for strictly lower `[C, C]` m, by block doubling from 1 x 1 blocks.

  With X_s the block-diagonal inverse over s x s blocks, X_2s = X_s - X_s L_s X_s, where L_s keeps the entries
  of m in the lower-left s x s block of each 2s x 2s diagonal block. This is the exact block inverse at every
  step (the power-series product (I - m)(I + m^2)... is algebraically the same but loses ~3x accuracy in f32,
  because the powers of m grow large before they vanish). The first step needs no matmul: X_2 = I - L_1.
  """
  c = m.shape[0]
  row = jax.lax.broadcasted_iota(jnp.int32, (c, 1), 0)
  col = jax.lax.broadcasted_iota(jnp.int32, (1, c), 1)
  x = eye - jnp.where(((row // 2) == (col // 2)) & (row % 2 == 1) & (col % 2 == 0), m, 0.0)
  s = 2
  while s < c:
    lower_left = ((row // (2 * s)) == (col // (2 * s))) & (((row // s) % 2) == 1) & (((col // s) % 2) == 0)
    x = x - _mm(_mm(x, jnp.where(lower_left, m, 0.0), precision), x, precision)
    s *= 2
  return x


def _tril_ones(c):
  row = jax.lax.broadcasted_iota(jnp.int32, (c, 1), 0)
  col = jax.lax.broadcasted_iota(jnp.int32, (1, c), 1)
  return (row >= col).astype(jnp.float32)


def _tril_cumsum(x, reverse=False):
  """Cumulative sum of `[C, d]` f32 rows (reverse: from the last row), as tril(1) matmuls.

  tril(1) is exact in bf16, so splitting x into three bf16 parts gives the f32 result in three bf16 passes
  (HIGHEST would also split the 0/1 matrix and spend six).
  """
  bf16, f32 = jnp.bfloat16, jnp.float32
  tri = _tril_ones(x.shape[0]).astype(bf16)
  hi = x.astype(bf16)
  rest = x - hi.astype(f32)
  mid = rest.astype(bf16)
  lo = (rest - mid.astype(f32)).astype(bf16)
  contract = ((0,), (0,)) if reverse else ((1,), (0,))
  mm = lambda part: jax.lax.dot_general(tri, part, (contract, ((), ())), preferred_element_type=f32)
  return mm(hi) + mm(mid) + mm(lo)


def _masks(segc_ref, segr_ref, c):
  row = jax.lax.broadcasted_iota(jnp.int32, (c, 1), 0)
  col = jax.lax.broadcasted_iota(jnp.int32, (1, c), 1)
  same = segc_ref[...] == segr_ref[...]
  return row, (row >= col) & same, (row > col) & same


def _masks_from_seg(seg_rr, seg_cc, c):
  row = jax.lax.broadcasted_iota(jnp.int32, (c, 1), 0)
  col = jax.lax.broadcasted_iota(jnp.int32, (1, c), 1)
  same = seg_cc == seg_rr
  return row, (row >= col) & same, (row > col) & same


def _chunk_matrices(
    q_ref, k_ref, g_ref, beta_cc, seg_rr, seg_cc, sc_s, kk_s, right_s, precision, rin_s=None, outer=None
):
  """Masked intra-chunk scores and kk, and X = (I + kk beta)^-1, of one chunk (two-level intra with `outer`)."""
  f32 = jnp.float32
  c = g_ref.shape[0]
  if rin_s is not None:
    kda_intra.intra_fwd_rows_two_level(q_ref, k_ref, g_ref, sc_s, kk_s, right_s, rin_s, _SUB_BLOCK, outer, jnp.bfloat16)
  else:
    kda_intra.intra_fwd_rows(q_ref, k_ref, g_ref, sc_s, kk_s, right_s, _SUB_BLOCK, jnp.bfloat16)
  row, causal, strict = _masks_from_seg(seg_rr, seg_cc, c)
  scores = jnp.where(causal, sc_s[...], 0.0)
  kk = jnp.where(strict, kk_s[...], 0.0)
  col = jax.lax.broadcasted_iota(jnp.int32, (1, c), 1)
  x = _inverse(kk * beta_cc, (row == col).astype(f32), precision)
  return scores, kk, x


def _carry_keys(kf, g, seg_c):
  """(e^(g_last - g), kc = k e^(g_last - g)) on the chunk's last segment, zero before it: the state writers."""
  c = g.shape[0]
  last = seg_c == seg_c[c - 1 : c, :]
  ecar = jnp.exp(jnp.where(last, g[c - 1 : c, :] - g, -jnp.inf))
  return ecar, (kf * ecar).astype(jnp.bfloat16)


def _carry_keys_from_cc(kf, g, seg_cc):
  """(e^(g_last - g), kc = k e^(g_last - g)) on the chunk's last segment from `[C, C]` f32 `seg_cc`."""
  c = g.shape[0]
  last = _seg_col_from_cc((seg_cc == seg_cc[c - 1 : c, :]).astype(jnp.float32)) > 0.5
  ecar = jnp.exp(jnp.where(last, g[c - 1 : c, :] - g, -jnp.inf))
  return ecar, (kf * ecar).astype(jnp.bfloat16)


def _chunk_operands(q_ref, k_ref, v_ref, g_ref, beta_ref, segc_ref):
  """The WY operands of one chunk from q, k, v, g, beta and its segment layout."""
  f32, bf16 = jnp.float32, jnp.bfloat16
  seg_c = segc_ref[...]
  beta = beta_ref[...]
  g = g_ref[...]
  eg = jnp.exp(g)
  fp = (seg_c == 0).astype(f32)
  qf, kf = q_ref[...].astype(f32), k_ref[...].astype(f32)
  ecar, kc = _carry_keys(kf, g, seg_c)
  return dict(
      beta=beta,
      eg=eg,
      fp=fp,
      ecar=ecar,
      qf=qf,
      kf=kf,
      vb=(v_ref[...].astype(f32) * beta).astype(bf16),
      kb=(kf * eg * beta * fp).astype(bf16),
      qg=(qf * eg * fp).astype(bf16),
      kc=kc,
  )


def _chunk_operands_from_row(q_ref, k_ref, v_ref, g_ref, beta_col, seg_cc):
  """The WY operands of one chunk from q, k, v, g, `[C, 1]` f32 `beta_col` and `[C, C]` f32 `seg_cc`."""
  f32, bf16 = jnp.float32, jnp.bfloat16
  g = g_ref[...]
  eg = jnp.exp(g)
  fp = _seg_col_from_cc((seg_cc == 0.0).astype(f32))
  qf, kf = q_ref[...].astype(f32), k_ref[...].astype(f32)
  ecar, kc = _carry_keys_from_cc(kf, g, seg_cc)
  return dict(
      beta=beta_col,
      eg=eg,
      fp=fp,
      ecar=ecar,
      qf=qf,
      kf=kf,
      vb=(v_ref[...].astype(f32) * beta_col).astype(bf16),
      kb=(kf * eg * beta_col * fp).astype(bf16),
      qg=(qf * eg * fp).astype(bf16),
      kc=kc,
  )


def _pack_x_kk(x, kk, row, col):
  """One `[C, C]` f32 matrix holding the strictly lower kk and, transposed into the strict upper part, X - I.

  Exact: X is unit lower triangular (its block-doubling iterates keep a diagonal of exactly 1 and an upper part
  of exact zeros), so the two triangles never overlap and the add only ever adds zero.
  """
  return jnp.where(row > col, kk, 0.0) + jnp.transpose(jnp.where(row > col, x, 0.0))


def _unpack_x_kk(packed, row, col):
  """(X, kk) from `_pack_x_kk`."""
  kk = jnp.where(row > col, packed, 0.0)
  x = jnp.transpose(jnp.where(row < col, packed, 0.0)) + (row == col).astype(packed.dtype)
  return x, kk


def _fwd_kernel(
    *refs, precision, save_wy, state_stride, state_f32, cumsum, outer, mode="full", has_branch_ops=False, heads=1
):
  """Forward per chunk.

  Outputs: the chunk output, then with `state_stride` the incoming state of every `state_stride`-th chunk, then
  with `save_wy` (the VJP's forward) delta, X and kk (packed) and the scores for the bwd. With `cumsum` the g
  input is the per-step log-decay and the kernel takes its in-chunk cumulative sum. With `outer` the intra-chunk
  matrices use two block levels (`intra.intra_fwd_rows_two_level`). With `has_branch_ops`, a scalar-prefetched
  `[B, N]` int32 bitmask (`bit 0 = load_saved`, `bit 1 = save_after`, `bit 2 = skip_empty`) checkpoints/restores
  chunk state for exact branched KDA and skips strictly trailing empty chunks.

  `mode` splits the kernel in two: 'wy' computes only the chunk matrices and writes X|kk and the scores (its
  only outputs, without reading v/dl or allocating state scratch); 'from_wy' takes them as two more inputs
  instead of computing them, and with `save_wy` writes only delta. Run back to back they compute exactly what
  'full' does.
  """
  if has_branch_ops:
    branch_ops_ref = refs[0]
    refs = refs[1:]
  else:
    branch_ops_ref = None
  f32, bf16 = jnp.float32, jnp.bfloat16

  if mode == "wy":
    q_ref, k_ref, g_ref, beta_ref, segr_ref = (_view(r) for r in refs[:5])
    xk_out, sc_out = (_view(r) for r in refs[5:7])
    sc_s, kk_s, right_s = refs[7:10]
    extra = list(refs[10:])
    g_s = extra.pop(0) if cumsum else None
    rin_s = extra.pop(0) if outer else None
    c = g_ref.shape[0]
    row = jax.lax.broadcasted_iota(jnp.int32, (c, 1), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (1, c), 1)

    def _run_wy():
      g_r = g_ref
      if cumsum:
        g_s[...] = _tril_cumsum(g_ref[...])
        g_r = g_s
      seg_rr, seg_cc = _seg_mats(segr_ref)
      beta_cc = jnp.transpose(jnp.broadcast_to(beta_ref[...], (c, c)))
      scores, kk, x = _chunk_matrices(
          q_ref, k_ref, g_r, beta_cc, seg_rr, seg_cc, sc_s, kk_s, right_s, precision, rin_s, outer
      )
      xk_out[...] = _pack_x_kk(x, kk, row, col)
      sc_out[...] = scores.astype(bf16)

    if branch_ops_ref is not None:
      branch_op = branch_ops_ref[pl.program_id(0) // heads, pl.program_id(1)]
      skip_bits = jax.lax.bitwise_and(branch_op, jnp.int32(_BRANCH_SKIP_EMPTY))

      @pl.when(skip_bits != 0)
      def _():
        xk_out[...] = jnp.zeros_like(xk_out)
        sc_out[...] = jnp.zeros_like(sc_out)

      @pl.when(skip_bits == 0)
      def _():
        _run_wy()
    else:
      _run_wy()
    return

  n_in = 9 if mode == "from_wy" else 7
  n_out = 1 + int(bool(state_stride)) + (1 if mode == "from_wy" else 3) * int(save_wy)
  ins, outs, scratch = refs[:n_in], refs[n_in : n_in + n_out], refs[n_in + n_out :]
  if mode == "from_wy":
    q_ref, k_ref, v_ref, g_ref, beta_ref, segr_ref, dl_ref, xk_in, sc_in = (_view(r) for r in ins)
    s_ref = scratch[0]
    extra = list(scratch[1:])
    sc_s = kk_s = right_s = rin_s = None
    g_s = extra.pop(0) if cumsum else None
    s_saved_ref = extra.pop(0) if has_branch_ops else None
  else:
    q_ref, k_ref, v_ref, g_ref, beta_ref, segr_ref, dl_ref = (_view(r) for r in ins)
    xk_in = sc_in = None
    s_ref, sc_s, kk_s, right_s = scratch[:4]
    extra = list(scratch[4:])
    g_s = extra.pop(0) if cumsum else None
    rin_s = extra.pop(0) if outer else None
    s_saved_ref = extra.pop(0) if has_branch_ops else None

  outs = [_view(r) for r in outs]
  out_ref = outs.pop(0)
  st_ref = outs.pop(0) if state_stride else None
  delta_out = outs.pop(0) if save_wy else None
  xk_out = outs.pop(0) if (save_wy and mode == "full") else None
  sc_out = outs.pop(0) if (save_wy and mode == "full") else None

  @pl.when(pl.program_id(1) == 0)
  def _():
    s_ref[...] = jnp.zeros_like(s_ref)
    if s_saved_ref is not None:
      s_saved_ref[...] = jnp.zeros_like(s_saved_ref)

  def _run_active(branch_op):
    g_r = g_ref
    if cumsum:
      g_s[...] = _tril_cumsum(g_ref[...])
      g_r = g_s
    c = g_r.shape[0]
    row = jax.lax.broadcasted_iota(jnp.int32, (c, 1), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (1, c), 1)
    seg_rr, seg_cc = _seg_mats(segr_ref)
    if mode == "from_wy":
      x, kk = _unpack_x_kk(xk_in[...], row, col)
      scores_bf = sc_in[...]
      beta_col = _row_to_col(beta_ref[...])
    else:
      beta_cc = jnp.transpose(jnp.broadcast_to(beta_ref[...], (c, c)))
      scores, kk, x = _chunk_matrices(
          q_ref, k_ref, g_r, beta_cc, seg_rr, seg_cc, sc_s, kk_s, right_s, precision, rin_s, outer
      )
      scores_bf = scores.astype(bf16)
      beta_col = _seg_col_from_cc(beta_cc)

    if branch_op is not None and s_saved_ref is not None:

      @pl.when(_branch_flag(branch_op, _BRANCH_LOAD_SAVED))
      def _():
        s_ref[...] = s_saved_ref[...]

    o = _chunk_operands_from_row(q_ref, k_ref, v_ref, g_r, beta_col, seg_cc)
    x_bf = x.astype(bf16)
    s = s_ref[...]
    s_bf = s.astype(bf16)
    if state_stride == 1 and st_ref is not None:
      st_ref[...] = s if state_f32 else s_bf
    elif state_stride and st_ref is not None:  # the block stays resident over the stride's chunks and is written back once

      @pl.when(pl.program_id(1) % state_stride == 0)
      def _():
        assert st_ref is not None
        st_ref[...] = s if state_f32 else s_bf

    u = jnp.dot(x_bf, o["vb"], preferred_element_type=f32)
    w = jnp.dot(x_bf, o["kb"], preferred_element_type=f32)
    delta_bf = (u - jnp.dot(w.astype(bf16), s_bf, preferred_element_type=f32)).astype(bf16)
    if delta_out is not None:
      delta_out[...] = delta_bf
    if xk_out is not None and sc_out is not None:
      xk_out[...] = _pack_x_kk(x, kk, row, col)
      sc_out[...] = scores_bf
    out = jnp.dot(o["qg"], s_bf, preferred_element_type=f32) + jnp.dot(scores_bf, delta_bf, preferred_element_type=f32)
    out_ref[...] = out.astype(out_ref.dtype)
    new = _scale_rows_by_row(s, dl_ref[...]) + _tn(o["kc"], delta_bf)
    # The bf16 state rounds S between chunks; the f32 state keeps it (its matmuls round their operands, as
    # default-precision f32 matmuls do on TPU).
    s_ref[...] = new if state_f32 else new.astype(bf16).astype(f32)
    if branch_op is not None and s_saved_ref is not None:

      @pl.when(_branch_flag(branch_op, _BRANCH_SAVE_AFTER))
      def _():
        s_saved_ref[...] = s_ref[...]

  if branch_ops_ref is not None:
    branch_op = branch_ops_ref[pl.program_id(0) // heads, pl.program_id(1)]
    skip_bits = jax.lax.bitwise_and(branch_op, jnp.int32(_BRANCH_SKIP_EMPTY))

    @pl.when(skip_bits != 0)
    def _():
      out_ref[...] = jnp.zeros_like(out_ref)
      if state_stride == 1 and st_ref is not None:
        st_ref[...] = jnp.zeros_like(st_ref)
      elif state_stride and st_ref is not None:

        @pl.when(pl.program_id(1) % state_stride == 0)
        def _():
          assert st_ref is not None
          st_ref[...] = jnp.zeros_like(st_ref)

      if delta_out is not None:
        delta_out[...] = jnp.zeros_like(delta_out)
      if xk_out is not None and sc_out is not None:
        xk_out[...] = jnp.zeros_like(xk_out)
        sc_out[...] = jnp.zeros_like(sc_out)

    @pl.when(skip_bits == 0)
    def _():
      _run_active(branch_op)
  else:
    _run_active(None)


def _states_kernel(*refs, state_f32, cumsum, has_branch_ops=False, heads=1):
  """Chunk states S_c from the saved deltas: the forward's recurrence alone, with the same arithmetic."""
  if has_branch_ops:
    branch_ops_ref = refs[0]
    refs = refs[1:]
  else:
    branch_ops_ref = None
  k_ref, g_ref, segr_ref, dl_ref, de_ref, st_ref = (_view(r) for r in refs[:6])
  s_ref = refs[6]
  extra = list(refs[7:])
  g_s = extra.pop(0) if cumsum else None
  s_saved_ref = extra.pop(0) if has_branch_ops else None

  @pl.when(pl.program_id(1) == 0)
  def _():
    s_ref[...] = jnp.zeros_like(s_ref)
    if s_saved_ref is not None:
      s_saved_ref[...] = jnp.zeros_like(s_saved_ref)

  def _run_active(branch_op):
    if branch_op is not None and s_saved_ref is not None:

      @pl.when(_branch_flag(branch_op, _BRANCH_LOAD_SAVED))
      def _():
        s_ref[...] = s_saved_ref[...]

    g_r = g_ref
    if cumsum:
      g_s[...] = _tril_cumsum(g_ref[...])
      g_r = g_s

    f32, bf16 = jnp.float32, jnp.bfloat16
    _, seg_cc = _seg_mats(segr_ref)
    _, kc = _carry_keys_from_cc(k_ref[...].astype(f32), g_r[...], seg_cc)
    s = s_ref[...]
    st_ref[...] = s if state_f32 else s.astype(bf16)
    new = _scale_rows_by_row(s, dl_ref[...]) + _tn(kc, de_ref[...])
    s_ref[...] = new if state_f32 else new.astype(bf16).astype(f32)
    if branch_op is not None and s_saved_ref is not None:

      @pl.when(_branch_flag(branch_op, _BRANCH_SAVE_AFTER))
      def _():
        s_saved_ref[...] = s_ref[...]

  if branch_ops_ref is not None:
    branch_op = branch_ops_ref[pl.program_id(0) // heads, pl.program_id(1)]
    skip_bits = jax.lax.bitwise_and(branch_op, jnp.int32(_BRANCH_SKIP_EMPTY))

    @pl.when(skip_bits != 0)
    def _():
      st_ref[...] = jnp.zeros_like(st_ref)

    @pl.when(skip_bits == 0)
    def _():
      _run_active(branch_op)
  else:
    _run_active(None)


def _rebuilt_state(st_ref, kp_ref, gp_ref, segp_ref, dlp_ref, dep_ref, st_s, gp_s, state_f32, reverse=True):
  """State of an odd chunk c from the saved state of chunk c - 1 and that chunk's k, decay and delta.

  Same arithmetic as the forward's recurrence step, so the result is bit-identical to the state it carried.
  Leaves the state of the current chunk (saved or rebuilt) in `st_s`.
  """
  f32, bf16 = jnp.float32, jnp.bfloat16
  c_idx = (pl.num_programs(1) - 1 - pl.program_id(1)) if reverse else pl.program_id(1)
  st_s[...] = st_ref[...].astype(f32)

  @pl.when(c_idx % 2 == 1)
  def _():
    g = gp_ref
    if gp_s is not None:
      gp_s[...] = _tril_cumsum(gp_ref[...])
      g = gp_s
    _, segp_cc = _seg_mats(segp_ref)
    _, kc = _carry_keys_from_cc(kp_ref[...].astype(f32), g[...], segp_cc)
    new = _scale_rows_by_row(st_s[...], dlp_ref[...]) + _tn(kc, dep_ref[...])
    st_s[...] = new if state_f32 else new.astype(bf16).astype(f32)


def _bwd_kernel(*refs, precision, cumsum, outer, state_stride, state_f32, has_branch_ops=False, heads=1):
  """Backward per chunk, last chunk first; with `cumsum` g is the per-step log-decay and so is its gradient.

  With `state_stride` 2 the states input holds only even chunks' states and five more inputs carry the previous
  chunk's k, g, segment row, decay and delta, from which `_rebuilt_state` makes an odd chunk's state.
  """
  if has_branch_ops:
    branch_ops_ref = refs[0]
    refs = refs[1:]
  else:
    branch_ops_ref = None
  n_in = 12 + (5 if state_stride == 2 else 0)
  ins, outs, scratch = refs[:n_in], refs[n_in : n_in + 6], refs[n_in + 6 :]
  q_ref, k_ref, v_ref, g_ref, beta_ref, segr_ref, dl_ref, st_ref, de_ref, xk_ref, sc_ref, do_ref = (
      _view(r) for r in ins[:12]
  )
  prev_refs = tuple(_view(r) for r in ins[12:17]) if state_stride == 2 else None
  dq_ref, dk_ref, dv_ref, dg_ref, dbeta_ref, ddl_ref = (_view(r) for r in outs)
  r_ref, ds_s, dkk_s, rexp_s, col_s, dq_s, row_s, piv_s = scratch[:8]
  extra = list(scratch[8:])

  g_s = extra.pop(0) if cumsum else None
  rin_s = extra.pop(0) if outer else None
  st_s = extra.pop(0) if state_stride == 2 else None
  gp_s = extra.pop(0) if (state_stride == 2 and cumsum) else None
  r_saved_ref = extra.pop(0) if has_branch_ops else None

  @pl.when(pl.program_id(1) == 0)
  def _():
    r_ref[...] = jnp.zeros_like(r_ref)
    if r_saved_ref is not None:
      r_saved_ref[...] = jnp.zeros_like(r_saved_ref)

  def _run_active(branch_op):
    g_r = g_ref
    if cumsum:
      g_s[...] = _tril_cumsum(g_ref[...])
      g_r = g_s
    st_r = st_ref
    if state_stride == 2:
      kp_ref, gp_ref, segp_ref, dlp_ref, dep_ref = prev_refs
      _rebuilt_state(st_ref, kp_ref, gp_ref, segp_ref, dlp_ref, dep_ref, st_s, gp_s, state_f32, reverse=True)
      st_r = st_s

    f32, bf16 = jnp.float32, jnp.bfloat16
    c = g_r.shape[0]
    seg_rr, seg_cc = _seg_mats(segr_ref)
    row, causal, strict = _masks_from_seg(seg_rr, seg_cc, c)
    beta_cc = jnp.transpose(jnp.broadcast_to(beta_ref[...], (c, c)))
    beta_col = _seg_col_from_cc(beta_cc)
    o = _chunk_operands_from_row(q_ref, k_ref, v_ref, g_r, beta_col, seg_cc)
    x, kk = _unpack_x_kk(xk_ref[...], row, jax.lax.broadcasted_iota(jnp.int32, (1, c), 1))
    x_bf, scores_bf = x.astype(bf16), sc_ref[...]
    states_f, delta = st_r[...].astype(f32), de_ref[...]
    states = states_f.astype(bf16)
    d_out = do_ref[...].astype(bf16)
    # Readout out = qg S + scores delta.
    dqg = _nt(d_out, states)
    dsc = _nt(d_out, delta)
    g_states = _tn(o["qg"], d_out)
    g_delta = _tn(scores_bf, d_out)
    # Recurrence, carrying r = dL/dS_{c+1} backwards (and summing sibling-branch state cotangents via r_saved_ref).
    if branch_op is not None and r_saved_ref is not None:

      @pl.when(_branch_flag(branch_op, _BRANCH_SAVE_AFTER))
      def _():
        r_ref[...] = r_ref[...] + r_saved_ref[...]
        r_saved_ref[...] = jnp.zeros_like(r_saved_ref)

    r = r_ref[...]
    r_bf = r.astype(bf16)
    dd = g_delta + jnp.dot(o["kc"], r_bf, preferred_element_type=f32)
    dd_bf = dd.astype(bf16)
    w_bf = jnp.dot(x_bf, o["kb"], preferred_element_type=f32).astype(bf16)
    dw_bf = (-_nt(dd_bf, states)).astype(bf16)
    dkc = _nt(delta, r_bf)
    ddl_ref[...] = _col_to_row(jnp.sum(states_f * r, axis=-1, keepdims=True))
    r_in = g_states + _scale_rows_by_row(r, dl_ref[...]) - _tn(w_bf, dd_bf)
    if branch_op is not None and r_saved_ref is not None:
      r_ref[...] = r_in

      @pl.when(_branch_flag(branch_op, _BRANCH_LOAD_SAVED))
      def _():
        r_saved_ref[...] = r_saved_ref[...] + r_in
        r_ref[...] = jnp.zeros_like(r_ref)
    else:
      r_ref[...] = r_in
    # u = X vb, w = X kb.
    dx = _nt(dd_bf, o["vb"]) + _nt(dw_bf, o["kb"])
    dvb = _tn(x_bf, dd_bf)
    dkb = _tn(x_bf, dw_bf)
    # X = (I + m)^-1: dm = -X^T dX X^T on the strictly lower part; m = kk * beta.
    dm = -_mm(_mm(x, dx, precision, ((0,), (0,))), x, precision, ((1,), (1,)))
    dm = jnp.where(strict, dm, 0.0)
    dbeta = jnp.sum(dm * kk, axis=1, keepdims=True)
    dkk_s[...] = dm * beta_cc
    ds_s[...] = jnp.where(causal, dsc, 0.0)
    if outer:
      dq_i, dk_i, dg_i = kda_intra.intra_bwd_compute_two_level(
          q_ref, k_ref, g_r, ds_s, dkk_s, rexp_s, col_s, dq_s, row_s, piv_s, rin_s, _SUB_BLOCK, outer, bf16
      )
    else:
      dq_i, dk_i, dg_i = kda_intra.intra_bwd_compute(
          q_ref, k_ref, g_r, ds_s, dkk_s, rexp_s, col_s, dq_s, row_s, piv_s, _SUB_BLOCK, bf16
      )
    # WY operands: vb = v beta, kb = k e^g beta fp, qg = q e^g fp, kc = k e^(g_last - g) on the last segment.
    eg, fp, ecar, qf, kf, beta = o["eg"], o["fp"], o["ecar"], o["qf"], o["kf"], o["beta"]
    kegfp = kf * eg * fp
    dv_ref[...] = (dvb * beta).astype(dv_ref.dtype)
    dbeta_col = (
        dbeta + jnp.sum(dvb * v_ref[...].astype(f32), axis=1, keepdims=True) + jnp.sum(dkb * kegfp, axis=1, keepdims=True)
    )
    dbeta_ref[...] = _col_to_row(dbeta_col)
    dq_ref[...] = (dq_i + dqg * eg * fp).astype(dq_ref.dtype)
    dk_ref[...] = (dk_i + dkb * (eg * beta * fp) + dkc * ecar).astype(dk_ref.dtype)
    carry = dkc * kf * ecar
    dg = dg_i + dkb * kegfp * beta + dqg * (qf * eg * fp) - carry
    dg = dg + jnp.where(row == c - 1, jnp.sum(carry, axis=0, keepdims=True), 0.0)
    if cumsum:  # through g = tril(1) ld: dld = tril(1)^T dg, a reverse cumulative sum
      dg = _tril_cumsum(dg, reverse=True)
    dg_ref[...] = dg

  if branch_ops_ref is not None:
    c_idx = pl.num_programs(1) - 1 - pl.program_id(1)
    branch_op = branch_ops_ref[pl.program_id(0) // heads, c_idx]
    skip_bits = jax.lax.bitwise_and(branch_op, jnp.int32(_BRANCH_SKIP_EMPTY))

    @pl.when(skip_bits != 0)
    def _():
      dq_ref[...] = jnp.zeros_like(dq_ref)
      dk_ref[...] = jnp.zeros_like(dk_ref)
      dv_ref[...] = jnp.zeros_like(dv_ref)
      dg_ref[...] = jnp.zeros_like(dg_ref)
      dbeta_ref[...] = jnp.zeros_like(dbeta_ref)
      ddl_ref[...] = jnp.zeros_like(ddl_ref)

    @pl.when(skip_bits == 0)
    def _():
      _run_active(branch_op)
  else:
    _run_active(None)


def _bwd_r_kernel(*refs, cumsum, state_stride, state_f32, has_branch_ops=False, heads=1):
  """Split backward Pass 1 (`bh == 1`): sequential reverse R-recurrence writing bf16 `r_bf` and f32 `ddl`."""
  if has_branch_ops:
    branch_ops_ref = refs[0]
    refs = refs[1:]
  else:
    branch_ops_ref = None
  n_in = 10 + (5 if state_stride == 2 else 0)
  ins, outs, scratch = refs[:n_in], refs[n_in : n_in + 2], refs[n_in + 2 :]
  q_ref, k_ref, g_ref, beta_ref, segr_ref, dl_ref, st_ref, xk_ref, sc_ref, do_ref = (_view(r) for r in ins[:10])
  prev_refs = tuple(_view(r) for r in ins[10:15]) if state_stride == 2 else None
  r_bf_ref, ddl_ref = (_view(r) for r in outs)
  r_ref = scratch[0]
  extra = list(scratch[1:])
  g_s = extra.pop(0) if cumsum else None
  st_s = extra.pop(0) if state_stride == 2 else None
  gp_s = extra.pop(0) if (state_stride == 2 and cumsum) else None
  r_saved_ref = extra.pop(0) if has_branch_ops else None

  @pl.when(pl.program_id(1) == 0)
  def _():
    r_ref[...] = jnp.zeros_like(r_ref)
    if r_saved_ref is not None:
      r_saved_ref[...] = jnp.zeros_like(r_saved_ref)

  def _run_active(branch_op):
    g_r = g_ref
    if cumsum:
      g_s[...] = _tril_cumsum(g_ref[...])
      g_r = g_s
    st_r = st_ref
    if state_stride == 2:
      kp_ref, gp_ref, segp_ref, dlp_ref, dep_ref = prev_refs
      _rebuilt_state(st_ref, kp_ref, gp_ref, segp_ref, dlp_ref, dep_ref, st_s, gp_s, state_f32, reverse=True)
      st_r = st_s

    f32, bf16 = jnp.float32, jnp.bfloat16
    c = g_r.shape[0]
    row = jax.lax.broadcasted_iota(jnp.int32, (c, 1), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (1, c), 1)
    _, seg_cc = _seg_mats(segr_ref)
    beta = _row_to_col(beta_ref[...])
    g = g_r[...]
    eg = jnp.exp(g)
    fp = _seg_col_from_cc((seg_cc == 0.0).astype(f32))
    qf, kf = q_ref[...].astype(f32), k_ref[...].astype(f32)
    _, kc = _carry_keys_from_cc(kf, g, seg_cc)
    kb = (kf * eg * beta * fp).astype(bf16)
    qg = (qf * eg * fp).astype(bf16)
    x_bf = (jnp.transpose(jnp.where(row < col, xk_ref[...], 0.0)) + (row == col).astype(f32)).astype(bf16)
    scores_bf = sc_ref[...]
    states_f = st_r[...].astype(f32)
    d_out = do_ref[...].astype(bf16)
    g_states = _tn(qg, d_out)
    g_delta = _tn(scores_bf, d_out)

    if branch_op is not None and r_saved_ref is not None:

      @pl.when(_branch_flag(branch_op, _BRANCH_SAVE_AFTER))
      def _():
        r_ref[...] = r_ref[...] + r_saved_ref[...]
        r_saved_ref[...] = jnp.zeros_like(r_saved_ref)

    r = r_ref[...]
    r_bf = r.astype(bf16)
    r_bf_ref[...] = r_bf
    dd = g_delta + jnp.dot(kc, r_bf, preferred_element_type=f32)
    dd_bf = dd.astype(bf16)
    w_bf = jnp.dot(x_bf, kb, preferred_element_type=f32).astype(bf16)
    # Compute ddl in f32 from f32 r (matches monolithic `_bwd_kernel` bit-for-bit).
    ddl_ref[...] = _col_to_row(jnp.sum(states_f * r, axis=-1, keepdims=True))
    r_in = g_states + _scale_rows_by_row(r, dl_ref[...]) - _tn(w_bf, dd_bf)
    if branch_op is not None and r_saved_ref is not None:
      r_ref[...] = r_in

      @pl.when(_branch_flag(branch_op, _BRANCH_LOAD_SAVED))
      def _():
        r_saved_ref[...] = r_saved_ref[...] + r_in
        r_ref[...] = jnp.zeros_like(r_ref)
    else:
      r_ref[...] = r_in

  if branch_ops_ref is not None:
    c_idx = pl.num_programs(1) - 1 - pl.program_id(1)
    branch_op = branch_ops_ref[pl.program_id(0) // heads, c_idx]
    skip_bits = jax.lax.bitwise_and(branch_op, jnp.int32(_BRANCH_SKIP_EMPTY))

    @pl.when(skip_bits != 0)
    def _():
      r_bf_ref[...] = jnp.zeros_like(r_bf_ref)
      ddl_ref[...] = jnp.zeros_like(ddl_ref)

    @pl.when(skip_bits == 0)
    def _():
      _run_active(branch_op)
  else:
    _run_active(None)


def _bwd_intra_kernel(*refs, precision, cumsum, outer, state_stride, state_f32, has_branch_ops=False, heads=1):
  """Split backward Pass 2 (`bh == 1`, `_PARALLEL` across both MegaCores): chunk-independent intra + WY bwd."""
  if has_branch_ops:
    branch_ops_ref = refs[0]
    refs = refs[1:]
  else:
    branch_ops_ref = None
  n_in = 12 + (5 if state_stride == 2 else 0)
  ins, outs, scratch = refs[:n_in], refs[n_in : n_in + 5], refs[n_in + 5 :]
  q_ref, k_ref, v_ref, g_ref, beta_ref, segr_ref, st_ref, de_ref, xk_ref, sc_ref, do_ref, r_bf_ref = (
      _view(r) for r in ins[:12]
  )
  prev_refs = tuple(_view(r) for r in ins[12:17]) if state_stride == 2 else None
  dq_ref, dk_ref, dv_ref, dg_ref, dbeta_ref = (_view(r) for r in outs)
  ds_s, dkk_s, rexp_s, col_s, dq_s, row_s, piv_s = scratch[:7]
  extra = list(scratch[7:])
  g_s = extra.pop(0) if cumsum else None
  rin_s = extra.pop(0) if outer else None
  st_s = extra.pop(0) if state_stride == 2 else None
  gp_s = extra.pop(0) if (state_stride == 2 and cumsum) else None

  def _run_active():
    g_r = g_ref
    if cumsum:
      g_s[...] = _tril_cumsum(g_ref[...])
      g_r = g_s
    st_r = st_ref
    if state_stride == 2:
      kp_ref, gp_ref, segp_ref, dlp_ref, dep_ref = prev_refs
      _rebuilt_state(st_ref, kp_ref, gp_ref, segp_ref, dlp_ref, dep_ref, st_s, gp_s, state_f32, reverse=False)
      st_r = st_s

    f32, bf16 = jnp.float32, jnp.bfloat16
    c = g_r.shape[0]
    seg_rr, seg_cc = _seg_mats(segr_ref)
    row, causal, strict = _masks_from_seg(seg_rr, seg_cc, c)
    beta_cc = jnp.transpose(jnp.broadcast_to(beta_ref[...], (c, c)))
    beta_col = _seg_col_from_cc(beta_cc)
    o = _chunk_operands_from_row(q_ref, k_ref, v_ref, g_r, beta_col, seg_cc)
    x, kk = _unpack_x_kk(xk_ref[...], row, jax.lax.broadcasted_iota(jnp.int32, (1, c), 1))
    x_bf, scores_bf = x.astype(bf16), sc_ref[...]
    states = st_r[...].astype(f32).astype(bf16)
    delta = de_ref[...]
    d_out = do_ref[...].astype(bf16)
    r_bf = r_bf_ref[...]
    dqg = _nt(d_out, states)
    dsc = _nt(d_out, delta)
    g_delta = _tn(scores_bf, d_out)
    dd = g_delta + jnp.dot(o["kc"], r_bf, preferred_element_type=f32)
    dd_bf = dd.astype(bf16)
    w_bf = jnp.dot(x_bf, o["kb"], preferred_element_type=f32).astype(bf16)
    dw_bf = (-_nt(dd_bf, states)).astype(bf16)
    dkc = _nt(delta, r_bf)
    dx = _nt(dd_bf, o["vb"]) + _nt(dw_bf, o["kb"])
    dvb = _tn(x_bf, dd_bf)
    dkb = _tn(x_bf, dw_bf)
    dm = -_mm(_mm(x, dx, precision, ((0,), (0,))), x, precision, ((1,), (1,)))
    dm = jnp.where(strict, dm, 0.0)
    dbeta = jnp.sum(dm * kk, axis=1, keepdims=True)
    dkk_s[...] = dm * beta_cc
    ds_s[...] = jnp.where(causal, dsc, 0.0)
    if outer:
      dq_i, dk_i, dg_i = kda_intra.intra_bwd_compute_two_level(
          q_ref, k_ref, g_r, ds_s, dkk_s, rexp_s, col_s, dq_s, row_s, piv_s, rin_s, _SUB_BLOCK, outer, bf16
      )
    else:
      dq_i, dk_i, dg_i = kda_intra.intra_bwd_compute(
          q_ref, k_ref, g_r, ds_s, dkk_s, rexp_s, col_s, dq_s, row_s, piv_s, _SUB_BLOCK, bf16
      )
    eg, fp, ecar, qf, kf, beta = o["eg"], o["fp"], o["ecar"], o["qf"], o["kf"], o["beta"]
    kegfp = kf * eg * fp
    dv_ref[...] = (dvb * beta).astype(dv_ref.dtype)
    dbeta_col = (
        dbeta + jnp.sum(dvb * v_ref[...].astype(f32), axis=1, keepdims=True) + jnp.sum(dkb * kegfp, axis=1, keepdims=True)
    )
    dbeta_ref[...] = _col_to_row(dbeta_col)
    dq_ref[...] = (dq_i + dqg * eg * fp).astype(dq_ref.dtype)
    dk_ref[...] = (dk_i + dkb * (eg * beta * fp) + dkc * ecar).astype(dk_ref.dtype)
    carry = dkc * kf * ecar
    dg = dg_i + dkb * kegfp * beta + dqg * (qf * eg * fp) - carry
    dg = dg + jnp.where(row == c - 1, jnp.sum(carry, axis=0, keepdims=True), 0.0)
    if cumsum:
      dg = _tril_cumsum(dg, reverse=True)
    dg_ref[...] = dg

  if branch_ops_ref is not None:
    branch_op = branch_ops_ref[pl.program_id(0) // heads, pl.program_id(1)]
    skip_bits = jax.lax.bitwise_and(branch_op, jnp.int32(_BRANCH_SKIP_EMPTY))

    @pl.when(skip_bits != 0)
    def _():
      dq_ref[...] = jnp.zeros_like(dq_ref)
      dk_ref[...] = jnp.zeros_like(dk_ref)
      dv_ref[...] = jnp.zeros_like(dv_ref)
      dg_ref[...] = jnp.zeros_like(dg_ref)
      dbeta_ref[...] = jnp.zeros_like(dbeta_ref)

    @pl.when(skip_bits == 0)
    def _():
      _run_active()
  else:
    _run_active()


def _chunk_of(n, reverse, chunk_map=None):
  """Grid step j -> chunk index (reverse: last chunk first), optionally mapped by `chunk_map`."""
  base = (lambda j: n - 1 - j) if reverse else (lambda j: j)
  return base if chunk_map is None else (lambda j: chunk_map(base(j)))


def _specs(n, heads, reverse, chunk_map=None):
  ch = _chunk_of(n, reverse, chunk_map)
  per = lambda *s: pl.BlockSpec((1, 1) + s, lambda i, j, *_: (i, ch(j), 0, 0))
  seg = lambda *s: pl.BlockSpec((1, 1) + s, lambda i, j, *_: (i // heads, ch(j), 0, 0))
  return per, seg


def _tok_spec(n, c, heads, reverse, chunk_map=None):
  """Chunk (b, n, head h) of a token-major `[B, T, H * d]` array as a `[1, C, d]` block, for grid step (b * H + h, n)."""
  ch = _chunk_of(n, reverse, chunk_map)
  return lambda d: pl.BlockSpec((1, c, d), lambda i, j, *_: (i // heads, ch(j), i % heads))


def _states_rows(n, state_stride):
  return -(-n // state_stride)


_PARAMS = pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary"))
_PARALLEL = pltpu.CompilerParams(dimension_semantics=("parallel", "parallel"))  # no state carried across chunks


def _dims(q, v, beta, heads, token_major):
  """(bh, n, c, dk, dv) from chunked `[BH, N, C, d]` or token-major `[B, T, H * d]` q and v."""
  bh, n = beta.shape[:2]
  c = max(beta.shape[2], beta.shape[3])
  if token_major:
    return bh, n, c, q.shape[-1] // heads, v.shape[-1] // heads
  return bh, n, c, q.shape[-1], v.shape[-1]


def _fwd_call(
    q, k, v, g, beta, seg_col, seg_row, dl, heads, precision, interpret, save=False, state_f32=False, token_major=False,
    outer=None, out_dtype=jnp.float32, state_stride=None, mode="full", wy=None, branch_ops=None, split_bh1=True,
):  # fmt: skip
  """The forward kernel. Returns [out] + [states] (if `state_stride`) + [delta, X|kk, scores] (if `save`).

  `state_stride` defaults to 1 with `save` (every chunk's state for the bwd) and 0 without. `mode='wy'` returns
  only [X|kk, scores]; `mode='from_wy'` takes them as `wy` and returns [out] + [states] + [delta] (if `save`).
  When `bh == 1` and `mode == 'full'` (`split_bh1=True`), auto-dispatches `mode='wy'` (`_PARALLEL`, both
  MegaCores) followed by `mode='from_wy'` (bit-identical to `'full'`).
  """
  del seg_col
  if state_stride is None:
    state_stride = 1 if save else 0
  beta_r = _to_row_tile(beta)
  seg_r = _to_row_tile(seg_row)
  dl_r = _to_row_tile(dl)
  bh, n, c, dk, dv = _dims(q, v, beta_r, heads, token_major)
  if mode == "full" and bh == 1 and split_bh1:
    x_kk, scores = _fwd_call(
        q, k, v, g, beta_r, seg_r, seg_r, dl_r, heads, precision, interpret,
        state_f32=state_f32, token_major=token_major, outer=outer, mode="wy", branch_ops=branch_ops,
    )  # fmt: skip
    outs = _fwd_call(
        q, k, v, g, beta_r, seg_r, seg_r, dl_r, heads, precision, interpret,
        save=save, state_f32=state_f32, token_major=token_major, outer=outer, out_dtype=out_dtype,
        state_stride=state_stride, mode="from_wy", wy=(x_kk, scores), branch_ops=branch_ops,
    )  # fmt: skip
    return list(outs) + ([x_kk, scores] if save else [])

  use_branch = branch_ops is not None
  if use_branch and mode != "wy" and state_stride == 2:
    raise ValueError("Branched KDA requires state_stride in (0, 1), got state_stride=2.")
  per, seg = _specs(n, heads, reverse=False)
  tok = _tok_spec(n, c, heads, reverse=False) if token_major else (lambda d: per(c, d))
  if mode == "wy":
    in_specs = [tok(dk), tok(dk), tok(dk), per(1, c), seg(1, c)]
    args = [q, k, g, beta_r, seg_r]
    out_specs = [per(c, c), per(c, c)]
    out_shape = [jax.ShapeDtypeStruct((bh, n, c, c), dt) for dt in (jnp.float32, jnp.bfloat16)]
    state_stride, save = 0, False
    scratch_shapes = [
        pltpu.VMEM((c, c), jnp.float32),
        pltpu.VMEM((c, c), jnp.float32),
        pltpu.VMEM((c, dk), jnp.float32),
    ] + [pltpu.VMEM((c, dk), jnp.float32) for _ in range(bool(token_major) + bool(outer))]
  else:
    if mode == "from_wy":
      assert wy is not None
      in_specs = [tok(dk), tok(dk), tok(dv), tok(dk), per(1, c), seg(1, c), per(1, dk), per(c, c), per(c, c)]
      args = [q, k, v, g, beta_r, seg_r, dl_r, wy[0], wy[1]]
      scratch_shapes = (
          [pltpu.VMEM((dk, dv), jnp.float32)]
          + ([pltpu.VMEM((c, dk), jnp.float32)] if token_major else [])
          + ([pltpu.VMEM((dk, dv), jnp.float32)] if use_branch else [])
      )
    else:
      in_specs = [tok(dk), tok(dk), tok(dv), tok(dk), per(1, c), seg(1, c), per(1, dk)]
      args = [q, k, v, g, beta_r, seg_r, dl_r]
      scratch_shapes = (
          [
              pltpu.VMEM((dk, dv), jnp.float32),
              pltpu.VMEM((c, c), jnp.float32),
              pltpu.VMEM((c, c), jnp.float32),
              pltpu.VMEM((c, dk), jnp.float32),
          ]
          + [pltpu.VMEM((c, dk), jnp.float32) for _ in range(bool(token_major) + bool(outer))]
          + ([pltpu.VMEM((dk, dv), jnp.float32)] if use_branch else [])
      )
    out_specs = [tok(dv)]
    out_shape = [jax.ShapeDtypeStruct((q.shape[0], q.shape[1], heads * dv) if token_major else (bh, n, c, dv), out_dtype)]
    if state_stride:
      st_per, _ = _specs(n, heads, reverse=False, chunk_map=lambda ci: ci // state_stride)
      out_specs.append(st_per(dk, dv))
      rows = _states_rows(n, state_stride)
      out_shape.append(jax.ShapeDtypeStruct((bh, rows, dk, dv), jnp.float32 if state_f32 else jnp.bfloat16))
    if save:  # delta (bf16), plus X|kk (f32) and scores (bf16) in full mode
      out_specs += [per(c, dv)]
      out_shape += [jax.ShapeDtypeStruct((bh, n, c, dv), jnp.bfloat16)]
      if mode == "full":
        out_specs += [per(c, c), per(c, c)]
        out_shape += [jax.ShapeDtypeStruct((bh, n, c, c), dt) for dt in (jnp.float32, jnp.bfloat16)]

  compiler_params = _PARALLEL if mode == "wy" else _PARAMS
  kernel = functools.partial(
      _fwd_kernel,
      precision=precision,
      save_wy=save,
      state_stride=state_stride,
      state_f32=state_f32,
      cumsum=token_major,
      outer=outer,
      mode=mode,
      has_branch_ops=use_branch,
      heads=heads,
  )
  if use_branch:
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(bh, n),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=compiler_params,
        interpret=interpret,
    )(branch_ops.astype(jnp.int32), *args)
  return pl.pallas_call(
      kernel,
      grid=(bh, n),
      in_specs=in_specs,
      out_specs=out_specs,
      out_shape=out_shape,
      scratch_shapes=scratch_shapes,
      compiler_params=compiler_params,
      interpret=interpret,
  )(*args)


def _states_call(k, g, seg_col, dl, delta, heads, interpret, state_f32=False, token_major=False, branch_ops=None):
  """Chunk states `[BH, N, dk, dv]` from the deltas the forward saved, with the forward's recurrence arithmetic."""
  bh, n, c, dv = delta.shape
  seg_r = _to_row_tile(seg_col)
  dl_r = _to_row_tile(dl)
  dk = dl_r.shape[3]
  per, seg = _specs(n, heads, reverse=False)
  tok = _tok_spec(n, c, heads, reverse=False) if token_major else (lambda d: per(c, d))
  use_branch = branch_ops is not None
  in_specs = [tok(dk), tok(dk), seg(1, c), per(1, dk), per(c, dv)]
  out_specs = per(dk, dv)
  out_shape = jax.ShapeDtypeStruct((bh, n, dk, dv), jnp.float32 if state_f32 else jnp.bfloat16)
  scratch_shapes = (
      [pltpu.VMEM((dk, dv), jnp.float32)]
      + [pltpu.VMEM((c, dk), jnp.float32)] * bool(token_major)
      + ([pltpu.VMEM((dk, dv), jnp.float32)] if use_branch else [])
  )
  kernel = functools.partial(
      _states_kernel, state_f32=state_f32, cumsum=token_major, has_branch_ops=use_branch, heads=heads
  )
  if use_branch:
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(bh, n),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=_PARAMS,
        interpret=interpret,
    )(branch_ops.astype(jnp.int32), k, g, seg_r, dl_r, delta)
  return pl.pallas_call(
      kernel,
      grid=(bh, n),
      in_specs=in_specs,
      out_specs=out_specs,
      out_shape=out_shape,
      scratch_shapes=scratch_shapes,
      compiler_params=_PARAMS,
      interpret=interpret,
  )(k, g, seg_r, dl_r, delta)


def _bwd_r_call(
    q, k, v, g, beta, seg_col, dl, states, delta, x_kk, scores, d_out, heads, interpret,
    token_major=False, state_stride=1, state_f32=True, branch_ops=None,
):  # fmt: skip
  """Split backward Pass 1: sequential reverse R-recurrence returning `[r_bf, ddl]`."""
  beta_r = _to_row_tile(beta)
  seg_r = _to_row_tile(seg_col)
  dl_r = _to_row_tile(dl)
  bh, n, c, dk, dv = _dims(q, v, beta_r, heads, token_major)
  per, seg = _specs(n, heads, reverse=True)
  tok = _tok_spec(n, c, heads, reverse=True) if token_major else (lambda d: per(c, d))
  st_per, _ = _specs(n, heads, reverse=True, chunk_map=lambda ci: ci // state_stride)
  extra_specs, extra_args, extra_scratch = [], [], []
  use_branch = branch_ops is not None
  if state_stride == 2:
    if use_branch:
      raise ValueError("Branched KDA requires state_stride in (0, 1), got state_stride=2.")
    pick = lambda ci: 2 * (ci // 2)
    p_per, p_seg = _specs(n, heads, reverse=True, chunk_map=pick)
    p_tok = _tok_spec(n, c, heads, reverse=True, chunk_map=pick) if token_major else (lambda d: p_per(c, d))
    extra_specs = [p_tok(dk), p_tok(dk), p_seg(1, c), p_per(1, dk), p_per(c, dv)]
    extra_args = [k, g, seg_r, dl_r, delta]
    extra_scratch = [pltpu.VMEM((dk, dv), jnp.float32)] + [pltpu.VMEM((c, dk), jnp.float32)] * bool(token_major)
  elif state_stride != 1:
    raise ValueError(f"state_stride must be 1 or 2 in the bwd kernel, got {state_stride}")
  if use_branch:
    extra_scratch = extra_scratch + [pltpu.VMEM((dk, dv), jnp.float32)]
  in_specs = [
      tok(dk),
      tok(dk),
      tok(dk),
      per(1, c),
      seg(1, c),
      per(1, dk),
      st_per(dk, dv),
      per(c, c),
      per(c, c),
      tok(dv),
  ] + extra_specs
  out_specs = [per(dk, dv), per(1, dk)]
  out_shape = [
      jax.ShapeDtypeStruct((bh, n, dk, dv), jnp.bfloat16),
      jax.ShapeDtypeStruct(dl_r.shape, dl_r.dtype),
  ]
  scratch_shapes = (
      [pltpu.VMEM((dk, dv), jnp.float32)]
      + ([pltpu.VMEM((c, dk), jnp.float32)] if token_major else [])
      + extra_scratch
  )
  kernel = functools.partial(
      _bwd_r_kernel,
      cumsum=token_major,
      state_stride=state_stride,
      state_f32=state_f32,
      has_branch_ops=use_branch,
      heads=heads,
  )
  call_args = (q, k, g, beta_r, seg_r, dl_r, states, x_kk, scores, d_out, *extra_args)
  if use_branch:
    r_bf, ddl_r = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(bh, n),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=_PARAMS,
        interpret=interpret,
    )(branch_ops.astype(jnp.int32), *call_args)
  else:
    r_bf, ddl_r = pl.pallas_call(
        kernel,
        grid=(bh, n),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch_shapes,
        compiler_params=_PARAMS,
        interpret=interpret,
    )(*call_args)
  ddl = ddl_r if ddl_r.shape == dl.shape else ddl_r.reshape(dl.shape)
  return [r_bf, ddl]


def _bwd_intra_call(
    q, k, v, g, beta, seg_col, seg_row, dl, states, delta, x_kk, scores, d_out, r_bf, heads, precision, interpret,
    token_major=False, outer=None, state_stride=1, state_f32=True, branch_ops=None,
):  # fmt: skip
  """Split backward Pass 2 (`_PARALLEL`, both MegaCores): returns `[dq, dk, dv, dg, dbeta]`."""
  del seg_col
  beta_r = _to_row_tile(beta)
  seg_r = _to_row_tile(seg_row)
  dl_r = _to_row_tile(dl)
  bh, n, c, dk, dv = _dims(q, v, beta_r, heads, token_major)
  per, seg = _specs(n, heads, reverse=False)
  tok = _tok_spec(n, c, heads, reverse=False) if token_major else (lambda d: per(c, d))
  shp = lambda t: jax.ShapeDtypeStruct(t.shape, t.dtype)
  st_per, _ = _specs(n, heads, reverse=False, chunk_map=lambda ci: ci // state_stride)
  extra_specs, extra_args, extra_scratch = [], [], []
  use_branch = branch_ops is not None
  if state_stride == 2:
    if use_branch:
      raise ValueError("Branched KDA requires state_stride in (0, 1), got state_stride=2.")
    pick = lambda ci: 2 * (ci // 2)
    p_per, p_seg = _specs(n, heads, reverse=False, chunk_map=pick)
    p_tok = _tok_spec(n, c, heads, reverse=False, chunk_map=pick) if token_major else (lambda d: p_per(c, d))
    extra_specs = [p_tok(dk), p_tok(dk), p_seg(1, c), p_per(1, dk), p_per(c, dv)]
    extra_args = [k, g, seg_r, dl_r, delta]
    extra_scratch = [pltpu.VMEM((dk, dv), jnp.float32)] + [pltpu.VMEM((c, dk), jnp.float32)] * bool(token_major)
  elif state_stride != 1:
    raise ValueError(f"state_stride must be 1 or 2 in the bwd kernel, got {state_stride}")
  in_specs = [
      tok(dk),
      tok(dk),
      tok(dv),
      tok(dk),
      per(1, c),
      seg(1, c),
      st_per(dk, dv),
      per(c, dv),
      per(c, c),
      per(c, c),
      tok(dv),
      per(dk, dv),
  ] + extra_specs
  out_specs = [tok(dk), tok(dk), tok(dv), tok(dk), per(1, c)]
  out_shape = [shp(q), shp(k), shp(v), shp(g), shp(beta_r)]
  scratch_shapes = (
      [pltpu.VMEM((c, c), jnp.float32), pltpu.VMEM((c, c), jnp.float32)]
      + [pltpu.VMEM((c, dk), jnp.float32) for _ in range(5 + bool(token_major) + bool(outer))]
      + extra_scratch
  )
  kernel = functools.partial(
      _bwd_intra_kernel,
      precision=precision,
      cumsum=token_major,
      outer=outer,
      state_stride=state_stride,
      state_f32=state_f32,
      has_branch_ops=use_branch,
      heads=heads,
  )
  call_args = (q, k, v, g, beta_r, seg_r, states, delta, x_kk, scores, d_out, r_bf, *extra_args)
  if use_branch:
    dq, dk_out, dv_out, dg, dbeta_r = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(bh, n),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=_PARALLEL,
        interpret=interpret,
    )(branch_ops.astype(jnp.int32), *call_args)
  else:
    dq, dk_out, dv_out, dg, dbeta_r = pl.pallas_call(
        kernel,
        grid=(bh, n),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch_shapes,
        compiler_params=_PARALLEL,
        interpret=interpret,
    )(*call_args)
  dbeta = dbeta_r if dbeta_r.shape == beta.shape else dbeta_r.reshape(beta.shape)
  return [dq, dk_out, dv_out, dg, dbeta]


def _bwd_call(
    q, k, v, g, beta, seg_col, seg_row, dl, states, delta, x_kk, scores, d_out, heads, precision, interpret,
    token_major=False, outer=None, state_stride=1, state_f32=True, branch_ops=None, split_bh1=True,
):  # fmt: skip
  """The backward kernel; `states` holds every chunk's state (`state_stride` 1) or every other one's (2).

  When `bh == 1` (`split_bh1=True`), splits into Pass 1 (`_bwd_r_call`, sequential reverse R-recurrence
  producing bf16 `r_bf` and f32 `ddl`) and Pass 2 (`_bwd_intra_call`, `_PARALLEL` across both MegaCores),
  bit-identical to the single-kernel path.
  """
  del seg_col
  beta_r = _to_row_tile(beta)
  seg_r = _to_row_tile(seg_row)
  dl_r = _to_row_tile(dl)
  bh, n, c, dk, dv = _dims(q, v, beta_r, heads, token_major)
  if bh == 1 and split_bh1:
    r_bf, ddl_r = _bwd_r_call(
        q, k, v, g, beta_r, seg_r, dl_r, states, delta, x_kk, scores, d_out, heads, interpret,
        token_major=token_major, state_stride=state_stride, state_f32=state_f32, branch_ops=branch_ops,
    )  # fmt: skip
    dq, dk_out, dv_out, dg, dbeta_r = _bwd_intra_call(
        q, k, v, g, beta_r, seg_r, seg_r, dl_r, states, delta, x_kk, scores, d_out, r_bf, heads, precision, interpret,
        token_major=token_major, outer=outer, state_stride=state_stride, state_f32=state_f32, branch_ops=branch_ops,
    )  # fmt: skip
    dbeta = dbeta_r if dbeta_r.shape == beta.shape else dbeta_r.reshape(beta.shape)
    ddl = ddl_r if ddl_r.shape == dl.shape else ddl_r.reshape(dl.shape)
    return [dq, dk_out, dv_out, dg, dbeta, ddl]
  per, seg = _specs(n, heads, reverse=True)
  tok = _tok_spec(n, c, heads, reverse=True) if token_major else (lambda d: per(c, d))
  shp = lambda t: jax.ShapeDtypeStruct(t.shape, t.dtype)
  st_per, _ = _specs(n, heads, reverse=True, chunk_map=lambda ci: ci // state_stride)
  extra_specs, extra_args, extra_scratch = [], [], []
  use_branch = branch_ops is not None
  if state_stride == 2:
    if use_branch:
      raise ValueError("Branched KDA requires state_stride in (0, 1), got state_stride=2.")
    # Chunk 2 * (c // 2): the previous chunk for odd c, and for even c the chunk the previous grid step already
    # fetched (an unchanged block index is not copied again).
    pick = lambda ci: 2 * (ci // 2)
    p_per, p_seg = _specs(n, heads, reverse=True, chunk_map=pick)
    p_tok = _tok_spec(n, c, heads, reverse=True, chunk_map=pick) if token_major else (lambda d: p_per(c, d))
    extra_specs = [p_tok(dk), p_tok(dk), p_seg(1, c), p_per(1, dk), p_per(c, dv)]
    extra_args = [k, g, seg_r, dl_r, delta]
    extra_scratch = [pltpu.VMEM((dk, dv), jnp.float32)] + [pltpu.VMEM((c, dk), jnp.float32)] * bool(token_major)
  elif state_stride != 1:
    raise ValueError(f"state_stride must be 1 or 2 in the bwd kernel, got {state_stride}")
  if use_branch:
    extra_scratch = extra_scratch + [pltpu.VMEM((dk, dv), jnp.float32)]
  in_specs = [
      tok(dk),
      tok(dk),
      tok(dv),
      tok(dk),
      per(1, c),
      seg(1, c),
      per(1, dk),
      st_per(dk, dv),
      per(c, dv),
      per(c, c),
      per(c, c),
      tok(dv),
  ] + extra_specs
  out_specs = [tok(dk), tok(dk), tok(dv), tok(dk), per(1, c), per(1, dk)]
  out_shape = [shp(q), shp(k), shp(v), shp(g), shp(beta_r), shp(dl_r)]
  scratch_shapes = (
      [pltpu.VMEM((dk, dv), jnp.float32), pltpu.VMEM((c, c), jnp.float32), pltpu.VMEM((c, c), jnp.float32)]
      + [pltpu.VMEM((c, dk), jnp.float32) for _ in range(5 + bool(token_major) + bool(outer))]
      + extra_scratch
  )
  kernel = functools.partial(
      _bwd_kernel,
      precision=precision,
      cumsum=token_major,
      outer=outer,
      state_stride=state_stride,
      state_f32=state_f32,
      has_branch_ops=use_branch,
      heads=heads,
  )
  call_args = (q, k, v, g, beta_r, seg_r, dl_r, states, delta, x_kk, scores, d_out, *extra_args)
  if use_branch:
    dq, dk_out, dv_out, dg, dbeta_r, ddl_r = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(bh, n),
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        compiler_params=_PARAMS,
        interpret=interpret,
    )(branch_ops.astype(jnp.int32), *call_args)
  else:
    dq, dk_out, dv_out, dg, dbeta_r, ddl_r = pl.pallas_call(
        kernel,
        grid=(bh, n),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=scratch_shapes,
        compiler_params=_PARAMS,
        interpret=interpret,
    )(*call_args)
  dbeta = dbeta_r if dbeta_r.shape == beta.shape else dbeta_r.reshape(beta.shape)
  ddl = ddl_r if ddl_r.shape == dl.shape else ddl_r.reshape(dl.shape)
  return [dq, dk_out, dv_out, dg, dbeta, ddl]


def _vjp_fwd(
    args, heads, precision, interpret, state_f32, outer, out_dtype, residual_name, state_stride, token_major,
    branch_ops=None,
):  # fmt: skip
  """The VJP forward shared by both layouts: run the kernel saving the residuals, and name them for remat.

  A `residual_name` ending in ':wy' names only X|kk and the scores, computed by a separate first kernel
  (`mode='wy'`); the second kernel (`mode='from_wy'`, no intra-chunk matrices or inverse) makes the output,
  delta and states, so under remat only that cheaper kernel runs again.
  """
  q, k, v, g, beta, seg_col, seg_row, dl = args
  orig_shapes = _StaticShapes((beta.shape, seg_col.shape, seg_row.shape, dl.shape))
  beta_r = _to_row_tile(beta)
  seg_r = _to_row_tile(seg_row)
  dl_r = _to_row_tile(dl)
  if residual_name and residual_name.endswith(":wy"):
    x_kk, scores = (
        checkpoint_name(t, residual_name[:-3])
        for t in _fwd_call(
            q,
            k,
            v,
            g,
            beta_r,
            seg_r,
            seg_r,
            dl_r,
            heads,
            precision,
            interpret,
            mode="wy",
            state_f32=state_f32,
            token_major=token_major,
            outer=outer,
            branch_ops=branch_ops,
        )
    )
    outs = _fwd_call(
        q, k, v, g, beta_r, seg_r, seg_r, dl_r, heads, precision, interpret,
        save=True, out_dtype=out_dtype, state_stride=state_stride,
        mode="from_wy", wy=(x_kk, scores), state_f32=state_f32, token_major=token_major, outer=outer,
        branch_ops=branch_ops,
    )  # fmt: skip
    out, rest = outs[0], list(outs[1:])
    states = rest.pop(0) if state_stride else None
    return out, (q, k, v, g, beta_r, seg_r, dl_r, orig_shapes, branch_ops, states, rest[0], x_kk, scores)
  outs = _fwd_call(
      q,
      k,
      v,
      g,
      beta_r,
      seg_r,
      seg_r,
      dl_r,
      heads,
      precision,
      interpret,
      save=True,
      out_dtype=out_dtype,
      state_stride=state_stride,
      state_f32=state_f32,
      token_major=token_major,
      outer=outer,
      branch_ops=branch_ops,
  )
  out, rest = outs[0], list(outs[1:])
  states = rest.pop(0) if state_stride else None
  delta, x_kk, scores = rest
  if residual_name:
    out, delta, x_kk, scores = (checkpoint_name(t, residual_name) for t in (out, delta, x_kk, scores))
    if states is not None:
      states = checkpoint_name(states, residual_name)
  return out, (q, k, v, g, beta_r, seg_r, dl_r, orig_shapes, branch_ops, states, delta, x_kk, scores)


def _vjp_bwd(heads, precision, interpret, state_f32, outer, state_stride, token_major, res, d_out):
  q, k, v, g, beta_r, seg_r, dl_r, orig_shapes, branch_ops, states, delta, x_kk, scores = res
  beta_shape, seg_col_shape, seg_row_shape, dl_shape = orig_shapes.shapes
  if not state_stride:
    states = _states_call(
        k, g, seg_r, dl_r, delta, heads, interpret, state_f32=state_f32, token_major=token_major, branch_ops=branch_ops
    )
    state_stride = 1
  dq, dk, dv, dg, dbeta_r, ddl_r = _bwd_call(
      q, k, v, g, beta_r, seg_r, seg_r, dl_r, states, delta, x_kk, scores, d_out, heads, precision, interpret,
      token_major=token_major, outer=outer, state_stride=state_stride, state_f32=state_f32, branch_ops=branch_ops,
  )  # fmt: skip
  dbeta = dbeta_r if dbeta_r.shape == beta_shape else dbeta_r.reshape(beta_shape)
  ddl = ddl_r if ddl_r.shape == dl_shape else ddl_r.reshape(dl_shape)
  grads = (
      dq,
      dk,
      dv,
      dg,
      dbeta,
      jnp.zeros(seg_col_shape, jax.dtypes.float0),
      jnp.zeros(seg_row_shape, jax.dtypes.float0),
      ddl,
  )
  if branch_ops is not None:
    return (*grads, jnp.zeros(branch_ops.shape, jax.dtypes.float0))
  return grads


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12, 13, 14, 15))
def kda_fused(
    q, k, v, g, beta, seg_col, seg_row, dl, heads, precision=jax.lax.Precision.HIGHEST, interpret=False, state_f32=False,
    outer_block=None, out_dtype=jnp.float32, residual_name=None, state_stride=1,
):  # fmt: skip
  """Sub-block KDA output per chunk, `[BH, N, C, dv]` (`out_dtype`), in one kernel.

  Args:
    q, k: `[BH, N, C, dk]` (q scaled, both L2-normalized), bf16 or f32 (the kernel rounds the matmul operands
      to bf16 itself).   v: `[BH, N, C, dv]`.
    g: `[BH, N, C, dk]` f32 cumulative log-decay within each chunk.   beta: `[BH, N, 1, C]` f32 (lane-aligned;
      legacy `[BH, N, C, 1]` is accepted and normalized internally).
    seg_col, seg_row: `[B, N, 1, C]` int32 segment index within each chunk (0 = the document carried in from the
      previous chunk), shared by the heads of a batch row (`seg_col` is ignored by the kernels, which derive
      column indices from `seg_row` in VMEM to avoid 128x `T(8,128)` HBM padding).
    dl: `[BH, N, 1, dk]` f32 per-channel decay over the chunk, 0 where the chunk holds a reset (legacy
      `[BH, N, dk, 1]` is accepted and normalized internally).
    heads: heads per batch row (BH = B * heads).
    precision: matmul precision of the triangular inverse and its VJP.
    interpret: run in interpret mode (CPU tests).
    state_f32: keep the chunk state in f32 between chunks (the default rounds it to bf16, gdn_state_dtype=bfloat16).
    outer_block: rows per outer block of a two-level intra-chunk factorization (None: one level of
      `_SUB_BLOCK` rows); the columns before an outer block share its first row as pivot.
    out_dtype: dtype of the output (the kernel accumulates in f32 and rounds once on the store; bf16 halves the
      output write and the cotangent read, and equals an f32 output cast to bf16 afterwards).
    residual_name: if set, `checkpoint_name` of the output and the VJP residuals (for a remat policy).
    state_stride: which chunk states the VJP forward keeps for the bwd: 1 every chunk's, 2 every other chunk's
      (the bwd kernel rebuilds the rest), 0 none (a separate kernel rebuilds them from the saved deltas).
  """
  del residual_name, state_stride
  return _fwd_call(
      q, k, v, g, beta, seg_col, seg_row, dl, heads, precision, interpret, state_f32=state_f32, outer=outer_block,
      out_dtype=out_dtype,
  )[0]  # fmt: skip


def _kda_fused_fwd(
    q, k, v, g, beta, seg_col, seg_row, dl, heads, precision, interpret, state_f32, outer_block, out_dtype,
    residual_name, state_stride,
):  # fmt: skip
  return _vjp_fwd(
      (q, k, v, g, beta, seg_col, seg_row, dl), heads, precision, interpret, state_f32, outer_block, out_dtype,
      residual_name, state_stride, token_major=False,
  )  # fmt: skip


def _kda_fused_bwd(
    heads, precision, interpret, state_f32, outer_block, out_dtype, residual_name, state_stride, res, d_out
):
  del out_dtype, residual_name
  return _vjp_bwd(heads, precision, interpret, state_f32, outer_block, state_stride, False, res, d_out)


kda_fused.defvjp(_kda_fused_fwd, _kda_fused_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12, 13, 14, 15))
def kda_fused_token_major(
    q, k, v, log_decay, beta, seg_col, seg_row, dl, heads, precision=jax.lax.Precision.HIGHEST, interpret=False,
    state_f32=False, outer_block=None, out_dtype=jnp.float32, residual_name=None, state_stride=1,
):  # fmt: skip
  """`kda_fused` reading and writing the token-major layout: no transposes and no XLA cumulative sum.

  Args:
    q, k: `[B, T, H * dk]`.   v: `[B, T, H * dv]`.
    log_decay: `[B, T, H * dk]` f32 per-step log-decay; the kernel takes its cumulative sum within each chunk.
    beta, seg_col, seg_row, dl, heads, precision, interpret, state_f32, outer_block, out_dtype, residual_name,
      state_stride: as in `kda_fused`.

  Returns:
    `[B, T, H * dv]` in `out_dtype`.
  """
  del residual_name, state_stride
  return _fwd_call(
      q, k, v, log_decay, beta, seg_col, seg_row, dl, heads, precision, interpret, state_f32=state_f32,
      token_major=True, outer=outer_block, out_dtype=out_dtype,
  )[0]  # fmt: skip


def _kda_fused_tm_fwd(
    q, k, v, log_decay, beta, seg_col, seg_row, dl, heads, precision, interpret, state_f32, outer_block, out_dtype,
    residual_name, state_stride,
):  # fmt: skip
  return _vjp_fwd(
      (q, k, v, log_decay, beta, seg_col, seg_row, dl), heads, precision, interpret, state_f32, outer_block,
      out_dtype, residual_name, state_stride, token_major=True,
  )  # fmt: skip


def _kda_fused_tm_bwd(
    heads, precision, interpret, state_f32, outer_block, out_dtype, residual_name, state_stride, res, d_out
):
  del out_dtype, residual_name
  return _vjp_bwd(heads, precision, interpret, state_f32, outer_block, state_stride, True, res, d_out)


kda_fused_token_major.defvjp(_kda_fused_tm_fwd, _kda_fused_tm_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(9, 10, 11, 12, 13, 14, 15, 16))
def kda_fused_branched(
    q, k, v, g, beta, seg_col, seg_row, dl, branch_ops, heads, precision=jax.lax.Precision.HIGHEST, interpret=False,
    state_f32=False, outer_block=None, out_dtype=jnp.float32, residual_name=None, state_stride=1,
):  # fmt: skip
  """`kda_fused` with per-chunk `branch_ops: int32[B, N]` (bit 0 = load_saved, bit 1 = save_after)."""
  del residual_name, state_stride
  return _fwd_call(
      q, k, v, g, beta, seg_col, seg_row, dl, heads, precision, interpret, state_f32=state_f32, outer=outer_block,
      out_dtype=out_dtype, branch_ops=branch_ops,
  )[0]  # fmt: skip


def _kda_fused_branched_fwd(
    q, k, v, g, beta, seg_col, seg_row, dl, branch_ops, heads, precision, interpret, state_f32, outer_block, out_dtype,
    residual_name, state_stride,
):  # fmt: skip
  return _vjp_fwd(
      (q, k, v, g, beta, seg_col, seg_row, dl), heads, precision, interpret, state_f32, outer_block, out_dtype,
      residual_name, state_stride, token_major=False, branch_ops=branch_ops,
  )  # fmt: skip


def _kda_fused_branched_bwd(
    heads, precision, interpret, state_f32, outer_block, out_dtype, residual_name, state_stride, res, d_out
):
  del out_dtype, residual_name
  return _vjp_bwd(heads, precision, interpret, state_f32, outer_block, state_stride, False, res, d_out)


kda_fused_branched.defvjp(_kda_fused_branched_fwd, _kda_fused_branched_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(9, 10, 11, 12, 13, 14, 15, 16))
def kda_fused_token_major_branched(
    q, k, v, log_decay, beta, seg_col, seg_row, dl, branch_ops, heads, precision=jax.lax.Precision.HIGHEST,
    interpret=False, state_f32=False, outer_block=None, out_dtype=jnp.float32, residual_name=None, state_stride=1,
):  # fmt: skip
  """`kda_fused_token_major` with per-chunk `branch_ops: int32[B, N]` (bit 0 = load_saved, bit 1 = save_after)."""
  del residual_name, state_stride
  return _fwd_call(
      q, k, v, log_decay, beta, seg_col, seg_row, dl, heads, precision, interpret, state_f32=state_f32,
      token_major=True, outer=outer_block, out_dtype=out_dtype, branch_ops=branch_ops,
  )[0]  # fmt: skip


def _kda_fused_tm_branched_fwd(
    q, k, v, log_decay, beta, seg_col, seg_row, dl, branch_ops, heads, precision, interpret, state_f32, outer_block,
    out_dtype, residual_name, state_stride,
):  # fmt: skip
  return _vjp_fwd(
      (q, k, v, log_decay, beta, seg_col, seg_row, dl), heads, precision, interpret, state_f32, outer_block,
      out_dtype, residual_name, state_stride, token_major=True, branch_ops=branch_ops,
  )  # fmt: skip


def _kda_fused_tm_branched_bwd(
    heads, precision, interpret, state_f32, outer_block, out_dtype, residual_name, state_stride, res, d_out
):
  del out_dtype, residual_name
  return _vjp_bwd(heads, precision, interpret, state_f32, outer_block, state_stride, True, res, d_out)


kda_fused_token_major_branched.defvjp(_kda_fused_tm_branched_fwd, _kda_fused_tm_branched_bwd)
