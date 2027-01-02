# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fast TPU Pallas chunk-DMA gather/scatter kernels for v8 branched KDA.

In OLMo-3.5 v8 branched KDA (`build_kda_branch_plan_np`), the chunk-aligned sequence of length
`T_kda = N_kda * C` (`C = 128`) never reorders tokens: every 128-token chunk `c` is a single
contiguous slice `[src_start[b, c], src_start[b, c] + valid_len[b, c])` of the original sequence
`[0, T)`, with `src_start[b, c]` monotonically non-decreasing across valid chunks, and trailing
positions `[valid_len[b, c], C)` filled with zeros.

Generic XLA `gather` / backward `scatter-add` over `262K-327K` rows executes at ~16 GB/s on TPU v4
(~3.6 s/step across 35 KDA layers). These kernels replace both with:
  - Fused zero-concat 4-stream (`q, k, v, log_decay`) wide-tile HBM DMA + `pltpu.roll` (`kda_branch_gather_4`)
  - Double-buffered async HBM DMA scatter adjoints (`_scatter_4_pallas_impl`, `_scatter_pallas_impl`)
  - VMEM-resident 1D Pallas chunk-DMA gather/scatter for `beta` (`kda_branch_gather_1d`)
with exact mutual-adjoint `@jax.custom_vjp` rules so backward never emits a `scatter-add`.
"""

import functools
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

_CHUNK = 128
_COL_TILE = 128
_MAX_FUSED_STREAM_DIM = 256


def _is_tpu_context() -> bool:
  if jax.default_backend() == "tpu":
    return True
  mesh = jax.sharding.get_abstract_mesh()
  if mesh is not None and getattr(mesh, "abstract_device", None) is not None:
    return getattr(mesh.abstract_device, "platform", None) == "tpu"
  return False


def _can_use_tpu_pallas(x: jax.Array, chunk_src_start: jax.Array, gather_idx: jax.Array, interpret: bool) -> bool:
  t, d = x.shape[1], x.shape[2]
  if t % _CHUNK != 0 or d % _COL_TILE != 0:
    return False
  if gather_idx.shape[1] != chunk_src_start.shape[1] * _CHUNK:
    return False
  if x.dtype not in (jnp.bfloat16, jnp.float32):
    return False
  return True if interpret else _is_tpu_context()


def _can_use_tpu_pallas_4(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    ld: jax.Array,
    chunk_src_start: jax.Array,
    gather_idx: jax.Array,
    interpret: bool,
) -> bool:
  t = q.shape[1]
  if t % _CHUNK != 0 or gather_idx.shape[1] != chunk_src_start.shape[1] * _CHUNK:
    return False
  for arr in (q, k, v, ld):
    if arr.shape[1] != t or arr.shape[2] % _COL_TILE != 0 or arr.shape[2] > _MAX_FUSED_STREAM_DIM:
      return False
    if arr.dtype not in (jnp.bfloat16, jnp.float32):
      return False
  return True if interpret else _is_tpu_context()


def _can_use_tpu_pallas_1d(beta: jax.Array, chunk_src_start: jax.Array, gather_idx: jax.Array, interpret: bool) -> bool:
  if beta.ndim != 3 or beta.shape[2] != 1:
    return False
  t = beta.shape[1]
  n_kda = chunk_src_start.shape[1]
  if t % (_CHUNK * 8) != 0 or n_kda % 8 != 0 or gather_idx.shape[1] != n_kda * _CHUNK:
    return False
  # Keep VMEM footprint small (1 MB at 262K); guard huge sequences.
  if (t // _CHUNK) > 4096 or n_kda > 4096:
    return False
  if beta.dtype not in (jnp.bfloat16, jnp.float32):
    return False
  return True if interpret else _is_tpu_context()


def _gather_pallas_impl(
    x: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
  """Pallas TensorCore DMA gather: `x[B, T, D] -> y[B, N_kda * 128, D]`."""
  bsz, seq_len, dim = x.shape
  n_t = seq_len // _CHUNK
  n_kda = chunk_src_start.shape[1]
  col_tile = dim if dim <= 512 else 256 if dim % 256 == 0 else _COL_TILE
  n_col = dim // col_tile
  dtype = x.dtype

  def _kernel(src_start_ref, valid_len_ref, blk0_ref, blk1_ref, out_ref):
    b = pl.program_id(0)
    c = pl.program_id(2)
    vlen = valid_len_ref[b, c]

    @pl.when(vlen <= 0)
    def _zero():
      out_ref[0] = jnp.zeros((_CHUNK, col_tile), dtype=dtype)

    @pl.when(vlen > 0)
    def _active():
      s = src_start_ref[b, c]
      r = lax.rem(s, _CHUNK)
      shift = jnp.where(r == 0, jnp.int32(0), jnp.int32(2 * _CHUNK) - r)
      cat = jnp.concatenate([blk0_ref[0], blk1_ref[0]], axis=0)
      rolled = pltpu.roll(cat.astype(jnp.float32), shift, axis=0)
      out = rolled[:_CHUNK, :]
      row_idx = lax.broadcasted_iota(jnp.int32, (_CHUNK, col_tile), 0)
      out = jnp.where(row_idx < vlen, out, jnp.zeros_like(out))
      out_ref[0] = out.astype(dtype)

  def _b0_map(b, d, c, src_start_ref, _valid_len_ref):
    return (b, jnp.minimum(lax.div(src_start_ref[b, c], _CHUNK), n_t - 1), d)

  def _b1_map(b, d, c, src_start_ref, _valid_len_ref):
    b0 = jnp.minimum(lax.div(src_start_ref[b, c], _CHUNK), n_t - 1)
    return (b, jnp.minimum(b0 + 1, n_t - 1), d)

  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct((bsz, n_kda * _CHUNK, dim), dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(bsz, n_col, n_kda),
          in_specs=[
              pl.BlockSpec((1, _CHUNK, col_tile), _b0_map),
              pl.BlockSpec((1, _CHUNK, col_tile), _b1_map),
          ],
          out_specs=pl.BlockSpec((1, _CHUNK, col_tile), lambda b, d, c, *_: (b, c, d)),
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "parallel")),
      interpret=interpret,
  )(chunk_src_start.astype(jnp.int32), chunk_valid_len.astype(jnp.int32), x, x)


def _scatter_pallas_impl(
    y: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    *,
    seq_len: int,
    interpret: bool = False,
) -> jax.Array:
  """Double-buffered async Pallas DMA scatter (exact adjoint of gather): `y[B, N_kda*128, D] -> x[B, T, D]`."""
  bsz, t_kda, dim = y.shape
  n_t = seq_len // _CHUNK
  n_kda = t_kda // _CHUNK
  if bsz == 1 and dim >= 2 * _COL_TILE:
    col_tile = 256 if (dim >= 512 and dim % 256 == 0) else _COL_TILE
  else:
    col_tile = dim if dim <= 512 else 256 if dim % 256 == 0 else _COL_TILE
  n_col = dim // col_tile
  dtype = y.dtype

  def _kernel(
      src_start_ref,
      valid_len_ref,
      y_ref,
      out_hbm_ref,
      vbuf0_ref,
      vbuf1_ref,
      vflush_ref,
      cur_blk_ref,
      inflight_blk_ref,
      sem_ref,
  ):
    b = pl.program_id(0)
    d = pl.program_id(1)
    c = pl.program_id(2)
    zeros = jnp.zeros((_CHUNK, col_tile), dtype=dtype)

    @pl.when(c == 0)
    def _init():
      vbuf0_ref[...] = zeros
      vbuf1_ref[...] = zeros
      cur_blk_ref[0] = jnp.int32(0)
      inflight_blk_ref[0] = jnp.int32(-1)

    def _wait_inflight():
      iblk = inflight_blk_ref[0]

      @pl.when(iblk >= 0)
      def _do_wait():
        pltpu.make_async_copy(
            vflush_ref,
            out_hbm_ref.at[b, pl.ds(iblk * _CHUNK, _CHUNK), pl.ds(d * col_tile, col_tile)],
            sem_ref,
        ).wait()
        inflight_blk_ref[0] = jnp.int32(-1)

    def _flush_one(blk_idx):
      _wait_inflight()
      vflush_ref[...] = vbuf0_ref[...]
      vbuf0_ref[...] = vbuf1_ref[...]
      vbuf1_ref[...] = zeros
      pltpu.make_async_copy(
          vflush_ref,
          out_hbm_ref.at[b, pl.ds(blk_idx * _CHUNK, _CHUNK), pl.ds(d * col_tile, col_tile)],
          sem_ref,
      ).start()
      inflight_blk_ref[0] = blk_idx

    vlen = valid_len_ref[b, c]

    @pl.when(vlen > 0)
    def _accum():
      s = src_start_ref[b, c]
      b0 = lax.div(s, _CHUNK)
      r = lax.rem(s, _CHUNK)

      def _cond(cur):
        return (cur < b0) & (cur < n_t)

      def _body(cur):
        _flush_one(cur)
        return cur + 1

      cur_blk_ref[0] = lax.while_loop(_cond, _body, cur_blk_ref[0])

      row_idx = lax.broadcasted_iota(jnp.int32, (_CHUNK, col_tile), 0)
      yc = jnp.where(row_idx < vlen, y_ref[0], zeros)
      z = jnp.concatenate([yc, zeros], axis=0)
      rolled = pltpu.roll(z.astype(jnp.float32), r, axis=0).astype(dtype)
      vbuf0_ref[...] = vbuf0_ref[...] + rolled[:_CHUNK, :]
      vbuf1_ref[...] = vbuf1_ref[...] + rolled[_CHUNK:, :]

    @pl.when(c == n_kda - 1)
    def _finalize():
      def _cond(cur):
        return cur < n_t

      def _body(cur):
        _flush_one(cur)
        return cur + 1

      cur_blk_ref[0] = lax.while_loop(_cond, _body, cur_blk_ref[0])
      _wait_inflight()

  return pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct((bsz, seq_len, dim), dtype),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(bsz, n_col, n_kda),
          in_specs=[pl.BlockSpec((1, _CHUNK, col_tile), lambda b, d, c, *_: (b, c, d))],
          out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
          scratch_shapes=[
              pltpu.VMEM((_CHUNK, col_tile), dtype),
              pltpu.VMEM((_CHUNK, col_tile), dtype),
              pltpu.VMEM((_CHUNK, col_tile), dtype),
              pltpu.SMEM((1,), jnp.int32),
              pltpu.SMEM((1,), jnp.int32),
              pltpu.SemaphoreType.DMA,
          ],
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
      interpret=interpret,
  )(chunk_src_start.astype(jnp.int32), chunk_valid_len.astype(jnp.int32), y)


def _gather_4_pallas_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    ld: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Fused zero-concat 4-stream Pallas DMA gather for `(q, k, v, log_decay)`."""
  bsz, seq_len, dq = q.shape
  dv = v.shape[2]
  n_t = seq_len // _CHUNK
  n_kda = chunk_src_start.shape[1]
  dtypes = (q.dtype, k.dtype, v.dtype, ld.dtype)
  dims = (dq, dq, dv, dq)

  def _kernel(
      src_start_ref,
      valid_len_ref,
      q0_ref, q1_ref,
      k0_ref, k1_ref,
      v0_ref, v1_ref,
      ld0_ref, ld1_ref,
      oq_ref, ok_ref, ov_ref, old_ref,
  ):
    b = pl.program_id(0)
    c = pl.program_id(1)
    vlen = valid_len_ref[b, c]

    @pl.when(vlen <= 0)
    def _zero():
      oq_ref[0] = jnp.zeros((_CHUNK, dims[0]), dtype=dtypes[0])
      ok_ref[0] = jnp.zeros((_CHUNK, dims[1]), dtype=dtypes[1])
      ov_ref[0] = jnp.zeros((_CHUNK, dims[2]), dtype=dtypes[2])
      old_ref[0] = jnp.zeros((_CHUNK, dims[3]), dtype=dtypes[3])

    @pl.when(vlen > 0)
    def _active():
      s = src_start_ref[b, c]
      r = lax.rem(s, _CHUNK)
      shift = jnp.where(r == 0, jnp.int32(0), jnp.int32(2 * _CHUNK) - r)

      def _roll_one(b0_r, b1_r, out_r, d_stream, dt):
        cat = jnp.concatenate([b0_r[0], b1_r[0]], axis=0)
        rolled = pltpu.roll(cat.astype(jnp.float32), shift, axis=0)[:_CHUNK, :]
        row_idx = lax.broadcasted_iota(jnp.int32, (_CHUNK, d_stream), 0)
        out_r[0] = jnp.where(row_idx < vlen, rolled, jnp.zeros_like(rolled)).astype(dt)

      _roll_one(q0_ref, q1_ref, oq_ref, dims[0], dtypes[0])
      _roll_one(k0_ref, k1_ref, ok_ref, dims[1], dtypes[1])
      _roll_one(v0_ref, v1_ref, ov_ref, dims[2], dtypes[2])
      _roll_one(ld0_ref, ld1_ref, old_ref, dims[3], dtypes[3])

  def _b0_map(b, c, src_start_ref, _valid_len_ref):
    return (b, jnp.minimum(lax.div(src_start_ref[b, c], _CHUNK), n_t - 1), 0)

  def _b1_map(b, c, src_start_ref, _valid_len_ref):
    b0 = jnp.minimum(lax.div(src_start_ref[b, c], _CHUNK), n_t - 1)
    return (b, jnp.minimum(b0 + 1, n_t - 1), 0)

  def _out_map(b, c, *_):
    return (b, c, 0)

  return pl.pallas_call(
      _kernel,
      out_shape=(
          jax.ShapeDtypeStruct((bsz, n_kda * _CHUNK, dims[0]), dtypes[0]),
          jax.ShapeDtypeStruct((bsz, n_kda * _CHUNK, dims[1]), dtypes[1]),
          jax.ShapeDtypeStruct((bsz, n_kda * _CHUNK, dims[2]), dtypes[2]),
          jax.ShapeDtypeStruct((bsz, n_kda * _CHUNK, dims[3]), dtypes[3]),
      ),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(bsz, n_kda),
          in_specs=[
              pl.BlockSpec((1, _CHUNK, dims[0]), _b0_map),
              pl.BlockSpec((1, _CHUNK, dims[0]), _b1_map),
              pl.BlockSpec((1, _CHUNK, dims[1]), _b0_map),
              pl.BlockSpec((1, _CHUNK, dims[1]), _b1_map),
              pl.BlockSpec((1, _CHUNK, dims[2]), _b0_map),
              pl.BlockSpec((1, _CHUNK, dims[2]), _b1_map),
              pl.BlockSpec((1, _CHUNK, dims[3]), _b0_map),
              pl.BlockSpec((1, _CHUNK, dims[3]), _b1_map),
          ],
          out_specs=(
              pl.BlockSpec((1, _CHUNK, dims[0]), _out_map),
              pl.BlockSpec((1, _CHUNK, dims[1]), _out_map),
              pl.BlockSpec((1, _CHUNK, dims[2]), _out_map),
              pl.BlockSpec((1, _CHUNK, dims[3]), _out_map),
          ),
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
      interpret=interpret,
  )(chunk_src_start.astype(jnp.int32), chunk_valid_len.astype(jnp.int32), q, q, k, k, v, v, ld, ld)


def _scatter_4_pallas_impl(
    yq: jax.Array,
    yk: jax.Array,
    yv: jax.Array,
    yld: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    *,
    seq_len: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Fused double-buffered async 4-stream Pallas DMA scatter (exact adjoint of `_gather_4_pallas_impl`).

  When `B == 1`, splits strictly disjoint output tiles across both TPU MegaCores (`dimension_semantics =
  ("parallel", "parallel", "arbitrary")`):
    - `dq >= 256` (`dq == 256`): splits columns into two disjoint `128`-col tiles (`d in {0, 1}`); when
      `dv == 256`, `v` is also column-split (`d in {0, 1}`), and when `dv == 128`, core `d == 0` exclusively
      owns `v` via HBM async copy (zero write overlap, zero wasted DMA on core `d == 1`).
    - `dq == 128`: splits by stream pair (`p == 0` exclusively owns `(q, k)`, `p == 1` exclusively owns
      `(v, ld)`), with HBM async reads skipped completely on empty chunks (`vlen == 0`).
  """
  bsz, t_kda, dq = yq.shape
  dv = yv.shape[2]
  n_t = seq_len // _CHUNK
  n_kda = t_kda // _CHUNK
  dtypes = (yq.dtype, yk.dtype, yv.dtype, yld.dtype)
  dims = (dq, dq, dv, dq)
  out_shapes = (
      jax.ShapeDtypeStruct((bsz, seq_len, dims[0]), dtypes[0]),
      jax.ShapeDtypeStruct((bsz, seq_len, dims[1]), dtypes[1]),
      jax.ShapeDtypeStruct((bsz, seq_len, dims[2]), dtypes[2]),
      jax.ShapeDtypeStruct((bsz, seq_len, dims[3]), dtypes[3]),
  )

  if bsz == 1 and dq >= 2 * _COL_TILE:
    q_tile = _COL_TILE
    n_tile = dq // q_tile
    split_v = dv == dq
    v_tile = q_tile if split_v else dv

    def _kernel_col_split(
        src_start_ref,
        valid_len_ref,
        yq_ref, yk_ref, yv_ref, yld_ref,
        oq_hbm, ok_hbm, ov_hbm, old_hbm,
        qb0, qb1, qf,
        kb0, kb1, kf,
        vb0, vb1, vf,
        ldb0, ldb1, ldf,
        cur_blk_ref,
        inflight_blk_ref,
        sem_q, sem_k, sem_v, sem_ld,
        *v_extra,
    ):
      b = pl.program_id(0)
      d = pl.program_id(1)
      c = pl.program_id(2)
      q_streams = (
          (yq_ref, oq_hbm, qb0, qb1, qf, sem_q, q_tile, dtypes[0]),
          (yk_ref, ok_hbm, kb0, kb1, kf, sem_k, q_tile, dtypes[1]),
          (yld_ref, old_hbm, ldb0, ldb1, ldf, sem_ld, q_tile, dtypes[3]),
      )
      if split_v:
        all_streams = q_streams + ((yv_ref, ov_hbm, vb0, vb1, vf, sem_v, v_tile, dtypes[2]),)
      else:
        vtmp_ref, sem_vin = v_extra
        all_streams = q_streams

      @pl.when(c == 0)
      def _init():
        for _, _, b0_r, b1_r, _, _, d_s, dt in all_streams:
          z = jnp.zeros((_CHUNK, d_s), dtype=dt)
          b0_r[...] = z
          b1_r[...] = z
        if not split_v:

          @pl.when(d == 0)
          def _init_v():
            zv = jnp.zeros((_CHUNK, v_tile), dtype=dtypes[2])
            vb0[...] = zv
            vb1[...] = zv

        cur_blk_ref[0] = jnp.int32(0)
        inflight_blk_ref[0] = jnp.int32(-1)

      def _wait_inflight():
        iblk = inflight_blk_ref[0]

        @pl.when(iblk >= 0)
        def _do_wait():
          for _, out_hbm, _, _, flush_r, sem_r, d_s, _ in all_streams:
            pltpu.make_async_copy(
                flush_r,
                out_hbm.at[b, pl.ds(iblk * _CHUNK, _CHUNK), pl.ds(d * d_s, d_s)],
                sem_r,
            ).wait()
          if not split_v:

            @pl.when(d == 0)
            def _wait_v():
              pltpu.make_async_copy(
                  vf,
                  ov_hbm.at[b, pl.ds(iblk * _CHUNK, _CHUNK), :],
                  sem_v,
              ).wait()

          inflight_blk_ref[0] = jnp.int32(-1)

      def _flush_one(blk_idx):
        _wait_inflight()
        for _, out_hbm, b0_r, b1_r, flush_r, sem_r, d_s, dt in all_streams:
          flush_r[...] = b0_r[...]
          b0_r[...] = b1_r[...]
          b1_r[...] = jnp.zeros((_CHUNK, d_s), dtype=dt)
          pltpu.make_async_copy(
              flush_r,
              out_hbm.at[b, pl.ds(blk_idx * _CHUNK, _CHUNK), pl.ds(d * d_s, d_s)],
              sem_r,
          ).start()
        if not split_v:

          @pl.when(d == 0)
          def _flush_v():
            vf[...] = vb0[...]
            vb0[...] = vb1[...]
            vb1[...] = jnp.zeros((_CHUNK, v_tile), dtype=dtypes[2])
            pltpu.make_async_copy(
                vf,
                ov_hbm.at[b, pl.ds(blk_idx * _CHUNK, _CHUNK), :],
                sem_v,
            ).start()

        inflight_blk_ref[0] = blk_idx

      vlen = valid_len_ref[b, c]

      @pl.when(vlen > 0)
      def _accum():
        if not split_v:

          @pl.when(d == 0)
          def _start_v_in():
            pltpu.make_async_copy(yv_ref.at[b, pl.ds(c * _CHUNK, _CHUNK), :], vtmp_ref, sem_vin).start()

        s = src_start_ref[b, c]
        b0 = lax.div(s, _CHUNK)
        r = lax.rem(s, _CHUNK)

        def _cond(cur):
          return (cur < b0) & (cur < n_t)

        def _body(cur):
          _flush_one(cur)
          return cur + 1

        cur_blk_ref[0] = lax.while_loop(_cond, _body, cur_blk_ref[0])

        for y_r, _, b0_r, b1_r, _, _, d_s, dt in all_streams:
          z = jnp.zeros((_CHUNK, d_s), dtype=dt)
          row_idx = lax.broadcasted_iota(jnp.int32, (_CHUNK, d_s), 0)
          yc = jnp.where(row_idx < vlen, y_r[0], z)
          rolled = pltpu.roll(jnp.concatenate([yc, z], axis=0).astype(jnp.float32), r, axis=0).astype(dt)
          b0_r[...] = b0_r[...] + rolled[:_CHUNK, :]
          b1_r[...] = b1_r[...] + rolled[_CHUNK:, :]

        if not split_v:

          @pl.when(d == 0)
          def _accum_v():
            pltpu.make_async_copy(yv_ref.at[b, pl.ds(c * _CHUNK, _CHUNK), :], vtmp_ref, sem_vin).wait()
            zv = jnp.zeros((_CHUNK, v_tile), dtype=dtypes[2])
            row_idx = lax.broadcasted_iota(jnp.int32, (_CHUNK, v_tile), 0)
            yc = jnp.where(row_idx < vlen, vtmp_ref[...], zv)
            rolled = pltpu.roll(jnp.concatenate([yc, zv], axis=0).astype(jnp.float32), r, axis=0).astype(dtypes[2])
            vb0[...] = vb0[...] + rolled[:_CHUNK, :]
            vb1[...] = vb1[...] + rolled[_CHUNK:, :]

      @pl.when(c == n_kda - 1)
      def _finalize():
        def _cond(cur):
          return cur < n_t

        def _body(cur):
          _flush_one(cur)
          return cur + 1

        cur_blk_ref[0] = lax.while_loop(_cond, _body, cur_blk_ref[0])
        _wait_inflight()

    v_in_spec = (
        pl.BlockSpec((1, _CHUNK, v_tile), lambda b, d, c, *_: (b, c, d))
        if split_v
        else pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    )
    extra_scratch = [] if split_v else [pltpu.VMEM((_CHUNK, v_tile), dtypes[2]), pltpu.SemaphoreType.DMA]
    return pl.pallas_call(
        _kernel_col_split,
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(bsz, n_tile, n_kda),
            in_specs=[
                pl.BlockSpec((1, _CHUNK, q_tile), lambda b, d, c, *_: (b, c, d)),
                pl.BlockSpec((1, _CHUNK, q_tile), lambda b, d, c, *_: (b, c, d)),
                v_in_spec,
                pl.BlockSpec((1, _CHUNK, q_tile), lambda b, d, c, *_: (b, c, d)),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ),
            scratch_shapes=[
                pltpu.VMEM((_CHUNK, q_tile), dtypes[0]),
                pltpu.VMEM((_CHUNK, q_tile), dtypes[0]),
                pltpu.VMEM((_CHUNK, q_tile), dtypes[0]),
                pltpu.VMEM((_CHUNK, q_tile), dtypes[1]),
                pltpu.VMEM((_CHUNK, q_tile), dtypes[1]),
                pltpu.VMEM((_CHUNK, q_tile), dtypes[1]),
                pltpu.VMEM((_CHUNK, v_tile), dtypes[2]),
                pltpu.VMEM((_CHUNK, v_tile), dtypes[2]),
                pltpu.VMEM((_CHUNK, v_tile), dtypes[2]),
                pltpu.VMEM((_CHUNK, q_tile), dtypes[3]),
                pltpu.VMEM((_CHUNK, q_tile), dtypes[3]),
                pltpu.VMEM((_CHUNK, q_tile), dtypes[3]),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ]
            + extra_scratch,
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=interpret,
    )(chunk_src_start.astype(jnp.int32), chunk_valid_len.astype(jnp.int32), yq, yk, yv, yld)

  if bsz == 1:
    # dq == 128: split strictly disjoint output stream pairs across both MegaCores:
    # p == 0 owns (q, k), p == 1 owns (v, ld). Inputs stay in HBM so each core only DMAs its own active chunks.
    def _kernel_pair_split(
        src_start_ref,
        valid_len_ref,
        yq_hbm, yk_hbm, yv_hbm, yld_hbm,
        oq_hbm, ok_hbm, ov_hbm, old_hbm,
        qb0, qb1, qf, qtmp,
        kb0, kb1, kf, ktmp,
        vb0, vb1, vf, vtmp,
        ldb0, ldb1, ldf, ldtmp,
        cur_blk_ref,
        inflight_blk_ref,
        sem_qin, sem_qout, sem_kin, sem_kout,
        sem_vin, sem_vout, sem_ldin, sem_ldout,
    ):
      b = pl.program_id(0)
      p = pl.program_id(1)
      c = pl.program_id(2)
      pair0 = (
          (yq_hbm, oq_hbm, qb0, qb1, qf, qtmp, sem_qin, sem_qout, dims[0], dtypes[0]),
          (yk_hbm, ok_hbm, kb0, kb1, kf, ktmp, sem_kin, sem_kout, dims[1], dtypes[1]),
      )
      pair1 = (
          (yv_hbm, ov_hbm, vb0, vb1, vf, vtmp, sem_vin, sem_vout, dims[2], dtypes[2]),
          (yld_hbm, old_hbm, ldb0, ldb1, ldf, ldtmp, sem_ldin, sem_ldout, dims[3], dtypes[3]),
      )

      def _run_pair(streams):
        @pl.when(c == 0)
        def _init():
          for _, _, b0_r, b1_r, _, _, _, _, d_s, dt in streams:
            z = jnp.zeros((_CHUNK, d_s), dtype=dt)
            b0_r[...] = z
            b1_r[...] = z
          cur_blk_ref[0] = jnp.int32(0)
          inflight_blk_ref[0] = jnp.int32(-1)

        def _wait_inflight():
          iblk = inflight_blk_ref[0]

          @pl.when(iblk >= 0)
          def _do_wait():
            for _, out_hbm, _, _, flush_r, _, _, sem_out, _, _ in streams:
              pltpu.make_async_copy(
                  flush_r,
                  out_hbm.at[b, pl.ds(iblk * _CHUNK, _CHUNK), :],
                  sem_out,
              ).wait()
            inflight_blk_ref[0] = jnp.int32(-1)

        def _flush_one(blk_idx):
          _wait_inflight()
          for _, out_hbm, b0_r, b1_r, flush_r, _, _, sem_out, d_s, dt in streams:
            flush_r[...] = b0_r[...]
            b0_r[...] = b1_r[...]
            b1_r[...] = jnp.zeros((_CHUNK, d_s), dtype=dt)
            pltpu.make_async_copy(
                flush_r,
                out_hbm.at[b, pl.ds(blk_idx * _CHUNK, _CHUNK), :],
                sem_out,
            ).start()
          inflight_blk_ref[0] = blk_idx

        vlen = valid_len_ref[b, c]

        @pl.when(vlen > 0)
        def _accum():
          for in_hbm, _, _, _, _, tmp_r, sem_in, _, _, _ in streams:
            pltpu.make_async_copy(in_hbm.at[b, pl.ds(c * _CHUNK, _CHUNK), :], tmp_r, sem_in).start()

          s = src_start_ref[b, c]
          b0 = lax.div(s, _CHUNK)
          r = lax.rem(s, _CHUNK)

          def _cond(cur):
            return (cur < b0) & (cur < n_t)

          def _body(cur):
            _flush_one(cur)
            return cur + 1

          cur_blk_ref[0] = lax.while_loop(_cond, _body, cur_blk_ref[0])

          for in_hbm, _, b0_r, b1_r, _, tmp_r, sem_in, _, d_s, dt in streams:
            pltpu.make_async_copy(in_hbm.at[b, pl.ds(c * _CHUNK, _CHUNK), :], tmp_r, sem_in).wait()
            z = jnp.zeros((_CHUNK, d_s), dtype=dt)
            row_idx = lax.broadcasted_iota(jnp.int32, (_CHUNK, d_s), 0)
            yc = jnp.where(row_idx < vlen, tmp_r[...], z)
            rolled = pltpu.roll(jnp.concatenate([yc, z], axis=0).astype(jnp.float32), r, axis=0).astype(dt)
            b0_r[...] = b0_r[...] + rolled[:_CHUNK, :]
            b1_r[...] = b1_r[...] + rolled[_CHUNK:, :]

        @pl.when(c == n_kda - 1)
        def _finalize():
          def _cond(cur):
            return cur < n_t

          def _body(cur):
            _flush_one(cur)
            return cur + 1

          cur_blk_ref[0] = lax.while_loop(_cond, _body, cur_blk_ref[0])
          _wait_inflight()

      @pl.when(p == 0)
      def _p0():
        _run_pair(pair0)

      @pl.when(p == 1)
      def _p1():
        _run_pair(pair1)

    return pl.pallas_call(
        _kernel_pair_split,
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(bsz, 2, n_kda),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ),
            scratch_shapes=[
                pltpu.VMEM((_CHUNK, dims[0]), dtypes[0]),
                pltpu.VMEM((_CHUNK, dims[0]), dtypes[0]),
                pltpu.VMEM((_CHUNK, dims[0]), dtypes[0]),
                pltpu.VMEM((_CHUNK, dims[0]), dtypes[0]),
                pltpu.VMEM((_CHUNK, dims[1]), dtypes[1]),
                pltpu.VMEM((_CHUNK, dims[1]), dtypes[1]),
                pltpu.VMEM((_CHUNK, dims[1]), dtypes[1]),
                pltpu.VMEM((_CHUNK, dims[1]), dtypes[1]),
                pltpu.VMEM((_CHUNK, dims[2]), dtypes[2]),
                pltpu.VMEM((_CHUNK, dims[2]), dtypes[2]),
                pltpu.VMEM((_CHUNK, dims[2]), dtypes[2]),
                pltpu.VMEM((_CHUNK, dims[2]), dtypes[2]),
                pltpu.VMEM((_CHUNK, dims[3]), dtypes[3]),
                pltpu.VMEM((_CHUNK, dims[3]), dtypes[3]),
                pltpu.VMEM((_CHUNK, dims[3]), dtypes[3]),
                pltpu.VMEM((_CHUNK, dims[3]), dtypes[3]),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=interpret,
    )(chunk_src_start.astype(jnp.int32), chunk_valid_len.astype(jnp.int32), yq, yk, yv, yld)

  def _kernel(
      src_start_ref,
      valid_len_ref,
      yq_ref, yk_ref, yv_ref, yld_ref,
      oq_hbm, ok_hbm, ov_hbm, old_hbm,
      qb0, qb1, qf,
      kb0, kb1, kf,
      vb0, vb1, vf,
      ldb0, ldb1, ldf,
      cur_blk_ref,
      inflight_blk_ref,
      sem_q, sem_k, sem_v, sem_ld,
  ):
    b = pl.program_id(0)
    c = pl.program_id(1)
    streams = (
        (yq_ref, oq_hbm, qb0, qb1, qf, sem_q, dims[0], dtypes[0]),
        (yk_ref, ok_hbm, kb0, kb1, kf, sem_k, dims[1], dtypes[1]),
        (yv_ref, ov_hbm, vb0, vb1, vf, sem_v, dims[2], dtypes[2]),
        (yld_ref, old_hbm, ldb0, ldb1, ldf, sem_ld, dims[3], dtypes[3]),
    )

    @pl.when(c == 0)
    def _init():
      for _, _, b0_r, b1_r, _, _, d_s, dt in streams:
        z = jnp.zeros((_CHUNK, d_s), dtype=dt)
        b0_r[...] = z
        b1_r[...] = z
      cur_blk_ref[0] = jnp.int32(0)
      inflight_blk_ref[0] = jnp.int32(-1)

    def _wait_inflight():
      iblk = inflight_blk_ref[0]

      @pl.when(iblk >= 0)
      def _do_wait():
        for _, out_hbm, _, _, flush_r, sem_r, _, _ in streams:
          pltpu.make_async_copy(
              flush_r,
              out_hbm.at[b, pl.ds(iblk * _CHUNK, _CHUNK), :],
              sem_r,
          ).wait()
        inflight_blk_ref[0] = jnp.int32(-1)

    def _flush_one(blk_idx):
      _wait_inflight()
      for _, out_hbm, b0_r, b1_r, flush_r, sem_r, d_s, dt in streams:
        flush_r[...] = b0_r[...]
        b0_r[...] = b1_r[...]
        b1_r[...] = jnp.zeros((_CHUNK, d_s), dtype=dt)
        pltpu.make_async_copy(
            flush_r,
            out_hbm.at[b, pl.ds(blk_idx * _CHUNK, _CHUNK), :],
            sem_r,
        ).start()
      inflight_blk_ref[0] = blk_idx

    vlen = valid_len_ref[b, c]

    @pl.when(vlen > 0)
    def _accum():
      s = src_start_ref[b, c]
      b0 = lax.div(s, _CHUNK)
      r = lax.rem(s, _CHUNK)

      def _cond(cur):
        return (cur < b0) & (cur < n_t)

      def _body(cur):
        _flush_one(cur)
        return cur + 1

      cur_blk_ref[0] = lax.while_loop(_cond, _body, cur_blk_ref[0])

      for y_r, _, b0_r, b1_r, _, _, d_s, dt in streams:
        z = jnp.zeros((_CHUNK, d_s), dtype=dt)
        row_idx = lax.broadcasted_iota(jnp.int32, (_CHUNK, d_s), 0)
        yc = jnp.where(row_idx < vlen, y_r[0], z)
        rolled = pltpu.roll(jnp.concatenate([yc, z], axis=0).astype(jnp.float32), r, axis=0).astype(dt)
        b0_r[...] = b0_r[...] + rolled[:_CHUNK, :]
        b1_r[...] = b1_r[...] + rolled[_CHUNK:, :]

    @pl.when(c == n_kda - 1)
    def _finalize():
      def _cond(cur):
        return cur < n_t

      def _body(cur):
        _flush_one(cur)
        return cur + 1

      cur_blk_ref[0] = lax.while_loop(_cond, _body, cur_blk_ref[0])
      _wait_inflight()

  return pl.pallas_call(
      _kernel,
      out_shape=out_shapes,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(bsz, n_kda),
          in_specs=[
              pl.BlockSpec((1, _CHUNK, dims[0]), lambda b, c, *_: (b, c, 0)),
              pl.BlockSpec((1, _CHUNK, dims[1]), lambda b, c, *_: (b, c, 0)),
              pl.BlockSpec((1, _CHUNK, dims[2]), lambda b, c, *_: (b, c, 0)),
              pl.BlockSpec((1, _CHUNK, dims[3]), lambda b, c, *_: (b, c, 0)),
          ],
          out_specs=(
              pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
              pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
              pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
              pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
          ),
          scratch_shapes=[
              pltpu.VMEM((_CHUNK, dims[0]), dtypes[0]),
              pltpu.VMEM((_CHUNK, dims[0]), dtypes[0]),
              pltpu.VMEM((_CHUNK, dims[0]), dtypes[0]),
              pltpu.VMEM((_CHUNK, dims[1]), dtypes[1]),
              pltpu.VMEM((_CHUNK, dims[1]), dtypes[1]),
              pltpu.VMEM((_CHUNK, dims[1]), dtypes[1]),
              pltpu.VMEM((_CHUNK, dims[2]), dtypes[2]),
              pltpu.VMEM((_CHUNK, dims[2]), dtypes[2]),
              pltpu.VMEM((_CHUNK, dims[2]), dtypes[2]),
              pltpu.VMEM((_CHUNK, dims[3]), dtypes[3]),
              pltpu.VMEM((_CHUNK, dims[3]), dtypes[3]),
              pltpu.VMEM((_CHUNK, dims[3]), dtypes[3]),
              pltpu.SMEM((1,), jnp.int32),
              pltpu.SMEM((1,), jnp.int32),
              pltpu.SemaphoreType.DMA,
              pltpu.SemaphoreType.DMA,
              pltpu.SemaphoreType.DMA,
              pltpu.SemaphoreType.DMA,
          ],
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
      interpret=interpret,
  )(chunk_src_start.astype(jnp.int32), chunk_valid_len.astype(jnp.int32), yq, yk, yv, yld)


def _gather_1d_pallas_impl(
    beta: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
  """VMEM-resident 1D Pallas chunk-DMA gather for `[B, T, 1] -> [B, T_kda, 1]`."""
  bsz, seq_len, _ = beta.shape
  n_t = seq_len // _CHUNK
  n_kda = chunk_src_start.shape[1]
  dtype = beta.dtype
  beta_2d = beta.reshape(bsz, n_t, _CHUNK).astype(jnp.float32)

  def _kernel(src_start_ref, valid_len_ref, beta_in_ref, beta_out_ref):
    b = pl.program_id(0)
    g = pl.program_id(1)
    lane_iota = lax.broadcasted_iota(jnp.int32, (8, _CHUNK), 1)
    row_iota = lax.broadcasted_iota(jnp.int32, (8, _CHUNK), 0)
    acc = jnp.zeros((8, _CHUNK), dtype=jnp.float32)
    for k in range(8):
      c = g * 8 + k
      s = src_start_ref[b, c]
      vlen = valid_len_ref[b, c]
      b0 = jnp.minimum(lax.div(s, _CHUNK), n_t - 1)
      b1 = jnp.minimum(b0 + 1, n_t - 1)
      r = lax.rem(s, _CHUNK)
      g0 = lax.div(b0, 8) * 8
      r0 = lax.rem(b0, 8)
      blk0 = beta_in_ref[0, pl.ds(g0, 8), :]
      vec0 = jnp.sum(jnp.where(row_iota == r0, blk0, 0.0), axis=0, keepdims=True)
      g1 = lax.div(b1, 8) * 8
      r1 = lax.rem(b1, 8)
      blk1 = beta_in_ref[0, pl.ds(g1, 8), :]
      vec1 = jnp.sum(jnp.where(row_iota == r1, blk1, 0.0), axis=0, keepdims=True)
      cat = jnp.concatenate([jnp.broadcast_to(vec0, (8, _CHUNK)), jnp.broadcast_to(vec1, (8, _CHUNK))], axis=1)
      shift = jnp.where(r == 0, jnp.int32(0), jnp.int32(2 * _CHUNK) - r)
      rolled = pltpu.roll(cat, shift, axis=1)[:, :_CHUNK]
      valid_row = jnp.where(lane_iota < vlen, rolled, 0.0)
      acc = jnp.where(row_iota == k, valid_row, acc)
    beta_out_ref[0] = acc

  out = pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct((bsz, n_kda, _CHUNK), jnp.float32),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(bsz, n_kda // 8),
          in_specs=[pl.BlockSpec((1, n_t, _CHUNK), lambda b, g, *_: (b, 0, 0))],
          out_specs=pl.BlockSpec((1, 8, _CHUNK), lambda b, g, *_: (b, g, 0)),
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
      interpret=interpret,
  )(chunk_src_start.astype(jnp.int32), chunk_valid_len.astype(jnp.int32), beta_2d)
  return out.reshape(bsz, n_kda * _CHUNK, 1).astype(dtype)


def _scatter_1d_pallas_impl(
    dy: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    *,
    seq_len: int,
    interpret: bool = False,
) -> jax.Array:
  """VMEM-resident 1D Pallas chunk-DMA scatter (exact adjoint of `_gather_1d_pallas_impl`)."""
  bsz, t_kda, _ = dy.shape
  n_t = seq_len // _CHUNK
  n_kda = t_kda // _CHUNK
  dtype = dy.dtype
  dy_2d = dy.reshape(bsz, n_kda, _CHUNK).astype(jnp.float32)

  def _kernel(src_start_ref, valid_len_ref, y_in_ref, x_out_ref):
    b = pl.program_id(0)
    zeros8 = jnp.zeros((8, _CHUNK), dtype=jnp.float32)

    def _zero_body(g, _):
      x_out_ref[0, pl.ds(g * 8, 8), :] = zeros8
      return None

    lax.fori_loop(0, n_t // 8, _zero_body, None)
    lane_iota = lax.broadcasted_iota(jnp.int32, (8, _CHUNK), 1)
    row_iota = lax.broadcasted_iota(jnp.int32, (8, _CHUNK), 0)

    def _accum_group(g, _):
      yg = y_in_ref[0, pl.ds(g * 8, 8), :]
      for k in range(8):
        c = g * 8 + k
        vlen = valid_len_ref[b, c]

        @pl.when(vlen > 0)
        def _do():
          s = src_start_ref[b, c]
          b0 = lax.div(s, _CHUNK)
          b1 = jnp.minimum(b0 + 1, n_t - 1)
          r = lax.rem(s, _CHUNK)
          vec = jnp.sum(jnp.where(row_iota == k, yg, 0.0), axis=0, keepdims=True)
          vrow = jnp.where(lane_iota < vlen, jnp.broadcast_to(vec, (8, _CHUNK)), 0.0)
          rolled = pltpu.roll(jnp.concatenate([vrow, zeros8], axis=1), r, axis=1)
          part0 = rolled[:, :_CHUNK]
          part1 = rolled[:, _CHUNK:]
          g0 = lax.div(b0, 8) * 8
          r0 = lax.rem(b0, 8)
          x_out_ref[0, pl.ds(g0, 8), :] = x_out_ref[0, pl.ds(g0, 8), :] + jnp.where(row_iota == r0, part0, 0.0)

          @pl.when(b0 + 1 < n_t)
          def _spill():
            g1 = lax.div(b1, 8) * 8
            r1 = lax.rem(b1, 8)
            x_out_ref[0, pl.ds(g1, 8), :] = x_out_ref[0, pl.ds(g1, 8), :] + jnp.where(row_iota == r1, part1, 0.0)

      return None

    lax.fori_loop(0, n_kda // 8, _accum_group, None)

  out = pl.pallas_call(
      _kernel,
      out_shape=jax.ShapeDtypeStruct((bsz, n_t, _CHUNK), jnp.float32),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          grid=(bsz,),
          in_specs=[pl.BlockSpec((1, n_kda, _CHUNK), lambda b, *_: (b, 0, 0))],
          out_specs=pl.BlockSpec((1, n_t, _CHUNK), lambda b, *_: (b, 0, 0)),
      ),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
      interpret=interpret,
  )(chunk_src_start.astype(jnp.int32), chunk_valid_len.astype(jnp.int32), dy_2d)
  return out.reshape(bsz, seq_len, 1).astype(dtype)


def _gather_fallback(x: jax.Array, gather_idx: jax.Array) -> jax.Array:
  b_idx = jnp.arange(x.shape[0])[:, None]
  x_pad = jnp.pad(x, ((0, 0), (0, 1)) + ((0, 0),) * (x.ndim - 2))
  return x_pad[b_idx, gather_idx]


def _scatter_fallback(y: jax.Array, scatter_idx: jax.Array) -> jax.Array:
  b_idx = jnp.arange(y.shape[0])[:, None]
  return y[b_idx, scatter_idx]


@functools.partial(jax.custom_vjp, nondiff_argnums=(5,))
def kda_branch_gather(
    x: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    gather_idx: jax.Array,
    scatter_idx: jax.Array,
    interpret: bool = False,
) -> jax.Array:
  """Gather `[B, T, D] -> [B, T_kda, D]` with zero-padded sentinels and scatter-free adjoint VJP."""
  if _can_use_tpu_pallas(x, chunk_src_start, gather_idx, interpret):
    return _gather_pallas_impl(x, chunk_src_start, chunk_valid_len, interpret=interpret)
  return _gather_fallback(x, gather_idx)


def _kda_branch_gather_fwd(x, chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, interpret):
  out = kda_branch_gather(x, chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, interpret)
  return out, (chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, x.shape[1])


def _kda_branch_gather_bwd(interpret, res, dy):
  chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, seq_len = res
  if _can_use_tpu_pallas(dy, chunk_src_start, gather_idx, interpret):
    dx = _scatter_pallas_impl(dy, chunk_src_start, chunk_valid_len, seq_len=seq_len, interpret=interpret)
  else:
    dx = _scatter_fallback(dy, scatter_idx)
  return (dx, None, None, None, None)


kda_branch_gather.defvjp(_kda_branch_gather_fwd, _kda_branch_gather_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(8,))
def kda_branch_gather_4(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    ld: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    gather_idx: jax.Array,
    scatter_idx: jax.Array,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Fused 4-stream gather `(q, k, v, ld)` `[B, T, d_i] -> [B, T_kda, d_i]` with scatter-free async VJP."""
  if _can_use_tpu_pallas_4(q, k, v, ld, chunk_src_start, gather_idx, interpret):
    return _gather_4_pallas_impl(q, k, v, ld, chunk_src_start, chunk_valid_len, interpret=interpret)
  return (
      _gather_fallback(q, gather_idx),
      _gather_fallback(k, gather_idx),
      _gather_fallback(v, gather_idx),
      _gather_fallback(ld, gather_idx),
  )


def _kda_branch_gather_4_fwd(q, k, v, ld, chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, interpret):
  out = kda_branch_gather_4(q, k, v, ld, chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, interpret)
  return out, (chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, q.shape[1])


def _kda_branch_gather_4_bwd(interpret, res, dys):
  chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, seq_len = res
  dyq, dyk, dyv, dyld = dys
  if _can_use_tpu_pallas_4(dyq, dyk, dyv, dyld, chunk_src_start, gather_idx, interpret):
    dxq, dxk, dxv, dxld = _scatter_4_pallas_impl(
        dyq, dyk, dyv, dyld, chunk_src_start, chunk_valid_len, seq_len=seq_len, interpret=interpret
    )
  else:
    dxq = _scatter_fallback(dyq, scatter_idx)
    dxk = _scatter_fallback(dyk, scatter_idx)
    dxv = _scatter_fallback(dyv, scatter_idx)
    dxld = _scatter_fallback(dyld, scatter_idx)
  return (dxq, dxk, dxv, dxld, None, None, None, None)


kda_branch_gather_4.defvjp(_kda_branch_gather_4_fwd, _kda_branch_gather_4_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6))
def kda_branch_scatter(
    y: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    gather_idx: jax.Array,
    scatter_idx: jax.Array,
    seq_len: int,
    interpret: bool = False,
) -> jax.Array:
  """Scatter `[B, T_kda, D] -> [B, T, D]` (exact inverse of gather) with scatter-free adjoint VJP."""
  if _can_use_tpu_pallas(y, chunk_src_start, gather_idx, interpret) and seq_len % _CHUNK == 0:
    return _scatter_pallas_impl(y, chunk_src_start, chunk_valid_len, seq_len=seq_len, interpret=interpret)
  return _scatter_fallback(y, scatter_idx)


def _kda_branch_scatter_fwd(y, chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, seq_len, interpret):
  out = kda_branch_scatter(y, chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, seq_len, interpret)
  return out, (chunk_src_start, chunk_valid_len, gather_idx, scatter_idx)


def _kda_branch_scatter_bwd(seq_len, interpret, res, dx):
  del seq_len
  chunk_src_start, chunk_valid_len, gather_idx, scatter_idx = res
  if _can_use_tpu_pallas(dx, chunk_src_start, gather_idx, interpret):
    dy = _gather_pallas_impl(dx, chunk_src_start, chunk_valid_len, interpret=interpret)
  else:
    dy = _gather_fallback(dx, gather_idx)
  return (dy, None, None, None, None)


kda_branch_scatter.defvjp(_kda_branch_scatter_fwd, _kda_branch_scatter_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(5,))
def kda_branch_gather_1d(
    beta: jax.Array,
    chunk_src_start: jax.Array,
    chunk_valid_len: jax.Array,
    gather_idx: jax.Array,
    scatter_idx: jax.Array,
    interpret: bool = False,
) -> jax.Array:
  """Fast Pallas 1D chunk-DMA gather `[B, T, h] -> [B, T_kda, h]` with scatter-free adjoint VJP."""
  if _can_use_tpu_pallas_1d(beta, chunk_src_start, gather_idx, interpret):
    return _gather_1d_pallas_impl(beta, chunk_src_start, chunk_valid_len, interpret=interpret)
  return _gather_fallback(beta, gather_idx)


def _kda_branch_gather_1d_fwd(beta, chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, interpret):
  out = kda_branch_gather_1d(beta, chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, interpret)
  return out, (chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, beta.shape[1])


def _kda_branch_gather_1d_bwd(interpret, res, dy):
  chunk_src_start, chunk_valid_len, gather_idx, scatter_idx, seq_len = res
  if _can_use_tpu_pallas_1d(dy, chunk_src_start, gather_idx, interpret):
    dx = _scatter_1d_pallas_impl(dy, chunk_src_start, chunk_valid_len, seq_len=seq_len, interpret=interpret)
  else:
    dx = _scatter_fallback(dy, scatter_idx)
  return (dx, None, None, None, None)


kda_branch_gather_1d.defvjp(_kda_branch_gather_1d_fwd, _kda_branch_gather_1d_bwd)


@jax.custom_vjp
def kda_bijective_gather(x: jax.Array, gather_idx: jax.Array, scatter_idx: jax.Array) -> jax.Array:
  """Generic scatter-free bijective gather `[B, T, ...] -> [B, T_kda, ...]`."""
  return _gather_fallback(x, gather_idx)


def _kda_bijective_gather_fwd(x, gather_idx, scatter_idx):
  return _gather_fallback(x, gather_idx), (scatter_idx,)


def _kda_bijective_gather_bwd(res, dy):
  (scatter_idx,) = res
  return (_scatter_fallback(dy, scatter_idx), None, None)


kda_bijective_gather.defvjp(_kda_bijective_gather_fwd, _kda_bijective_gather_bwd)
