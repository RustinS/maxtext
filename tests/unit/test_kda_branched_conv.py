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

"""Unit tests and TPU v4 Mosaic audit for `kda_branched_conv_silu_l2norm`."""

from __future__ import annotations

import base64
import json
import re
import unittest

import jax
from jax._src.interpreters import mlir as jmlir
from jax._src.lib.mlir import ir
from jax.experimental.mosaic.dialects import tpu as tpu_dialect
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh
import numpy as np

from maxtext.input_pipeline import olmo_mm_data_processing as mm
from maxtext.kernels.kda import branched_conv as bc
from maxtext.models import olmoe3

_DTYPE_BYTES = {"f32": 4, "bf16": 2, "f16": 2, "i32": 4, "i16": 2, "i8": 1, "i1": 1}

_INTERPRET_2CORE = pltpu.InterpretParams(
    num_cores_or_threads=2,
    detect_races=True,
    on_race="raise",
    out_of_bounds_reads="raise",
    uninitialized_memory="nan",
)


def _olmoe3_ref(
    x: jax.Array,
    conv_w: jax.Array,
    conv_linear_mask: jax.Array,
    jump_dst: jax.Array | None,
    jump_src: jax.Array | None,
    jump_tap: jax.Array | None,
    jump_valid: jax.Array | None = None,
    *,
    l2_norm: bool,
    head_dim: int | None = None,
    q_scale: float | None = None,
    eps: float = 1e-6,
    output_dtype: jnp.dtype = jnp.float32,
):
  """Exact `f32` reference built directly on `olmoe3.sparse_branched_causal_depthwise_conv` + `_l2_normalize`."""
  bsz, seq_len, _ = x.shape
  if jump_dst is None or jump_dst.shape[1] == 0:
    j_dst = jnp.full((bsz, 1), seq_len, dtype=jnp.int32)
    j_src = jnp.full((bsz, 1), seq_len, dtype=jnp.int32)
    j_tap = jnp.zeros((bsz, 1), dtype=jnp.int32)
  else:
    if jump_valid is not None:
      v = (
          jump_valid.astype(jnp.bool_)
          & (jump_dst >= 0)
          & (jump_dst < seq_len)
          & (jump_src >= 0)
          & (jump_src < seq_len)
          & (jump_tap >= 0)
          & (jump_tap < conv_w.shape[-1])
      )
      j_dst = jnp.where(v, jump_dst, jnp.int32(seq_len))
      j_src = jnp.where(v, jump_src, jnp.int32(seq_len))
      j_tap = jnp.where(v, jump_tap, jnp.int32(0))
    else:
      v = (
          (jump_dst >= 0)
          & (jump_dst < seq_len)
          & (jump_src >= 0)
          & (jump_src < seq_len)
          & (jump_tap >= 0)
          & (jump_tap < conv_w.shape[-1])
      )
      j_dst = jnp.where(v, jump_dst, jnp.int32(seq_len))
      j_src = jnp.where(v, jump_src, jnp.int32(seq_len))
      j_tap = jnp.where(v, jump_tap, jnp.int32(0))

  y = olmoe3.sparse_branched_causal_depthwise_conv(
      x.astype(jnp.float32),
      conv_w.astype(jnp.float32),
      conv_linear_mask,
      j_dst,
      j_src,
      j_tap,
  )
  if not l2_norm:
    return y.astype(output_dtype)

  half_c = y.shape[-1] // 2
  hd = half_c if head_dim is None else int(head_dim)
  qs = float(hd) ** -0.5 if q_scale is None else float(q_scale)
  yq = y[..., :half_c].reshape(bsz, seq_len, half_c // hd, hd)
  yk = y[..., half_c:].reshape(bsz, seq_len, half_c // hd, hd)
  q = (olmoe3._l2_normalize(yq, eps=eps) * jnp.float32(qs)).reshape(bsz, seq_len, half_c).astype(output_dtype)  # pylint: disable=protected-access
  k = olmoe3._l2_normalize(yk, eps=eps).reshape(bsz, seq_len, half_c).astype(output_dtype)  # pylint: disable=protected-access
  return q, k


def _run_fwd_bwd_compare(
    tc: unittest.TestCase,
    x: jax.Array,
    w: jax.Array,
    mask: jax.Array,
    jump_dst: jax.Array | None,
    jump_src: jax.Array | None,
    jump_tap: jax.Array | None,
    jump_valid: jax.Array | None = None,
    *,
    l2_norm: bool,
    head_dim: int | None = None,
    q_scale: float | None = None,
    eps: float = 1e-6,
    output_dtype: jnp.dtype = jnp.float32,
    block_t: int | None = None,
    jump_plan: bc.ConvJumpPlan | None = None,
    use_remat: bool = False,
    seed: int = 123,
    label: str = "",
):
  """Compare forward + backward (`dx`, `d_conv_w`) vs `olmoe3` reference under 2-core race-checked interpret."""
  rng = np.random.default_rng(seed)
  bsz, seq_len, dim = x.shape
  if l2_norm:
    dq = jnp.asarray(rng.normal(size=(bsz, seq_len, dim // 2)).astype(np.float32) * 0.3, output_dtype)
    dk = jnp.asarray(rng.normal(size=(bsz, seq_len, dim // 2)).astype(np.float32) * 0.3, output_dtype)
  else:
    dy = jnp.asarray(rng.normal(size=(bsz, seq_len, dim)).astype(np.float32) * 0.3, output_dtype)

  def _ref_loss(x_, w_):
    out = _olmoe3_ref(
        x_, w_, mask, jump_dst, jump_src, jump_tap, jump_valid,
        l2_norm=l2_norm, head_dim=head_dim, q_scale=q_scale, eps=eps, output_dtype=output_dtype,
    )
    if l2_norm:
      return jnp.sum((out[0] * dq).astype(jnp.float32)) + jnp.sum((out[1] * dk).astype(jnp.float32)), out
    return jnp.sum((out * dy).astype(jnp.float32)), out

  def _pal_core(x_, w_):
    return bc.kda_branched_conv_silu_l2norm(
        x_, w_, mask,
        None if jump_plan is not None else jump_dst,
        None if jump_plan is not None else jump_src,
        None if jump_plan is not None else jump_tap,
        None if jump_plan is not None else jump_valid,
        l2_norm=l2_norm,
        head_dim=head_dim,
        q_scale=q_scale,
        eps=eps,
        output_dtype=output_dtype,
        block_t=block_t,
        jump_plan=jump_plan,
        interpret=_INTERPRET_2CORE,
    )

  pal_fn = jax.remat(_pal_core) if use_remat else _pal_core

  def _pal_loss(x_, w_):
    out = pal_fn(x_, w_)
    if l2_norm:
      return jnp.sum((out[0] * dq).astype(jnp.float32)) + jnp.sum((out[1] * dk).astype(jnp.float32)), out
    return jnp.sum((out * dy).astype(jnp.float32)), out

  (_, out_ref), (dx_ref, dw_ref) = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1), has_aux=True))(x, w)
  (_, out_pal), (dx_pal, dw_pal) = jax.jit(jax.value_and_grad(_pal_loss, argnums=(0, 1), has_aux=True))(x, w)

  # All outputs and gradients must be finite and match exact dtypes.
  outs_pal = out_pal if l2_norm else (out_pal,)
  outs_ref = out_ref if l2_norm else (out_ref,)
  for a, b in zip(outs_pal, outs_ref):
    tc.assertEqual(a.dtype, b.dtype, label)
    tc.assertTrue(np.all(np.isfinite(np.asarray(a))), f"Non-finite fwd output: {label}")
  tc.assertEqual(dx_pal.dtype, x.dtype, label)
  tc.assertEqual(dw_pal.dtype, w.dtype, label)
  tc.assertTrue(np.all(np.isfinite(np.asarray(dx_pal))), f"Non-finite dx: {label}")
  tc.assertTrue(np.all(np.isfinite(np.asarray(dw_pal))), f"Non-finite dw: {label}")

  # Exact tolerances: f32 path matches to ~1e-6 (scaled by tensor magnitude for catastrophic-cancellation
  # sums like x==0 where rsqrt(1e-6)=1000 yields ~100-magnitude terms); bf16 differs by <= 1 bf16 ULP.
  dx_scale = max(1.0, float(np.max(np.abs(np.asarray(dx_ref, dtype=np.float32)))))
  dw_scale = max(1.0, float(np.max(np.abs(np.asarray(dw_ref, dtype=np.float32)))))
  out_atol, out_rtol = (1e-6, 1e-5) if output_dtype == jnp.float32 else (2e-2, 2e-2)
  dx_atol, dx_rtol = (2e-6 * dx_scale, 2e-5) if x.dtype == jnp.float32 else (2e-2, 2e-2)
  dw_atol, dw_rtol = (2e-5 * dw_scale, 2e-5) if w.dtype == jnp.float32 else (5e-2, 2e-2)

  for idx, (a, b) in enumerate(zip(outs_pal, outs_ref)):
    np.testing.assert_allclose(
        np.asarray(a, dtype=np.float32),
        np.asarray(b, dtype=np.float32),
        atol=out_atol,
        rtol=out_rtol,
        err_msg=f"fwd out[{idx}] mismatch: {label}",
    )
  np.testing.assert_allclose(
      np.asarray(dx_pal, dtype=np.float32),
      np.asarray(dx_ref, dtype=np.float32),
      atol=dx_atol,
      rtol=dx_rtol,
      err_msg=f"dx mismatch: {label}",
  )
  np.testing.assert_allclose(
      np.asarray(dw_pal, dtype=np.float32),
      np.asarray(dw_ref, dtype=np.float32),
      atol=dw_atol,
      rtol=dw_rtol,
      err_msg=f"dw mismatch: {label}",
  )


def _decode_mosaic_kernels(mlir_str: str) -> list[dict]:
  """Decode every `tpu_custom_call` Mosaic MLIR module and tally VMEM/SMEM/HBM/semantics."""
  kernels = []
  for cfg_raw in re.findall(r'backend_config = "(.*?)"', mlir_str):
    unescaped = re.sub(r"\\([0-9a-fA-F]{2})", lambda g: chr(int(g.group(1), 16)), cfg_raw)
    body_b64 = json.loads(unescaped)["custom_call_config"]["body"]
    body_bytes = base64.b64decode(body_b64)
    with jmlir.make_ir_context() as ctx:
      tpu_dialect.register_dialect(ctx)
      ctx.allow_unregistered_dialects = True
      mod_str = str(ir.Module.parse(body_bytes, context=ctx))
    m_sem = re.search(r"dimension_semantics = \[(.*?)\]", mod_str)
    m_iter = re.search(r"iteration_bounds = array<i64: ([^>]+)>", mod_str)
    m_fntype = re.search(r"function_type = \(([^)]*)\)", mod_str)
    fn_args = m_fntype.group(1) if m_fntype else ""
    vmem_refs = re.findall(r"memref<([0-9x]+)x(f32|bf16|i32), #tpu\.memory_space<vmem>>", fn_args)
    smem_refs = re.findall(r"memref<([0-9x]+)x(f32|bf16|i32), #tpu\.memory_space<smem>>", fn_args)
    hbm_refs = re.findall(r"memref<([0-9x]+)x(f32|bf16|i32), #tpu\.memory_space<hbm>>", fn_args)
    vmem_bytes_1x = 0
    for shp_s, dt in vmem_refs:
      dims = [int(d) for d in shp_s.split("x")]
      if len(dims) >= 2:
        dims[-2] = ((dims[-2] + 7) // 8) * 8
        dims[-1] = ((dims[-1] + 127) // 128) * 128
      vmem_bytes_1x += int(np.prod(dims)) * _DTYPE_BYTES[dt]
    smem_bytes = sum(
        int(np.prod([int(d) for d in shp_s.split("x")])) * _DTYPE_BYTES[dt] for shp_s, dt in smem_refs
    )
    kernels.append({
        "dimension_semantics": m_sem.group(1) if m_sem else "",
        "iteration_bounds": tuple(int(x.strip()) for x in m_iter.group(1).split(",")) if m_iter else (),
        "vmem_bytes_1x": vmem_bytes_1x,
        "smem_bytes": smem_bytes,
        "hbm_refs": hbm_refs,
        "mlir": mod_str,
    })
  return kernels


def _assert_mosaic_hazards_clean(tc: unittest.TestCase, kernels: list[dict], label: str, *, expect_assume_mult: bool):
  """Verify TPU v4 libtpu lowering invariants H1-H5 across all decoded Mosaic kernels."""
  n_assume_mult = 0
  for k_idx, k in enumerate(kernels):
    ms = k["mlir"]
    # H4: Every VMEM memref has last-2 dims divisible by 8 and 128.
    for shp_s, dt in re.findall(r"memref<([0-9x]+)x(f32|bf16|i32), #tpu\.memory_space<vmem>>", ms):
      dims = [int(d) for d in shp_s.split("x")]
      if len(dims) >= 2:
        tc.assertEqual(dims[-2] % 8, 0, f"{label} K[{k_idx}] H4 non-8-aligned VMEM {shp_s}x{dt}")
        tc.assertEqual(dims[-1] % 128, 0, f"{label} K[{k_idx}] H4 non-128-aligned VMEM {shp_s}x{dt}")
    for line in ms.splitlines():
      if "assume_multiple" in line:
        n_assume_mult += 1
      # H1: Zero non-8-aligned tpu.concatenate along axis 0.
      if "tpu.concatenate" in line and "dimension = 0" in line:
        in_vecs = re.findall(r"vector<(\d+)x\d+x[a-z0-9]+>", line.split("->")[0])
        for r in in_vecs:
          tc.assertEqual(int(r) % 8, 0, f"{label} K[{k_idx}] H1 non-8-aligned concat dim 0: {line.strip()[:160]}")
      # H2: Zero non-8/128-aligned vector.extract_strided_slice.
      if "extract_strided_slice" in line:
        m_off = re.search(r"offsets = \[(\d+), (\d+)\]", line)
        if m_off:
          tc.assertEqual(int(m_off.group(1)) % 8, 0, f"{label} K[{k_idx}] H2 bad sublane slice: {line.strip()[:160]}")
          tc.assertEqual(int(m_off.group(2)) % 128, 0, f"{label} K[{k_idx}] H2 bad lane slice: {line.strip()[:160]}")
      # H3: Zero i32 vector.multi_reduction or i32 tpu.transpose.
      if "multi_reduction" in line:
        tc.assertNotIn("xi32>", line, f"{label} K[{k_idx}] H3 i32 multi_reduction: {line.strip()[:160]}")
      if "tpu.transpose" in line:
        tc.assertNotIn("xi32>", line, f"{label} K[{k_idx}] H3 i32 transpose: {line.strip()[:160]}")
  if expect_assume_mult:
    tc.assertGreater(n_assume_mult, 0, f"{label}: H5 expected tpu.assume_multiple ops for dynamic pl.ds starts")


class KdaBranchedConvTest(unittest.TestCase):

  def test_exact_parity_qk_and_v_realistic_branch_plan(self):
    """End-to-end parity against `olmoe3` (both sparse & dense branched conv) using `build_kda_branch_plan_np`."""
    seq_len = 1024
    half_t = seq_len // 2
    doc = np.zeros((2, seq_len), dtype=np.int32)
    sub = np.zeros((2, seq_len), dtype=np.int32)

    # Row 0: place sibling branch starts right at half_t - 2, half_t - 1, half_t, half_t + 1 (maximum boundary stress!)
    # Ex 1: prefix [0:120], b1 [120:300], b2 [300:511] (ends at half_t - 1!), b3 [511:650] (starts at half_t - 1!)
    doc[0, 0:650] = 1
    sub[0, 0:120] = 10000
    sub[0, 120:300] = 1
    sub[0, 300 : half_t - 1] = 2
    sub[0, half_t - 1 : 650] = 3
    # Ex 2: prefix [650:710], b1 [710:800], b2 [800:900], b3 [900:1024] (3 sibling branches sharing prefix tail!)
    doc[0, 650:] = 2
    sub[0, 650:710] = 10000
    sub[0, 710:800] = 1
    sub[0, 800:900] = 2
    sub[0, 900:] = 3

    # Row 1: sibling branch starts right at half_t (exact core boundary!) and another at half_t + 2.
    doc[1, 0:700] = 1
    sub[1, 0:80] = 10000
    sub[1, 80:half_t] = 1
    sub[1, half_t : half_t + 2] = 2  # tiny 2-token branch right at half_t!
    sub[1, half_t + 2 : 700] = 3     # starts at half_t + 2!
    doc[1, 700:] = 2                 # unbranched tail

    plan = mm.build_kda_branch_plan_np(doc, sub, chunk_size=64, pad_tokens=512, conv_size=4)
    mask_full = jnp.asarray(plan["kda_conv_linear_mask"])
    jd_full = jnp.asarray(plan["kda_conv_jump_dst"])
    js_full = jnp.asarray(plan["kda_conv_jump_src"])
    jt_full = jnp.asarray(plan["kda_conv_jump_tap"])
    prev_idx_full = jnp.asarray(plan["kda_conv_prev_idx"])

    rng = np.random.default_rng(2026)

    for bsz in (1, 2):
      mask = mask_full[:bsz]
      jd, js, jt = jd_full[:bsz], js_full[:bsz], jt_full[:bsz]

      # 1. v_f: l2_norm=False, C=128 (both f32 and bf16)
      for x_dt, block_t in ((jnp.float32, 256), (jnp.bfloat16, 256), (jnp.bfloat16, 512)):
        x = jnp.asarray(rng.normal(size=(bsz, seq_len, 128)).astype(np.float32) * 0.3, x_dt)
        w = jnp.asarray(rng.normal(size=(128, 4)).astype(np.float32) * 0.3, jnp.float32)
        _run_fwd_bwd_compare(
            self, x, w, mask, jd, js, jt,
            l2_norm=False, block_t=block_t,
            label=f"v_f B={bsz} dt={x_dt} B_T={block_t}",
        )
        # Also cross-check forward directly against dense `branched_causal_depthwise_conv`!
        y_dense = olmoe3.branched_causal_depthwise_conv(x.astype(jnp.float32), w, prev_idx_full[:bsz])
        y_pal = bc.kda_branched_conv_silu_l2norm(
            x, w, mask, jd, js, jt, l2_norm=False, block_t=block_t, interpret=_INTERPRET_2CORE
        )
        np.testing.assert_allclose(np.asarray(y_pal), np.asarray(y_dense), atol=1e-6, rtol=1e-5)

      # 2. qk_f: l2_norm=True, C=512, head_dim=256 (both f32 and bf16, plus multi-head head_dim=128)
      for x_dt, hd in (
          (jnp.float32, 256),
          (jnp.bfloat16, 256),
          (jnp.float32, 128),
      ):
        x = jnp.asarray(rng.normal(size=(bsz, seq_len, 512)).astype(np.float32) * 0.3, x_dt)
        w = jnp.asarray(rng.normal(size=(512, 4)).astype(np.float32) * 0.3, jnp.float32)
        _run_fwd_bwd_compare(
            self, x, w, mask, jd, js, jt,
            l2_norm=True, head_dim=hd,
            label=f"qk_f B={bsz} dt={x_dt} hd={hd}",
        )

  def test_stress_jumps_core_boundary_shared_src_dense_slab_and_multi_tap(self):
    """Adversarial jump stress test: cross-T/2, T/2±3 boundaries, multi-tap same dst, shared src, dense 8-row slab."""
    bsz, seq_len, dim = 2, 1024, 256
    half_t = seq_len // 2
    rng = np.random.default_rng(777)

    x_f32 = jnp.asarray(rng.normal(size=(bsz, seq_len, dim)).astype(np.float32) * 0.4, jnp.float32)
    x_bf16 = x_f32.astype(jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(dim, 4)).astype(np.float32) * 0.4, jnp.float32)

    # Irregular linear masks right around T/2 - 3 .. T/2 + 3 and sequence ends.
    mask_np = rng.integers(0, 8, size=(bsz, seq_len), dtype=np.int32)
    mask_np[:, 0] = 7  # Even if mask bits are 1 at t=0, causal left-pad must remain exact 0!
    mask_np[:, 1] = 7
    mask_np[:, 2] = 7
    mask_np[:, half_t - 2 : half_t + 3] = np.array([5, 3, 6, 4, 7], dtype=np.int32)
    mask = jnp.asarray(mask_np)

    # Construct dense adversarial jump table per batch row:
    # - Cross T/2 both ways: src < T/2 <= dst AND dst < T/2 <= src
    # - dst in [T/2 - 3, T/2 - 1] and [T/2, T/2 + 2]
    # - Multiple taps (0, 1, 2, AND 3) hitting the SAME dst
    # - 8+ sibling branches sharing the SAME src (tests backward dx accumulation without race or lost updates!)
    # - All 8 rows of slab [16..23] packed with 3 taps each = 24 jumps in a single 8-row slab,
    #   all reading from sources inside a single 8-row slab [half_t + 40 .. half_t + 47]!
    row0_jumps = [
        # T/2 boundary storm
        (half_t, half_t - 10, 0),
        (half_t, half_t - 10, 1),
        (half_t, half_t - 9, 2),
        (half_t + 1, half_t - 10, 0),
        (half_t + 1, half_t - 9, 1),
        (half_t + 2, half_t - 10, 0),
        (half_t - 1, half_t + 20, 0),  # dst < T/2 <= src!
        (half_t - 1, half_t + 20, 1),
        (half_t - 1, 5, 2),
        (half_t - 2, 5, 0),
        (half_t - 3, 5, 1),
        # 6 sibling destinations sharing the SAME src = 5 and SAME src = half_t + 20
        (100, 5, 0),
        (200, 5, 1),
        (300, 5, 2),
        (half_t + 100, 5, 0),
        (half_t + 200, 5, 1),
        (half_t + 300, half_t + 20, 2),
        (half_t + 301, half_t + 20, 0),
        (half_t + 302, half_t + 20, 1),
        # Synthetic tap == 3 jump + sequence start/end jumps
        (0, seq_len - 1, 3),
        (seq_len - 1, 0, 0),
    ]
    # Pack 24 jumps into a single 8-row dst slab [16..23] reading from single 8-row src slab [half_t+40..half_t+47]!
    for r in range(8):
      for tap in range(3):
        row0_jumps.append((16 + r, half_t + 40 + ((r + tap) % 8), tap))

    # Row 1: pack 24 jumps into core-1 8-row slab [half_t..half_t+7] (all inside the T/2 epilogue window!)
    row1_jumps = []
    for r in range(8):
      for tap in range(3):
        row1_jumps.append((half_t + r, 8 + ((r + tap) % 8), tap))
    # Plus 3 jumps in core 0 so c0_count % 8 == 3 (tests core-1 slab padding shift!).
    row1_jumps += [(32, 7, 0), (33, 7, 1), (34, 7, 2)]

    max_m = max(len(row0_jumps), len(row1_jumps)) + 7  # Include trailing invalid padding entries
    dst_np = np.full((bsz, max_m), seq_len, dtype=np.int32)
    src_np = np.full((bsz, max_m), seq_len, dtype=np.int32)
    tap_np = np.zeros((bsz, max_m), dtype=np.int32)
    # Shuffle jump order to verify sorting handles completely unsorted inputs!
    for b, jlist in enumerate((row0_jumps, row1_jumps)):
      perm = rng.permutation(len(jlist))
      for idx, p in enumerate(perm):
        d, s, tp = jlist[p]
        dst_np[b, idx] = d
        src_np[b, idx] = s
        tap_np[b, idx] = tp

    jd, js, jt = jnp.asarray(dst_np), jnp.asarray(src_np), jnp.asarray(tap_np)
    for l2_norm in (False, True):
      for x_in, x_name in ((x_f32, "f32"), (x_bf16, "bf16")):
        _run_fwd_bwd_compare(
            self, x_in, w, mask, jd, js, jt,
            l2_norm=l2_norm, head_dim=128 if l2_norm else None, block_t=256,
            label=f"stress l2={l2_norm} x={x_name}",
        )

  def test_c0_count_all_mod8_remainders_and_exact_m_fill(self):
    """Verify core-0/core-1 d_jump_val slab disjointness for every `c0_count % 8` in 0..7, even when 100% full."""
    seq_len, dim = 512, 128
    half_t = seq_len // 2
    rng = np.random.default_rng(99)
    x = jnp.asarray(rng.normal(size=(1, seq_len, dim)).astype(np.float32) * 0.3)
    w = jnp.asarray(rng.normal(size=(dim, 4)).astype(np.float32) * 0.3)
    mask = jnp.full((1, seq_len), 7, dtype=jnp.int32)

    # Cover every c0_count % 8 remainder (0..8) with both padded M=16 (single JIT) and exact-fill M!
    for c0_cnt in range(9):
      for c1_cnt in (0, 1, 8):
        total_m = c0_cnt + c1_cnt
        if total_m == 0:
          continue
        dsts = [10 + i for i in range(c0_cnt)] + [half_t + (i % 6) for i in range(c1_cnt)]
        srcs = [(half_t - 5 + i) % seq_len for i in range(total_m)]
        taps = [i % 3 for i in range(total_m)]
        jd = jnp.asarray([dsts], dtype=jnp.int32)
        js = jnp.asarray([srcs], dtype=jnp.int32)
        jt = jnp.asarray([taps], dtype=jnp.int32)
        _run_fwd_bwd_compare(
            self, x, w, mask, jd, js, jt,
            l2_norm=False, block_t=128,
            label=f"c0={c0_cnt} c1={c1_cnt} M={total_m}",
        )

  def test_empty_zero_sentinel_and_unbranched_modes(self):
    """Verify `jumps=None`, `M=0`, all-invalid `jump_valid=False` with `src==dst==0` sentinels, and boundary masks."""
    bsz, seq_len, dim = 2, 512, 256
    half_t = seq_len // 2
    rng = np.random.default_rng(314)
    x = jnp.asarray(rng.normal(size=(bsz, seq_len, dim)).astype(np.float32) * 0.3)
    w = jnp.asarray(rng.normal(size=(dim, 4)).astype(np.float32) * 0.3)

    # Document boundaries placed RIGHT at T/2 - 2, T/2 - 1, T/2, T/2 + 1!
    mask_np = np.full((bsz, seq_len), 7, dtype=np.int32)
    mask_np[:, 0] = 0
    mask_np[:, 1] = 4
    mask_np[:, 2] = 6
    mask_np[0, half_t - 2] = 0
    mask_np[0, half_t - 1] = 4
    mask_np[0, half_t] = 0
    mask_np[0, half_t + 1] = 4
    mask_np[1, half_t - 1] = 0
    mask_np[1, half_t] = 6
    mask = jnp.asarray(mask_np)

    # 1. Unbranched mode (`jumps=None`), both l2_norm=False and l2_norm=True, plus minimal n_half=1 (block_t=256)
    for l2_norm in (False, True):
      for block_t in (128, 256):
        _run_fwd_bwd_compare(
            self, x, w, mask, None, None, None,
            l2_norm=l2_norm, head_dim=128 if l2_norm else None, block_t=block_t,
            label=f"unbranched l2={l2_norm} B_T={block_t}",
        )

    # 2. M == 0 empty jump arrays
    empty_i32 = jnp.zeros((bsz, 0), dtype=jnp.int32)
    _run_fwd_bwd_compare(
        self, x, w, mask, empty_i32, empty_i32, empty_i32,
        l2_norm=True, head_dim=128, block_t=128,
        label="M=0 empty jumps",
    )

    # 3. M > 0 with src == dst == 0 padded sentinels and jump_valid == False everywhere!
    zero_j = jnp.zeros((bsz, 16), dtype=jnp.int32)
    all_false = jnp.zeros((bsz, 16), dtype=jnp.bool_)
    _run_fwd_bwd_compare(
        self, x, w, mask, zero_j, zero_j, zero_j, all_false,
        l2_norm=True, head_dim=128, block_t=128,
        label="M=16 src==dst==0 all jump_valid=False",
    )

    # 4. Mixed batch: b=0 has valid jumps + src==dst==0 invalid sentinels; b=1 has ALL invalid!
    dst_m = np.zeros((bsz, 16), dtype=np.int32)
    src_m = np.zeros((bsz, 16), dtype=np.int32)
    tap_m = np.zeros((bsz, 16), dtype=np.int32)
    val_m = np.zeros((bsz, 16), dtype=np.bool_)
    dst_m[0, :3] = [half_t, half_t + 1, half_t - 1]
    src_m[0, :3] = [0, 0, 5]
    tap_m[0, :3] = [0, 1, 2]
    val_m[0, :3] = True
    # Note: entries 3..15 in b=0 and 0..15 in b=1 have src==dst==0, tap==0, valid==False!
    _run_fwd_bwd_compare(
        self, x, w, mask,
        jnp.asarray(dst_m), jnp.asarray(src_m), jnp.asarray(tap_m), jnp.asarray(val_m),
        l2_norm=True, head_dim=128, block_t=128,
        label="mixed batch with src==dst==0 invalid sentinels",
    )

  def test_precomputed_jump_plan_zero_inputs_and_bf16_weights(self):
    """Verify reusable `prepare_conv_jump_plan`, zero-input `eps` stability, `bf16` weights & outputs, and `T=256`."""
    bsz, seq_len, dim = 1, 256, 256
    rng = np.random.default_rng(55)
    mask = jnp.full((bsz, seq_len), 7, dtype=jnp.int32)
    jd = jnp.asarray([[128, 129, 127, 256]], dtype=jnp.int32)
    js = jnp.asarray([[10, 10, 20, 256]], dtype=jnp.int32)
    jt = jnp.asarray([[0, 1, 2, 0]], dtype=jnp.int32)
    plan = bc.prepare_conv_jump_plan(jd, js, jt, seq_len=seq_len, block_t=128)

    # 1. Precomputed plan reuse + minimal n_half=1 (T=256, B_T=128)
    x = jnp.asarray(rng.normal(size=(bsz, seq_len, dim)).astype(np.float32) * 0.3)
    w = jnp.asarray(rng.normal(size=(dim, 4)).astype(np.float32) * 0.3)
    _run_fwd_bwd_compare(
        self, x, w, mask, jd, js, jt,
        l2_norm=True, head_dim=128, q_scale=0.25, block_t=128, jump_plan=plan,
        label="precomputed plan T=256 n_half=1 custom q_scale",
    )

    # 2. All-zero input with l2_norm=True (tests eps=1e-6 numerical stability, zero NaNs)
    _run_fwd_bwd_compare(
        self, jnp.zeros_like(x), w, mask, jd, js, jt,
        l2_norm=True, head_dim=128, block_t=128,
        label="zero x l2_norm=True stability",
    )

    # 3. bf16 conv_w and bf16 output_dtype
    _run_fwd_bwd_compare(
        self, x.astype(jnp.bfloat16), w.astype(jnp.bfloat16), mask, jd, js, jt,
        l2_norm=False, output_dtype=jnp.bfloat16, block_t=128,
        label="bf16 x + bf16 conv_w + bf16 output",
    )

  def test_tpu_v4_mosaic_export_and_vmem_audit_production_shapes(self):
    """Export exact OLMo-3.5 v8 shapes (`T=262144, M=4096`) to TPU v4 Mosaic and audit 2-core semantics & VMEM."""
    dev = AbstractDevice("TPU v4", 2, "tpu")
    mesh = AbstractMesh((1,), ("x",), abstract_device=dev)
    bsz, seq_len, num_jumps = 1, 262144, 4096

    for label, dim, l2_norm, expected_bt in (
        ("qk_f_branched", 512, True, 256),
        ("v_f_branched", 128, False, 512),
    ):
      n_half = (seq_len // 2) // expected_bt

      def _fwd_bwd(x_, w_, m_, jd_, js_, jt_, *dys_, l2_=l2_norm):
        def _loss(x__, w__):
          out = bc.kda_branched_conv_silu_l2norm(x__, w__, m_, jd_, js_, jt_, l2_norm=l2_)
          if l2_:
            return jnp.sum(out[0] * dys_[0]) + jnp.sum(out[1] * dys_[1])
          return jnp.sum(out * dys_[0])
        return jax.value_and_grad(_loss, argnums=(0, 1))(x_, w_)

      specs = [
          jax.ShapeDtypeStruct((bsz, seq_len, dim), jnp.bfloat16),
          jax.ShapeDtypeStruct((dim, 4), jnp.float32),
          jax.ShapeDtypeStruct((bsz, seq_len), jnp.int32),
          jax.ShapeDtypeStruct((bsz, num_jumps), jnp.int32),
          jax.ShapeDtypeStruct((bsz, num_jumps), jnp.int32),
          jax.ShapeDtypeStruct((bsz, num_jumps), jnp.int32),
      ]
      if l2_norm:
        specs += [jax.ShapeDtypeStruct((bsz, seq_len, dim // 2), jnp.float32)] * 2
      else:
        specs += [jax.ShapeDtypeStruct((bsz, seq_len, dim), jnp.float32)]

      with jax.sharding.use_abstract_mesh(mesh):
        exp = jax.export.export(jax.jit(_fwd_bwd), platforms=("tpu",))(*specs)
        mlir_str = exp.mlir_module()

        # 1. Zero full-sequence scatter or gather ops!
        self.assertEqual(mlir_str.count("stablehlo.scatter"), 0, f"{label}: unexpected stablehlo.scatter")
        big_gathers = [ln for ln in mlir_str.splitlines() if "stablehlo.gather" in ln and str(seq_len) in ln]
        self.assertEqual(len(big_gathers), 0, f"{label}: unexpected 262K stablehlo.gather")

        # 2. Zero HBM materialization of `acc` / `silu(acc)` (no f32[1, 262144, 512] in qk_f!).
        if l2_norm:
          self.assertNotIn(
              f"tensor<{bsz}x{seq_len}x{dim}xf32>",
              mlir_str,
              f"{label}: acc/silu(acc) materialized in HBM!",
          )

        # 3. Verify VJP residuals save ZERO acc / silu(acc) tensors!
        jx = jax.make_jaxpr(
            lambda x_, w_, m_, jd_, js_, jt_, l2_=l2_norm: jax.vjp(
                lambda x__, w__: bc.kda_branched_conv_silu_l2norm(x__, w__, m_, jd_, js_, jt_, l2_norm=l2_),
                x_,
                w_,
            )[1]
        )(*specs[:6])
        res_shapes = [(v.aval.shape, v.aval.dtype) for v in jx.jaxpr.outvars]
        self.assertNotIn(((bsz, seq_len, dim), jnp.float32), res_shapes, f"{label}: acc saved in VJP residuals!")
        self.assertNotIn(((bsz, seq_len, dim // 2), jnp.float32), res_shapes, f"{label}: q/k saved in VJP residuals!")

        # 4. In-place HBM alias emitted for BWD Kernel 2 (zero 335 MB dx copy!).
        self.assertIn("output_operand_aliases", mlir_str, f"{label}: missing in-place alias on BWD2")

        # 5. Decode every Mosaic TPU kernel and assert 2-core parallel semantics, H1-H5 clean, & VMEM << 16 MiB!
        kernels = _decode_mosaic_kernels(mlir_str)
        self.assertEqual(len(kernels), 3, f"{label}: expected 3 Mosaic kernels (FWD, BWD1, BWD2)")
        _assert_mosaic_hazards_clean(self, kernels, label, expect_assume_mult=True)

        # FWD & BWD1: (B, 2, n_half) with (parallel, parallel, arbitrary)
        for k_idx, k_name in ((0, "FWD"), (1, "BWD1")):
          k = kernels[k_idx]
          self.assertIn(
              "#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<arbitrary>",
              k["dimension_semantics"],
              f"{label} {k_name}: wrong dimension_semantics: {k['dimension_semantics']}",
          )
          self.assertEqual(k["iteration_bounds"], (bsz, 2, n_half), f"{label} {k_name}: wrong grid bounds")
          self.assertLess(
              2 * k["vmem_bytes_1x"],
              6 * 1024 * 1024,
              f"{label} {k_name}: worst-case 2x VMEM {2 * k['vmem_bytes_1x'] / 1048576:.2f} MiB >= 6 MiB",
          )
          self.assertLess(k["smem_bytes"], 256 * 1024, f"{label} {k_name}: SMEM {k['smem_bytes']} too large")

        # BWD2: (B, 2) with (parallel, parallel)
        k2 = kernels[2]
        self.assertIn(
            "#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>",
            k2["dimension_semantics"],
            f"{label} BWD2: wrong dimension_semantics: {k2['dimension_semantics']}",
        )
        self.assertEqual(k2["iteration_bounds"], (bsz, 2), f"{label} BWD2: wrong grid bounds")
        self.assertLess(2 * k2["vmem_bytes_1x"], 1 * 1024 * 1024, f"{label} BWD2: VMEM too large")

    # Also verify unbranched (`jumps=None`) production export emits exactly 2 Mosaic kernels (FWD + BWD1, no BWD2)!
    def _unbranched_fwd_bwd(x_, w_, m_, dq_, dk_):
      def _loss(x__, w__):
        q, k = bc.kda_branched_conv_silu_l2norm(x__, w__, m_, l2_norm=True)
        return jnp.sum(q * dq_) + jnp.sum(k * dk_)
      return jax.value_and_grad(_loss, argnums=(0, 1))(x_, w_)

    with jax.sharding.use_abstract_mesh(mesh):
      exp_u = jax.export.export(jax.jit(_unbranched_fwd_bwd), platforms=("tpu",))(
          jax.ShapeDtypeStruct((bsz, seq_len, 512), jnp.bfloat16),
          jax.ShapeDtypeStruct((512, 4), jnp.float32),
          jax.ShapeDtypeStruct((bsz, seq_len), jnp.int32),
          jax.ShapeDtypeStruct((bsz, seq_len, 256), jnp.float32),
          jax.ShapeDtypeStruct((bsz, seq_len, 256), jnp.float32),
      )
      mlir_u = exp_u.mlir_module()
      self.assertEqual(mlir_u.count("stablehlo.scatter"), 0)
      self.assertEqual(mlir_u.count("stablehlo.gather"), 0)
      self.assertNotIn(f"tensor<{bsz}x{seq_len}x512xf32>", mlir_u)
      kernels_u = _decode_mosaic_kernels(mlir_u)
      self.assertEqual(len(kernels_u), 2)
      for k in kernels_u:
        self.assertEqual(k["iteration_bounds"], (bsz, 2, 512))
        self.assertLess(2 * k["vmem_bytes_1x"], 6 * 1024 * 1024)

    # Also verify `jax.remat` wrapping `kda_branched_conv_silu_l2norm` lowers cleanly on TPU v4 Mosaic!
    def _remat_fwd_bwd(x_, w_, m_, jd_, js_, jt_, dq_, dk_):
      @jax.remat
      def _block(x__, w__):
        q, k = bc.kda_branched_conv_silu_l2norm(x__, w__, m_, jd_, js_, jt_, l2_norm=True)
        return jnp.sum(q * dq_) + jnp.sum(k * dk_)
      return jax.value_and_grad(_block, argnums=(0, 1))(x_, w_)

    with jax.sharding.use_abstract_mesh(mesh):
      exp_r = jax.export.export(jax.jit(_remat_fwd_bwd), platforms=("tpu",))(
          jax.ShapeDtypeStruct((bsz, seq_len, 512), jnp.bfloat16),
          jax.ShapeDtypeStruct((512, 4), jnp.float32),
          jax.ShapeDtypeStruct((bsz, seq_len), jnp.int32),
          jax.ShapeDtypeStruct((bsz, num_jumps), jnp.int32),
          jax.ShapeDtypeStruct((bsz, num_jumps), jnp.int32),
          jax.ShapeDtypeStruct((bsz, num_jumps), jnp.int32),
          jax.ShapeDtypeStruct((bsz, seq_len, 256), jnp.float32),
          jax.ShapeDtypeStruct((bsz, seq_len, 256), jnp.float32),
      )
      mlir_r = exp_r.mlir_module()
      self.assertEqual(mlir_r.count("stablehlo.scatter"), 0)
      self.assertNotIn(f"tensor<{bsz}x{seq_len}x512xf32>", mlir_r)
      kernels_r = _decode_mosaic_kernels(mlir_r)
      self.assertGreaterEqual(len(kernels_r), 3)
      _assert_mosaic_hazards_clean(self, kernels_r, "remat_qk_f", expect_assume_mult=True)

    # Also audit H1-H5 at T=768 (non-1024-aligned -> padded mask_3d) and C=1024 (B4: forces B_T=128)!
    for label_s, seq_s, dim_s, l2_s, exp_bt_s in (
        ("qk_f_T768", 768, 512, True, 128),
        ("v_f_T768", 768, 128, False, 128),
        ("qk_f_C1024", 1024, 1024, True, 128),
    ):
      def _fb_s(x_, w_, m_, jd_, js_, jt_, *dys_, l2_=l2_s):
        def _loss(x__, w__):
          out = bc.kda_branched_conv_silu_l2norm(x__, w__, m_, jd_, js_, jt_, l2_norm=l2_)
          return jnp.sum(out[0] * dys_[0]) + jnp.sum(out[1] * dys_[1]) if l2_ else jnp.sum(out * dys_[0])
        return jax.value_and_grad(_loss, argnums=(0, 1))(x_, w_)

      specs_s = [
          jax.ShapeDtypeStruct((1, seq_s, dim_s), jnp.bfloat16),
          jax.ShapeDtypeStruct((dim_s, 4), jnp.float32),
          jax.ShapeDtypeStruct((1, seq_s), jnp.int32),
          jax.ShapeDtypeStruct((1, 32), jnp.int32),
          jax.ShapeDtypeStruct((1, 32), jnp.int32),
          jax.ShapeDtypeStruct((1, 32), jnp.int32),
      ] + ([jax.ShapeDtypeStruct((1, seq_s, dim_s // 2), jnp.float32)] * 2 if l2_s else [jax.ShapeDtypeStruct((1, seq_s, dim_s), jnp.float32)])
      with jax.sharding.use_abstract_mesh(mesh):
        exp_s = jax.export.export(jax.jit(_fb_s), platforms=("tpu",))(*specs_s)
        kernels_s = _decode_mosaic_kernels(exp_s.mlir_module())
        self.assertEqual(len(kernels_s), 3, label_s)
        self.assertEqual(kernels_s[0]["iteration_bounds"], (1, 2, (seq_s // 2) // exp_bt_s), label_s)
        _assert_mosaic_hazards_clean(self, kernels_s, label_s, expect_assume_mult=True)
        for k in kernels_s:
          self.assertLess(2 * k["vmem_bytes_1x"], 6 * 1024 * 1024, label_s)

  def test_auditor_g_regressions_and_guards(self):
    """Regressions for H4 (T=768), B=4 mixed batch, M>T, out-of-range jump_tap, B1/B3/B4/B5 guards, and remat."""
    rng = np.random.default_rng(2028)

    # 1. T=768 padded mask_3d (n_mrows=6 -> padded to 8) on both qk_f (C=512, l2_norm=True) and v_f (C=128, l2_norm=False)
    seq_768 = 768
    half_768 = seq_768 // 2
    mask_768 = jnp.asarray(rng.integers(0, 8, size=(1, seq_768), dtype=np.int32))
    jd_768 = jnp.asarray([[half_768 - 1, half_768, half_768 + 1, 767, seq_768]], dtype=jnp.int32)
    js_768 = jnp.asarray([[10, half_768 - 5, half_768 - 5, 5, seq_768]], dtype=jnp.int32)
    jt_768 = jnp.asarray([[0, 1, 2, 0, 0]], dtype=jnp.int32)
    for dim_768, l2_768 in ((128, False), (512, True)):
      x_768 = jnp.asarray(rng.normal(size=(1, seq_768, dim_768)).astype(np.float32) * 0.3)
      w_768 = jnp.asarray(rng.normal(size=(dim_768, 4)).astype(np.float32) * 0.3)
      _run_fwd_bwd_compare(
          self, x_768, w_768, mask_768, jd_768, js_768, jt_768,
          l2_norm=l2_768, head_dim=256 if l2_768 else None,
          label=f"T=768 padded mask C={dim_768} l2={l2_768}",
      )

    # 2. B=4 mixed batch (b=0 core0-only, b=1 core1-only, b=2 all-invalid, b=3 cross-T/2 + out-of-range taps -1 & 4!)
    bsz4, seq4, dim4, m4 = 4, 512, 256, 16
    half4 = seq4 // 2
    x4 = jnp.asarray(rng.normal(size=(bsz4, seq4, dim4)).astype(np.float32) * 0.3)
    w4 = jnp.asarray(rng.normal(size=(dim4, 4)).astype(np.float32) * 0.3)
    mask4 = jnp.asarray(rng.integers(0, 8, size=(bsz4, seq4), dtype=np.int32))
    dst4 = np.full((bsz4, m4), seq4, dtype=np.int32)
    src4 = np.full((bsz4, m4), seq4, dtype=np.int32)
    tap4 = np.zeros((bsz4, m4), dtype=np.int32)
    # b=0: core 0 only
    dst4[0, :4] = [10, 10, 11, half4 - 1]
    src4[0, :4] = [2, 3, 2, 20]
    tap4[0, :4] = [0, 1, 2, 0]
    # b=1: core 1 only
    dst4[1, :3] = [half4, half4 + 1, seq4 - 1]
    src4[1, :3] = [half4 + 10, half4 + 10, 15]
    tap4[1, :3] = [0, 2, 1]
    # b=2: all invalid (left at seq4)
    # b=3: cross-T/2 + explicit out-of-range jump_tap (-1, 4, 99) that MUST be ignored (B2)!
    dst4[3, :7] = [half4 - 1, half4, half4 + 1, 50, 60, 70, 80]
    src4[3, :7] = [half4 + 2, half4 - 2, half4 - 2, 5, 6, 7, 8]
    tap4[3, :7] = [0, 1, 2, -1, 4, 99, 3]
    jd4, js4, jt4 = jnp.asarray(dst4), jnp.asarray(src4), jnp.asarray(tap4)
    # Reference masking out invalid taps (-1, 4, 99) identically to B2:
    valid_b2 = (jd4 >= 0) & (jd4 < seq4) & (js4 >= 0) & (js4 < seq4) & (jt4 >= 0) & (jt4 < 4)
    _run_fwd_bwd_compare(
        self, x4, w4, mask4,
        jd4, js4, jt4, None,
        l2_norm=True, head_dim=128, block_t=128,
        label="B=4 mixed batch + out-of-range jump_tap",
    )
    # Also cross-check B2 fallback path (`interpret=False`) explicitly matches masked reference!
    out_fb = bc.kda_branched_conv_silu_l2norm(x4, w4, mask4, jd4, js4, jt4, l2_norm=True, head_dim=128, interpret=False)
    out_ref_b2 = _olmoe3_ref(x4, w4, mask4, jd4, js4, jt4, valid_b2, l2_norm=True, head_dim=128)
    for a, b_arr in zip(out_fb, out_ref_b2):
      np.testing.assert_allclose(np.asarray(a), np.asarray(b_arr), atol=1e-6, rtol=1e-5)

    # 3. M > T (T=256, M=300 jumps with heavy duplicate src and duplicate dst!)
    seq_mt, m_gt, dim_mt = 256, 300, 128
    x_mt = jnp.asarray(rng.normal(size=(1, seq_mt, dim_mt)).astype(np.float32) * 0.3)
    w_mt = jnp.asarray(rng.normal(size=(dim_mt, 4)).astype(np.float32) * 0.3)
    mask_mt = jnp.asarray(rng.integers(0, 8, size=(1, seq_mt), dtype=np.int32))
    jd_mt = jnp.asarray(rng.integers(0, seq_mt, size=(1, m_gt), dtype=np.int32))
    js_mt = jnp.asarray(rng.integers(0, 32, size=(1, m_gt), dtype=np.int32))  # dense duplicate src!
    jt_mt = jnp.asarray(rng.integers(0, 3, size=(1, m_gt), dtype=np.int32))
    _run_fwd_bwd_compare(
        self, x_mt, w_mt, mask_mt, jd_mt, js_mt, jt_mt,
        l2_norm=False, block_t=128,
        label="M=300 > T=256 heavy duplicate src/dst",
    )

    # 4. B1/B3/B4 clean fallbacks: block_t=384, block_t=2048, seq_len=128 (<256), dim=64 (<128), SMEM overflow
    for bad_bt in (384, 2048):
      y_bt = bc.kda_branched_conv_silu_l2norm(
          x_mt, w_mt, mask_mt, jd_mt, js_mt, jt_mt, l2_norm=False, block_t=bad_bt, interpret=_INTERPRET_2CORE
      )
      y_bt_ref = _olmoe3_ref(x_mt, w_mt, mask_mt, jd_mt, js_mt, jt_mt, l2_norm=False)
      np.testing.assert_allclose(np.asarray(y_bt), np.asarray(y_bt_ref), atol=1e-6, rtol=1e-5)

    x_small = jnp.asarray(rng.normal(size=(1, 128, 64)).astype(np.float32) * 0.3)
    w_small = jnp.asarray(rng.normal(size=(64, 4)).astype(np.float32) * 0.3)
    m_small = jnp.full((1, 128), 7, dtype=jnp.int32)
    y_sm = bc.kda_branched_conv_silu_l2norm(x_small, w_small, m_small, l2_norm=False, interpret=_INTERPRET_2CORE)
    y_sm_ref = _olmoe3_ref(x_small, w_small, m_small, None, None, None, l2_norm=False)
    np.testing.assert_allclose(np.asarray(y_sm), np.asarray(y_sm_ref), atol=1e-6, rtol=1e-5)

    # SMEM cap guard (>512 KiB SMEM cleanly falls back instead of crashing TPU SMEM allocation)
    ok_smem, _ = bc._can_use_tpu_pallas(  # pylint: disable=protected-access
        x_mt, w_mt, mask_mt, num_jumps=50000, l2_norm=False, head_dim=None,
        output_dtype=jnp.float32, block_t=128, interpret=True,
    )
    self.assertFalse(ok_smem)

    # 5. B3: head_dim=0 and head_dim=-128 raise ValueError (not ZeroDivisionError!)
    for bad_hd in (0, -128):
      with self.assertRaises(ValueError):
        bc.kda_branched_conv_silu_l2norm(
            x4[:1], w4, mask4[:1], l2_norm=True, head_dim=bad_hd, interpret=_INTERPRET_2CORE
        )

    # 6. B5: passing BOTH jump_plan and jump_dst raises ValueError
    plan_mt = bc.prepare_conv_jump_plan(jd_mt, js_mt, jt_mt, seq_len=seq_mt, block_t=128)
    with self.assertRaises(ValueError):
      bc.kda_branched_conv_silu_l2norm(
          x_mt, w_mt, mask_mt, jd_mt, js_mt, jt_mt, jump_plan=plan_mt, l2_norm=False, interpret=_INTERPRET_2CORE
      )

    # 7. `jax.remat` FWD + BWD parity on non-interpret path (`use_remat=True`, no IOEffect)
    dy_mt = jnp.asarray(rng.normal(size=(1, seq_mt, dim_mt)).astype(np.float32) * 0.3)

    def _remat_loss(x_, w_):
      @jax.remat
      def _inner(xx, ww):
        return bc.kda_branched_conv_silu_l2norm(xx, ww, mask_mt, jd_mt, js_mt, jt_mt, l2_norm=False, interpret=False)
      y_ = _inner(x_, w_)
      return jnp.sum(y_ * dy_mt), y_

    def _ref_loss_mt(x_, w_):
      y_ = _olmoe3_ref(x_, w_, mask_mt, jd_mt, js_mt, jt_mt, l2_norm=False)
      return jnp.sum(y_ * dy_mt), y_

    (_, y_rm), (dx_rm, dw_rm) = jax.jit(jax.value_and_grad(_remat_loss, argnums=(0, 1), has_aux=True))(x_mt, w_mt)
    (_, y_rf), (dx_rf, dw_rf) = jax.jit(jax.value_and_grad(_ref_loss_mt, argnums=(0, 1), has_aux=True))(x_mt, w_mt)
    np.testing.assert_allclose(np.asarray(y_rm), np.asarray(y_rf), atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(dx_rm), np.asarray(dx_rf), atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(np.asarray(dw_rm), np.asarray(dw_rf), atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
  unittest.main()
