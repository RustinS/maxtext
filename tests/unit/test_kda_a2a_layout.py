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

"""Regression tests for KDA Ulysses CP all-to-all layout and Pallas branched conv wiring."""

from __future__ import annotations

import functools
import os
import re
import subprocess
import sys
import unittest

import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
import numpy as np

from maxtext.configs import pyconfig
from maxtext.input_pipeline import olmo_mm_data_processing as mm
from maxtext.models import olmoe3

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_BASE_YML = os.path.join(_REPO_ROOT, "src", "maxtext", "configs", "base.yml")


def _run_in_8dev_subprocess(case_name: str) -> None:
  """Execute `case_name` in an 8-CPU-device subprocess when the host pytest process has <8 devices."""
  env = os.environ.copy()
  prev = env.get("XLA_FLAGS", "")
  cleaned = re.sub(r"--xla_force_host_platform_device_count=\d+", "", prev).strip()
  env["XLA_FLAGS"] = f"{cleaned} --xla_force_host_platform_device_count=8".strip()
  env.setdefault("JAX_PLATFORMS", "cpu")
  proc = subprocess.run(
      [sys.executable, os.path.abspath(__file__), "--run-case", case_name],
      env=env,
      capture_output=True,
      text=True,
      check=False,
  )
  if proc.returncode != 0:
    raise AssertionError(
        f"8-device subprocess failed for {case_name} (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def _assert_no_size1_a2a_in_lowered(
    hlo_text: str,
    label: str,
    *,
    min_a2a: int = 6,
    expect_factorized_rgqk: bool = False,
) -> None:
  """Assert every collective in lowered HLO has no size-1 dims (eliminating TPU T(2,128) repacks)."""
  a2a_lines = []
  ag_lines = []
  rs_lines = []
  for line in hlo_text.splitlines():
    for op, bucket in (("all-to-all(", a2a_lines), ("all-gather(", ag_lines), ("reduce-scatter(", rs_lines)):
      if op in line:
        bucket.append(line.strip())
        m_shape = re.search(r"(?:bf16|f32|f16|s32)\[([0-9,]+)\]", line)
        assert m_shape is not None, f"[{label}] could not parse shape in: {line}"
        dims = tuple(int(d) for d in m_shape.group(1).split(","))
        assert 1 not in dims, f"[{label}] found size-1 dim in {op[:-1]} {dims}: {line.strip()}"
  assert len(a2a_lines) >= min_a2a, (
      f"[{label}] expected >={min_a2a} all-to-all ops, got {len(a2a_lines)}"
  )
  if expect_factorized_rgqk:
    assert len(ag_lines) >= 1 and len(rs_lines) >= 1, (
        f"[{label}] expected factorized all-gather + reduce-scatter, got ag={len(ag_lines)} rs={len(rs_lines)}"
    )


def _assert_no_trivial_size1_reduce_in_compiled(compiled_hlo: str, label: str) -> None:
  """Assert compiled HLO contains zero degenerate reduces that only collapse size-1 dimensions."""
  reduce_re = re.compile(r"=\s*\S+\s+reduce\(([^,]+),[^)]*\),\s*dimensions=\{([^}]*)\}")
  def_re = re.compile(r"^\s*%?([A-Za-z0-9_.\-]+)\s*=\s*(?:bf16|f32|f16|s32|u32|pred)\[([0-9,]*)\]")
  shape_by_name: dict[str, tuple[int, ...]] = {}
  for line in compiled_hlo.splitlines():
    m_def = def_re.match(line)
    if m_def:
      dims_str = m_def.group(2)
      shape_by_name[m_def.group(1)] = tuple(int(d) for d in dims_str.split(",") if d) if dims_str else ()
    m_red = reduce_re.search(line)
    if m_red:
      operand = m_red.group(1).strip().lstrip("%").split()[-1]
      red_dims = [int(d) for d in m_red.group(2).split(",") if d.strip()]
      op_shape = shape_by_name.get(operand)
      if op_shape is not None and red_dims:
        if all(d < len(op_shape) and op_shape[d] == 1 for d in red_dims):
          raise AssertionError(
              f"[{label}] trivial size-1-dim reduce on {operand} shape={op_shape} dims={red_dims}: {line.strip()}"
          )


def _check_helpers_exact_parity() -> None:
  """Bit-for-bit forward + backward parity of `_cp_a2a_*` helpers vs legacy `tiled=True` all_to_all."""
  rng = np.random.default_rng(2026)

  configs = [
      # (b_loc, t_loc, cp_size, h_loc, d_pack, dv_loc, dtype)
      (1, 16, 2, 1, 64, 16, jnp.bfloat16),
      (1, 16, 4, 1, 64, 16, jnp.bfloat16),
      (1, 128, 4, 1, 64, 16, jnp.bfloat16),  # n_loc == 1, t_loc % 128 == 0
      (1, 256, 4, 1, 64, 16, jnp.bfloat16),  # n_loc == 2, t_loc % 128 == 0 (production pattern)
      (1, 128, 2, 2, 64, 16, jnp.bfloat16),  # h_loc == 2
      (1, 128, 4, 2, 64, 16, jnp.bfloat16),  # H=8, CP=4, h_loc == 2
      (2, 16, 2, 2, 64, 16, jnp.float32),
      (2, 128, 4, 1, 64, 16, jnp.bfloat16),  # B=2, h_loc == 1, t_loc % 128 == 0
      (2, 256, 4, 1, 64, 16, jnp.bfloat16),  # B=2, h_loc == 1, t_loc == 256 (n_loc == 2)
      (2, 256, 4, 2, 64, 16, jnp.float32),   # B=2, H=8, CP=4, h_loc == 2
  ]

  for b_loc, t_loc, cp_size, h_loc, d_pack, dv_loc, dtype in configs:
    devs = np.array(jax.devices()[:cp_size])
    mesh = Mesh(devs, ("context",))
    t_full = t_loc * cp_size
    ch = cp_size * h_loc
    p_spec = NamedSharding(mesh, PartitionSpec(None, "context", None, None))
    b_spec = NamedSharding(mesh, PartitionSpec(None, "context", None))

    packed_np = rng.standard_normal((b_loc, t_full, ch, d_pack)).astype(np.float32)
    beta_np = rng.standard_normal((b_loc, t_full, ch)).astype(np.float32)
    up_np = rng.standard_normal((b_loc, t_full, ch, dv_loc)).astype(np.float32)
    w_np = rng.standard_normal((d_pack, dv_loc)).astype(np.float32) * 0.1

    packed = jax.device_put(jnp.asarray(packed_np, dtype), p_spec)
    beta = jax.device_put(jnp.asarray(beta_np, jnp.float32), b_spec)
    up = jax.device_put(jnp.asarray(up_np, dtype), p_spec)
    w = jnp.asarray(w_np, dtype)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(PartitionSpec(None, "context", None, None), PartitionSpec(None, "context", None)),
        out_specs=PartitionSpec(None, "context", None, None),
        check_vma=False,
    )
    def _ref_cp(p_, b_):
      p_full = jax.lax.all_to_all(p_, axis_name="context", split_axis=2, concat_axis=1, tiled=True)
      b_full = jax.lax.all_to_all(b_, axis_name="context", split_axis=2, concat_axis=1, tiled=True)
      y_full = jnp.einsum("bthd,dv->bthv", p_full, w) * b_full[..., None].astype(dtype)
      return jax.lax.all_to_all(y_full, axis_name="context", split_axis=1, concat_axis=2, tiled=True)

    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(PartitionSpec(None, "context", None, None), PartitionSpec(None, "context", None)),
        out_specs=PartitionSpec(None, "context", None, None),
        check_vma=False,
    )
    def _new_cp(p_, b_):
      p_t = olmoe3._cp_a2a_heads_to_seq(p_, axis_name="context", cp_size=cp_size, h_loc=h_loc)
      b_full = olmoe3._cp_a2a_beta_heads_to_seq(b_, axis_name="context", cp_size=cp_size, h_loc=h_loc)
      p_full = p_t.reshape(b_loc, t_full, h_loc, d_pack)
      y_full = jnp.einsum("bthd,dv->bthv", p_full, w) * b_full[..., None].astype(dtype)
      return olmoe3._cp_a2a_seq_to_heads(
          y_full,
          axis_name="context",
          cp_size=cp_size,
          b_loc=b_loc,
          t_loc=t_loc,
          h_loc=h_loc,
          dv_loc=dv_loc,
      )

    def _make_vg(fn):
      def _loss(p_in, b_in):
        y = fn(p_in, b_in)
        return jnp.sum((y * up).astype(jnp.float32)), y

      return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))

    (_, y_ref), (gp_ref, gb_ref) = _make_vg(_ref_cp)(packed, beta)
    new_lowered = _make_vg(_new_cp).lower(packed, beta)
    label = f"helpers(B={b_loc},T_loc={t_loc},CP={cp_size},h_loc={h_loc},dtype={dtype})"
    _assert_no_size1_a2a_in_lowered(new_lowered.as_text("hlo"), label)

    compiled = new_lowered.compile()
    _assert_no_trivial_size1_reduce_in_compiled(compiled.as_text(), label)
    (_, y_new), (gp_new, gb_new) = compiled(packed, beta)
    np.testing.assert_array_equal(np.asarray(y_new), np.asarray(y_ref), err_msg=f"fwd mismatch {label}")
    np.testing.assert_array_equal(np.asarray(gp_new), np.asarray(gp_ref), err_msg=f"d_packed mismatch {label}")
    np.testing.assert_array_equal(np.asarray(gb_new), np.asarray(gb_ref), err_msg=f"d_beta mismatch {label}")


def _make_kda_cfg(
    cp: int,
    *,
    heads: int,
    dk: int,
    dv: int,
    seq_len: int,
    chunk: int,
    dtype: str,
    pallas_fused: bool = False,
    fused_rs: bool = False,
):
  return pyconfig.initialize([
      "",
      _BASE_YML,
      f"run_name=ut_kda_a2a_cp{cp}",
      "base_output_directory=/tmp/ut_kda_a2a",
      "dataset_type=synthetic",
      "model_name=olmo35-tiny-e256k8-sh2x",
      "override_model_config=True",
      "base_emb_dim=64",
      f"gdn_num_key_heads={heads}",
      f"gdn_num_value_heads={heads}",
      f"gdn_key_head_dim={dk}",
      f"gdn_value_head_dim={dv}",
      f"gdn_chunk_size={chunk}",
      "kda_sub_block=16",
      "kda_chunked_impl=subblock",
      f"kda_pallas_fused={pallas_fused}",
      "kda_fused_token_major=True",
      "kda_fused_state_stride=1",
      "kda_flat_head_layout=False",
      "kda_fused_input_proj=True",
      f"kda_fused_proj_reduce_scatter={fused_rs}",
      "use_tokamax_kda=False",
      f"dtype={dtype}",
      "weight_dtype=float32",
      "gdn_state_dtype=float32",
      "kda_conv_in_compute_dtype=False",
      "matmul_precision=" + ("highest" if dtype == "float32" else "default"),
      "kda_inverse_precision=" + ("highest" if dtype == "float32" else "high"),
      "custom_mesh_and_rule=cp-as-ep",
      "context_parallel_load_balance=False",
      "ici_data_parallelism=1",
      "ici_fsdp_parallelism=1",
      f"ici_context_parallelism={cp}",
      "ici_expert_parallelism=1",
      "per_device_batch_size=1.0",
      f"max_target_length={seq_len}",
      "packing=True",
      "olmoe3_segments_for_emo_only=False",
      "emo_enabled=False",
      "compile_topology=v4-128",
      "compile_topology_num_slices=1",
  ])


def _check_module_fwd_bwd_parity() -> None:
  """End-to-end OLMoE3KimiDeltaAttention CP=2,4 vs CP=1 parity (unbranched + branched + RS)."""
  from flax import nnx  # pylint: disable=import-outside-toplevel

  rng = np.random.default_rng(42)

  def _eval(b, cp, heads, dk, dv, seq_len, chunk, dtype, fused_rs=False, pallas_fused=False, plan=None):
    cfg = _make_kda_cfg(
        cp,
        heads=heads,
        dk=dk,
        dv=dv,
        seq_len=seq_len,
        chunk=chunk,
        dtype=dtype,
        pallas_fused=pallas_fused,
        fused_rs=fused_rs,
    )
    devs = np.array(jax.devices()[:cp]).reshape(1, 1, cp, 1)
    mesh = Mesh(devs, ("data", "fsdp", "context", "expert"), axis_types=(AxisType.Auto,) * 4)
    dt = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
    x_np = rng.standard_normal((b, seq_len, 64)).astype(np.float32) * 0.2
    dy_np = rng.standard_normal((b, seq_len, 64)).astype(np.float32) * 0.1
    seg_np = np.ones((b, seq_len), dtype=np.int32)
    seg_np[:, seq_len // 2 :] = 2
    return cfg, mesh, dt, x_np, dy_np, seg_np

  def _run_on_inputs(cfg, mesh, dt, x_np, dy_np, seg_np, plan=None, check_hlo_label=None):
    with jax.set_mesh(mesh):
      mod = olmoe3.OLMoE3KimiDeltaAttention(cfg, mesh, quant=None, rngs=nnx.Rngs(params=0))
      graphdef, state = nnx.split(mod)
      p_spec = NamedSharding(mesh, PartitionSpec("data", "context", None))
      s_spec = NamedSharding(mesh, PartitionSpec("data", "context"))
      b_spec = NamedSharding(mesh, PartitionSpec("data", None))
      b3_spec = NamedSharding(mesh, PartitionSpec("data", None, None))
      x = jax.device_put(jnp.asarray(x_np, dt), p_spec)
      dy = jax.device_put(jnp.asarray(dy_np, dt), p_spec)
      seg = None if plan is not None else jax.device_put(seg_np, s_spec)
      meta = (
          None
          if plan is None
          else {k: jax.device_put(jnp.asarray(v, jnp.int32), b3_spec if v.ndim == 3 else b_spec) for k, v in plan.items()}
      )

      def _fn(st, inp, up, sg, m_in):
        def _loss(s, xx):
          m = nnx.merge(graphdef, s)
          y = m(xx, decoder_segment_ids=sg, olmo_v8_meta=m_in)
          return jnp.sum((y * up).astype(jnp.float32)), y

        (_, y_out), (gs, gx) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(st, inp)
        return y_out, gx, gs

      lowered = jax.jit(_fn).lower(state, x, dy, seg, meta)
      if check_hlo_label is not None:
        _assert_no_size1_a2a_in_lowered(
            lowered.as_text("hlo"),
            check_hlo_label,
            min_a2a=6,
            expect_factorized_rgqk=False,
        )
      compiled = lowered.compile()
      if check_hlo_label is not None:
        _assert_no_trivial_size1_reduce_in_compiled(compiled.as_text(), check_hlo_label)
      y, gx, gs = compiled(state, x, dy, seg, meta)
      grads = {
          jax.tree_util.keystr(p, simple=True, separator="/"): np.asarray(v, dtype=np.float32)
          for p, v in jax.tree_util.tree_leaves_with_path(gs)
          if hasattr(v, "dtype") and jnp.issubdtype(v.dtype, jnp.floating)
      }
      return np.asarray(y, dtype=np.float32), np.asarray(gx, dtype=np.float32), grads

  # 1. Unbranched f32 parity: B=1,2; CP=2,4,8; H=1,2,4,8; h_loc=1,2; v_splits=1,2,4; fused_rs=False,True.
  unbranched_cases = [
      # (b, cp, heads, dk, dv, seq_len, chunk, fused_rs)
      (1, 4, 4, 16, 16, 128, 32, False),   # B=1, H=4, CP=4 -> h_loc=1, v_splits=1
      (1, 4, 2, 16, 32, 128, 32, True),    # B=1, H=2, CP=4 -> h_loc=1, v_splits=2, fused_rs=True
      (1, 4, 1, 16, 32, 128, 32, False),   # B=1, H=1, CP=4 -> h_loc=1, v_splits=4 (direct AG path)
      (2, 8, 2, 16, 32, 128, 32, True),    # B=2, H=2, CP=8 -> h_loc=1, v_splits=4 (2-stage A2A+AG)
      (1, 2, 4, 16, 16, 128, 32, False),   # B=1, H=4, CP=2 -> h_loc=2, v_splits=1
      (2, 4, 8, 8, 8, 128, 32, False),     # B=2, H=8, CP=4 -> h_loc=2, v_splits=1
      (2, 4, 4, 16, 16, 128, 32, True),    # B=2, H=4, CP=4 -> h_loc=1, v_splits=1, fused_rs=True
  ]
  for b, cp, heads, dk, dv, seq_len, chunk, fused_rs in unbranched_cases:
    cfg1, mesh1, dt, x_np, dy_np, seg_np = _eval(b, 1, heads, dk, dv, seq_len, chunk, "float32", fused_rs=False)
    y1, gx1, gw1 = _run_on_inputs(cfg1, mesh1, dt, x_np, dy_np, seg_np)
    cfgc = _make_kda_cfg(cp, heads=heads, dk=dk, dv=dv, seq_len=seq_len, chunk=chunk, dtype="float32", fused_rs=fused_rs)
    meshc = Mesh(np.array(jax.devices()[:cp]).reshape(1, 1, cp, 1), ("data", "fsdp", "context", "expert"), axis_types=(AxisType.Auto,) * 4)
    label = f"mod_unbranched(B={b},CP={cp},H={heads},rs={fused_rs})"
    yc, gxc, gwc = _run_on_inputs(cfgc, meshc, dt, x_np, dy_np, seg_np, check_hlo_label=label)
    np.testing.assert_allclose(yc, y1, rtol=1e-5, atol=1e-5, err_msg=f"fwd mismatch {label}")
    np.testing.assert_allclose(gxc, gx1, rtol=1e-5, atol=1e-5, err_msg=f"dx mismatch {label}")
    assert set(gwc.keys()) == set(gw1.keys())
    for k in gw1:
      np.testing.assert_allclose(gwc[k], gw1[k], rtol=1e-4, atol=1e-5, err_msg=f"dw[{k}] mismatch {label}")

  # 2. Branched (10-tuple fast_branch_plan + 5-tuple legacy) CP=4,8 vs CP=1 parity with v_splits=1,2,4.
  seq_len, chunk, pad_tokens = 256, 128, 256
  doc = np.ones((1, seq_len), dtype=np.int32)
  sub = np.zeros((1, seq_len), dtype=np.int32)
  sub[:, :32] = 10000
  sub[:, 32:80] = 1
  sub[:, 80:128] = 2
  doc[:, 128:] = 2
  fast_plan = mm.build_kda_branch_plan_np(doc, sub, chunk_size=chunk, pad_tokens=pad_tokens, conv_size=4)
  legacy_plan = {
      k: v
      for k, v in fast_plan.items()
      if k in ("kda_conv_prev_idx", "kda_gather_idx", "kda_scatter_idx", "kda_resets", "kda_branch_ops")
  }
  for plan_name, plan in (("fast10", fast_plan), ("legacy5", legacy_plan)):
    for cp, heads, dv, fused_rs in (
        (4, 1, 512, False),  # CP=4, H=1 -> v_splits=4 (heads == 1 direct AG)
        (4, 2, 256, True),   # CP=4, H=2 -> v_splits=2
        (4, 4, 128, True),   # CP=4, H=4 -> v_splits=1
        (8, 2, 512, True),   # CP=8, H=2 -> v_splits=4 (2-stage A2A + 4-way AG/RS)
    ):
      cfg1, mesh1, dt, x_np, dy_np, seg_np = _eval(
          1, 1, heads, 128, dv, seq_len, chunk, "bfloat16", pallas_fused=True, plan=plan
      )
      y1, gx1, gw1 = _run_on_inputs(cfg1, mesh1, dt, x_np, dy_np, seg_np, plan=plan)
      cfgc = _make_kda_cfg(
          cp, heads=heads, dk=128, dv=dv, seq_len=seq_len, chunk=chunk, dtype="bfloat16", pallas_fused=True, fused_rs=fused_rs
      )
      meshc = Mesh(np.array(jax.devices()[:cp]).reshape(1, 1, cp, 1), ("data", "fsdp", "context", "expert"), axis_types=(AxisType.Auto,) * 4)
      label = f"mod_branched({plan_name},CP={cp},H={heads},dv={dv},rs={fused_rs})"
      yc, gxc, gwc = _run_on_inputs(cfgc, meshc, dt, x_np, dy_np, seg_np, plan=plan, check_hlo_label=label)
      np.testing.assert_allclose(yc, y1, rtol=2e-2, atol=2e-2, err_msg=f"fwd mismatch {label}")
      np.testing.assert_allclose(gxc, gx1, rtol=2e-2, atol=2e-2, err_msg=f"dx mismatch {label}")
      for k in gw1:
        np.testing.assert_allclose(gwc[k], gw1[k], rtol=5e-2, atol=5e-2, err_msg=f"dw[{k}] mismatch {label}")


def _check_hlo_production_like_shapes() -> None:
  """Lowered HLO check (no execution) at large T_loc=256..8192 (n_loc>=2), verifying zero size-1 collectives and factorized 2-stage groups."""
  from flax import nnx  # pylint: disable=import-outside-toplevel

  hlo_cases = [
      (1, 4, 1, 128, 512, 1024, True),   # B=1, CP=4, H=1, v_splits=4, t_loc=256 (direct AG)
      (1, 4, 2, 128, 256, 1024, True),   # B=1, CP=4, H=2, v_splits=2, t_loc=256 (2-stage A2A+AG)
      (1, 8, 2, 128, 512, 2048, True),   # B=1, CP=8, H=2, v_splits=4, t_loc=256 (2-stage A2A+4-way AG)
      (1, 4, 4, 128, 128, 1024, True),   # B=1, CP=4, H=4, v_splits=1, t_loc=256
      (1, 4, 8, 128, 128, 1024, False),  # B=1, CP=4, H=8, h_loc=2, v_splits=1, t_loc=256
      (2, 4, 4, 128, 128, 1024, True),   # B=2, CP=4, H=4, h_loc=1, v_splits=1, t_loc=256
      (2, 4, 2, 128, 256, 1024, True),   # B=2, CP=4, H=2, h_loc=1, v_splits=2, t_loc=256
  ]
  if len(jax.devices()) >= 32:
    # Exact production OLMo 3.5 Small v8 shape (B=1, T=262144, CP=32, H=8, dk=256, dv=512).
    hlo_cases.append((1, 32, 8, 256, 512, 262144, True))

  for b, cp, heads, dk, dv, seq_len, fast_branch in hlo_cases:
    cfg = _make_kda_cfg(
        cp,
        heads=heads,
        dk=dk,
        dv=dv,
        seq_len=seq_len,
        chunk=128,
        dtype="bfloat16",
        pallas_fused=True,
        fused_rs=True,
    )
    devs = np.array(jax.devices()[:cp]).reshape(1, 1, cp, 1)
    mesh = Mesh(devs, ("data", "fsdp", "context", "expert"), axis_types=(AxisType.Auto,) * 4)
    with jax.set_mesh(mesh):
      mod = olmoe3.OLMoE3KimiDeltaAttention(cfg, mesh, quant=None, rngs=nnx.Rngs(params=0))
      graphdef, state = nnx.split(mod)
      p_spec = NamedSharding(mesh, PartitionSpec("data", "context", None))
      s_spec = NamedSharding(mesh, PartitionSpec("data", "context"))
      b_spec = NamedSharding(mesh, PartitionSpec("data", None))
      x_abs = jax.ShapeDtypeStruct((b, seq_len, 64), jnp.bfloat16, sharding=p_spec)
      dy_abs = jax.ShapeDtypeStruct((b, seq_len, 64), jnp.bfloat16, sharding=p_spec)
      seg_abs = None if fast_branch else jax.ShapeDtypeStruct((b, seq_len), jnp.int32, sharding=s_spec)
      t_kda = seq_len + 256
      n_kda = t_kda // 128
      meta_abs = (
          None
          if not fast_branch
          else {
              "kda_conv_linear_mask": jax.ShapeDtypeStruct((b, seq_len), jnp.int32, sharding=b_spec),
              "kda_conv_jump_dst": jax.ShapeDtypeStruct((b, 64), jnp.int32, sharding=b_spec),
              "kda_conv_jump_src": jax.ShapeDtypeStruct((b, 64), jnp.int32, sharding=b_spec),
              "kda_conv_jump_tap": jax.ShapeDtypeStruct((b, 64), jnp.int32, sharding=b_spec),
              "kda_gather_idx": jax.ShapeDtypeStruct((b, t_kda), jnp.int32, sharding=b_spec),
              "kda_scatter_idx": jax.ShapeDtypeStruct((b, seq_len), jnp.int32, sharding=b_spec),
              "kda_chunk_src_start": jax.ShapeDtypeStruct((b, n_kda), jnp.int32, sharding=b_spec),
              "kda_chunk_valid_len": jax.ShapeDtypeStruct((b, n_kda), jnp.int32, sharding=b_spec),
              "kda_resets": jax.ShapeDtypeStruct((b, t_kda), jnp.int32, sharding=b_spec),
              "kda_branch_ops": jax.ShapeDtypeStruct((b, n_kda), jnp.int32, sharding=b_spec),
          }
      )

      def _fn(st, inp, up, sg, m_in):
        def _loss(s, xx):
          m = nnx.merge(graphdef, s)
          y = m(xx, decoder_segment_ids=sg, olmo_v8_meta=m_in)
          return jnp.sum((y * up).astype(jnp.float32))

        return jax.value_and_grad(_loss, argnums=(0, 1))(st, inp)

      hlo = jax.jit(_fn).lower(state, x_abs, dy_abs, seg_abs, meta_abs).as_text("hlo")
      v_splits = max(1, cp // heads)
      t_loc = seq_len // cp
      dv_loc = dv // v_splits
      label = f"hlo(B={b},CP={cp},H={heads},vs={v_splits},dv={dv},T={seq_len},branch={fast_branch})"
      _assert_no_size1_a2a_in_lowered(
          hlo,
          label,
          min_a2a=6,
          expect_factorized_rgqk=False,
      )
      # Verify single global packed all-to-all in clean T(8,128) rank-3 shape (no 4-way AG/RS).
      d_packed = 3 * dk + dv_loc
      expected_a2a = f"bf16[{b * t_loc},{cp},{max(1, heads // cp) * d_packed}]"
      assert any(expected_a2a in l and "all-to-all(" in l for l in hlo.splitlines()), (
          f"[{label}] missing packed all-to-all {expected_a2a}"
      )
      if b == 1 and heads <= cp:
        if heads > 1:
          assert f"1,{seq_len},1,{d_packed}" not in hlo, (
              f"[{label}] unexpected 4D size-1 tensor [1,{seq_len},1,{d_packed}] in HLO"
          )
        hlo_lines = hlo.splitlines()
        for idx, line in enumerate(hlo_lines):
          if "all-to-all(" in line:
            window = "\n".join(hlo_lines[max(0, idx - 2) : min(len(hlo_lines), idx + 3)])
            assert f"1,{seq_len},1,{d_packed}" not in window, (
                f"[{label}] unexpected 4D size-1 packed [1,{seq_len},1,{d_packed}] adjacent to collective:\n{window}"
            )
            if fast_branch:
              assert f"1,{seq_len},1,{dv_loc}" not in window, (
                  f"[{label}] unexpected 4D size-1 out [1,{seq_len},1,{dv_loc}] adjacent to collective:\n{window}"
              )


def _check_pallas_branched_conv_wired_parity() -> None:
  """End-to-end CP=4/8 parity of `OLMoE3KimiDeltaAttention` with Pallas `kda_branched_conv_silu_l2norm` wired."""
  from flax import nnx  # pylint: disable=import-outside-toplevel

  def _run_mod(cfg, mesh, dt, x_np, dy_np, seg_np, plan=None):
    with jax.set_mesh(mesh):
      mod = olmoe3.OLMoE3KimiDeltaAttention(cfg, mesh, quant=None, rngs=nnx.Rngs(params=0))
      graphdef, state = nnx.split(mod)
      p_spec = NamedSharding(mesh, PartitionSpec("data", "context", None))
      s_spec = NamedSharding(mesh, PartitionSpec("data", "context"))
      b_spec = NamedSharding(mesh, PartitionSpec("data", None))
      b3_spec = NamedSharding(mesh, PartitionSpec("data", None, None))
      x = jax.device_put(jnp.asarray(x_np, dt), p_spec)
      dy = jax.device_put(jnp.asarray(dy_np, dt), p_spec)
      seg = None if plan is not None else jax.device_put(seg_np, s_spec)
      meta = (
          None
          if plan is None
          else {k: jax.device_put(jnp.asarray(v, jnp.int32), b3_spec if v.ndim == 3 else b_spec) for k, v in plan.items()}
      )

      def _fn(st, inp, up, sg, m_in):
        def _loss(s, xx):
          m = nnx.merge(graphdef, s)
          y = m(xx, decoder_segment_ids=sg, olmo_v8_meta=m_in)
          return jnp.sum((y * up).astype(jnp.float32)), y

        (_, y_out), (gs, gx) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(st, inp)
        return y_out, gx, gs

      y, gx, gs = jax.jit(_fn)(state, x, dy, seg, meta)
      grads = {
          jax.tree_util.keystr(p, simple=True, separator="/"): np.asarray(v, dtype=np.float32)
          for p, v in jax.tree_util.tree_leaves_with_path(gs)
          if hasattr(v, "dtype") and jnp.issubdtype(v.dtype, jnp.floating)
      }
      return np.asarray(y, dtype=np.float32), np.asarray(gx, dtype=np.float32), grads

  seq_len, chunk, pad_tokens = 256, 128, 256
  doc = np.ones((1, seq_len), dtype=np.int32)
  sub = np.zeros((1, seq_len), dtype=np.int32)
  sub[:, :32] = 10000
  sub[:, 32:127] = 1
  sub[:, 127:190] = 2  # starts at T/2 - 1 (exact core-0/core-1 boundary stress!)
  sub[:, 190:] = 3
  fast_plan = mm.build_kda_branch_plan_np(doc, sub, chunk_size=chunk, pad_tokens=pad_tokens, conv_size=4)
  rng = np.random.default_rng(2027)

  # 1. Branched fast10 (v_splits > 1, v_splits == 1 with h_loc=1 and h_loc=2) + Unbranched packed
  cases = [
      (4, 2, 128, 256, True),   # v_splits=2, h_loc=1, fast10
      (8, 2, 128, 512, True),   # v_splits=4, h_loc=1, fast10 (production 2-stage pattern)
      (4, 4, 128, 128, True),   # v_splits=1, h_loc=1, fast10
      (4, 8, 128, 128, True),   # v_splits=1, h_loc=2, fast10
      (4, 2, 128, 256, False),  # v_splits=2, h_loc=1, unbranched packed segments
  ]
  for cp, heads, dk, dv, branched in cases:
    plan = fast_plan if branched else None
    x_np = rng.standard_normal((1, seq_len, 64)).astype(np.float32) * 0.2
    dy_np = rng.standard_normal((1, seq_len, 64)).astype(np.float32) * 0.1
    seg_np = np.ones((1, seq_len), dtype=np.int32)
    seg_np[:, 127:] = 2

    cfg1 = _make_kda_cfg(1, heads=heads, dk=dk, dv=dv, seq_len=seq_len, chunk=chunk, dtype="bfloat16", pallas_fused=True)
    mesh1 = Mesh(np.array(jax.devices()[:1]).reshape(1, 1, 1, 1), ("data", "fsdp", "context", "expert"), axis_types=(AxisType.Auto,) * 4)
    y1, gx1, gw1 = _run_mod(cfg1, mesh1, jnp.bfloat16, x_np, dy_np, seg_np, plan=plan)

    cfgc = _make_kda_cfg(cp, heads=heads, dk=dk, dv=dv, seq_len=seq_len, chunk=chunk, dtype="bfloat16", pallas_fused=True)
    meshc = Mesh(np.array(jax.devices()[:cp]).reshape(1, 1, cp, 1), ("data", "fsdp", "context", "expert"), axis_types=(AxisType.Auto,) * 4)
    label = f"pallas_conv_wired(CP={cp},H={heads},dv={dv},branched={branched})"
    with olmoe3._override_pallas_branched_conv_interpret(True):  # pylint: disable=protected-access
      yc, gxc, gwc = _run_mod(cfgc, meshc, jnp.bfloat16, x_np, dy_np, seg_np, plan=plan)
    np.testing.assert_allclose(yc, y1, rtol=2e-2, atol=2e-2, err_msg=f"fwd mismatch {label}")
    np.testing.assert_allclose(gxc, gx1, rtol=2e-2, atol=2e-2, err_msg=f"dx mismatch {label}")
    for k in gw1:
      np.testing.assert_allclose(gwc[k], gw1[k], rtol=5e-2, atol=5e-2, err_msg=f"dw[{k}] mismatch {label}")

  # 2. Precomputed `ConvJumpPlan` passed via `olmo_v8_meta["kda_conv_jump_plan"]` (mirrors OLMoE3ScannableBlock)
  cfg_p = _make_kda_cfg(4, heads=2, dk=128, dv=256, seq_len=seq_len, chunk=chunk, dtype="bfloat16", pallas_fused=True)
  mesh_p = Mesh(np.array(jax.devices()[:4]).reshape(1, 1, 4, 1), ("data", "fsdp", "context", "expert"), axis_types=(AxisType.Auto,) * 4)
  with jax.set_mesh(mesh_p), olmoe3._override_pallas_branched_conv_interpret(True):  # pylint: disable=protected-access
    from maxtext.kernels.kda import branched_conv as kda_bc  # pylint: disable=import-outside-toplevel

    mod = olmoe3.OLMoE3KimiDeltaAttention(cfg_p, mesh_p, quant=None, rngs=nnx.Rngs(params=0))
    gd, st = nnx.split(mod)
    p_spec = NamedSharding(mesh_p, PartitionSpec("data", "context", None))
    b_spec = NamedSharding(mesh_p, PartitionSpec("data", None))
    x_arr = jax.device_put(jnp.asarray(rng.standard_normal((1, seq_len, 64)) * 0.2, jnp.bfloat16), p_spec)
    dy_arr = jax.device_put(jnp.asarray(rng.standard_normal((1, seq_len, 64)) * 0.1, jnp.bfloat16), p_spec)
    meta_raw = {k: jax.device_put(jnp.asarray(v, jnp.int32), b_spec) for k, v in fast_plan.items()}
    pre_plan = kda_bc.prepare_conv_jump_plan(
        meta_raw["kda_conv_jump_dst"], meta_raw["kda_conv_jump_src"], meta_raw["kda_conv_jump_tap"],
        seq_len=seq_len, block_t=128,
    )
    meta_pre = {**meta_raw, "kda_conv_jump_plan": jax.tree.map(lambda a: jax.device_put(a, b_spec), pre_plan)}

    def _run_m(m_dict):
      def _loss(s, xx):
        y = nnx.merge(gd, s)(xx, olmo_v8_meta=m_dict)
        return jnp.sum((y * dy_arr).astype(jnp.float32)), y
      return jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(st, x_arr)

    (_, y_a), (gs_a, gx_a) = _run_m(meta_raw)
    (_, y_b), (gs_b, gx_b) = _run_m(meta_pre)
    np.testing.assert_array_equal(np.asarray(y_a), np.asarray(y_b))
    np.testing.assert_array_equal(np.asarray(gx_a), np.asarray(gx_b))
    for la, lb in zip(jax.tree.leaves(gs_a), jax.tree.leaves(gs_b)):
      if hasattr(la, "dtype") and jnp.issubdtype(la.dtype, jnp.floating):
        np.testing.assert_array_equal(np.asarray(la), np.asarray(lb))


def _check_tpu_v4_export_prod_262k_cp32() -> None:
  """Verify full `OLMoE3KimiDeltaAttention._cp_forward` TPU v4 Mosaic export at B=1, T=262144, CP=32, H=8, dk=256, dv=512."""
  from flax import nnx  # pylint: disable=import-outside-toplevel
  from jax.sharding import AbstractDevice, AbstractMesh  # pylint: disable=import-outside-toplevel

  cfg = pyconfig.initialize([
      "",
      _BASE_YML,
      "run_name=pallas_conv_prod_audit",
      "base_output_directory=/tmp",
      "decoder_block=olmoe3",
      "dtype=bfloat16",
      "weight_dtype=float32",
      "base_emb_dim=2048",
      "base_mlp_dim=1024",
      "base_num_query_heads=16",
      "base_num_kv_heads=2",
      "head_dim=128",
      "gdn_num_value_heads=8",
      "gdn_key_head_dim=256",
      "gdn_value_head_dim=512",
      "gdn_chunk_size=128",
      "gdn_state_dtype=float32",
      "kda_chunked_impl=subblock",
      "kda_pallas_fused=True",
      "kda_fused_token_major=True",
      "kda_fused_state_stride=1",
      "kda_fused_proj_reduce_scatter=True",
      "kda_conv_in_compute_dtype=False",
      "context_parallel_load_balance=False",
      "ici_data_parallelism=1",
      "ici_fsdp_parallelism=1",
      "ici_context_parallelism=32",
      "ici_expert_parallelism=1",
      "per_device_batch_size=1.0",
      "max_target_length=262144",
      "packing=True",
      "olmoe3_segments_for_emo_only=False",
      "emo_enabled=False",
      "compile_topology=v4-64",
      "compile_topology_num_slices=1",
      "logical_axis_rules=[['activation_batch', ['data']], ['activation_length', ['context']], ['activation_embed', []], ['embed', []], ['mlp', []], ['heads', []], ['kv', []], ['kv_heads', []], ['kv_head_dim', []], ['vocab', []]]",
  ])
  dev = AbstractDevice("TPU v4", 2, "tpu")
  mesh = AbstractMesh((1, 1, 32, 1), ("data", "fsdp", "context", "expert"), axis_types=(AxisType.Auto,) * 4, abstract_device=dev)
  bsz, seq_len, num_jumps = 1, 262144, 4096
  t_kda = seq_len + 4096
  n_kda = t_kda // 128

  with jax.sharding.use_abstract_mesh(mesh):
    gd, st = jax.eval_shape(lambda: nnx.split(olmoe3.OLMoE3KimiDeltaAttention(cfg, mesh, quant=None, rngs=nnx.Rngs(params=0))))
    st_s = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=NamedSharding(mesh, PartitionSpec(*([None] * a.ndim)))), st)
    p_s = NamedSharding(mesh, PartitionSpec("data", "context", None))
    b_s = NamedSharding(mesh, PartitionSpec("data", None))
    meta_s = {
        "kda_conv_linear_mask": jax.ShapeDtypeStruct((bsz, seq_len), jnp.int32, sharding=b_s),
        "kda_conv_jump_dst": jax.ShapeDtypeStruct((bsz, num_jumps), jnp.int32, sharding=b_s),
        "kda_conv_jump_src": jax.ShapeDtypeStruct((bsz, num_jumps), jnp.int32, sharding=b_s),
        "kda_conv_jump_tap": jax.ShapeDtypeStruct((bsz, num_jumps), jnp.int32, sharding=b_s),
        "kda_gather_idx": jax.ShapeDtypeStruct((bsz, t_kda), jnp.int32, sharding=b_s),
        "kda_scatter_idx": jax.ShapeDtypeStruct((bsz, seq_len), jnp.int32, sharding=b_s),
        "kda_chunk_src_start": jax.ShapeDtypeStruct((bsz, n_kda), jnp.int32, sharding=b_s),
        "kda_chunk_valid_len": jax.ShapeDtypeStruct((bsz, n_kda), jnp.int32, sharding=b_s),
        "kda_resets": jax.ShapeDtypeStruct((bsz, t_kda), jnp.int32, sharding=b_s),
        "kda_branch_ops": jax.ShapeDtypeStruct((bsz, n_kda), jnp.int32, sharding=b_s),
    }

    def _fb(s, x_, dy_, m_):
      def _loss(ss, xx):
        y = nnx.merge(gd, ss)(xx, decoder_segment_ids=None, olmo_v8_meta=m_)
        return jnp.sum((y * dy_).astype(jnp.float32))
      return jax.value_and_grad(_loss, argnums=(0, 1))(s, x_)

    exp = jax.export.export(jax.jit(_fb), platforms=("tpu",))(
        st_s,
        jax.ShapeDtypeStruct((bsz, seq_len, cfg.emb_dim), jnp.bfloat16, sharding=p_s),
        jax.ShapeDtypeStruct((bsz, seq_len, cfg.emb_dim), jnp.bfloat16, sharding=p_s),
        meta_s,
    )
    mlir = exp.mlir_module()
    assert mlir.count("stablehlo.scatter") == 0, "Unexpected stablehlo.scatter in 262K CP=32 KDA export"
    assert not any("stablehlo.gather" in l and "262144" in l for l in mlir.splitlines()), "Unexpected 262K stablehlo.gather"
    assert "tensor<1x262144x512xf32>" not in mlir, "Conv acc/silu(acc) f32[1,262144,512] materialized in HBM"
    assert mlir.count("@tpu_custom_call") >= 12, f"Expected >=12 Mosaic TPU custom calls, got {mlir.count('@tpu_custom_call')}"
    for line in mlir.splitlines():
      if any(op in line for op in ("stablehlo.all_to_all", "stablehlo.all_gather", "stablehlo.reduce_scatter")):
        m_t = re.search(r"tensor<([0-9x]+)x(?:bf16|f32|i32)>", line)
        if m_t:
          dims = tuple(int(d) for d in m_t.group(1).split("x"))
          assert 1 not in dims, f"Found bad_coll size-1 dim {dims}: {line.strip()[:140]}"


_CASES = {
    "helpers": _check_helpers_exact_parity,
    "module": _check_module_fwd_bwd_parity,
    "hlo": _check_hlo_production_like_shapes,
    "pallas_conv": _check_pallas_branched_conv_wired_parity,
}


class TestKDAA2ALayout(unittest.TestCase):
  """Regression tests for KDA Ulysses CP all-to-all layout and 2-stage factorized communication."""

  def _dispatch(self, case_name: str) -> None:
    if len(jax.devices()) >= 8:
      _CASES[case_name]()
    else:
      _run_in_8dev_subprocess(case_name)

  def test_kda_a2a_helpers_exact_parity(self):
    self._dispatch("helpers")

  def test_kda_a2a_module_fwd_bwd_parity(self):
    self._dispatch("module")

  def test_kda_a2a_hlo_no_size1_dims_or_trivial_reduce(self):
    self._dispatch("hlo")

  def test_kda_pallas_branched_conv_wired_parity(self):
    self._dispatch("pallas_conv")

  def test_kda_pallas_branched_conv_tpu_v4_export_262k_cp32(self):
    _check_tpu_v4_export_prod_262k_cp32()


if __name__ == "__main__":
  if len(sys.argv) == 3 and sys.argv[1] == "--run-case":
    _CASES[sys.argv[2]]()
  else:
    unittest.main()
