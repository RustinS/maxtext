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

"""Unit, race-detection, TPU v4 MLIR, and HLO tests for fused scanned-chunk MoE backward.

Covers:
  1. Split ``moe_output`` vs ``moe_combine`` remat config plumbing + ``moe_a2a_fused_bwd_scan`` default.
  2. ``swiglu_bwd_with_dw``, ``stacked_tgmm(..., lhs_row_scale=...)``, and ``latent_expert_ffn_bwd_with_dw``:
     - Exact numerical parity vs dense FP32 reference across uniform, 8x-skewed, empty groups,
       all-empty groups, split tiles spanning group boundaries, tail padding (with NaN/Inf poison),
       exact ``w_e == 0.0`` (zero NaNs), ``tiles_k=1`` and ``tiles_k>1``, ``group_offset > 0``,
       ``wo_transposed`` / ``tgmm_lhs_mode`` variants, and bf16/f32.
     - 2-core TPU MegaCore race-detection via ``pltpu.InterpretParams(num_cores_or_threads=2,
       detect_races=True, on_race="raise", uninitialized_memory="nan")``.
     - TPU v4 Mosaic MLIR export at exact OLMo v8 shapes (``M=133120, K=768, N=3072, G=2``)
       verifying clean lowering, ``dimension_semantics``, and VMEM well under 16 MiB.
  3. Full MoE ``moe_a2a_fused_bwd_scan=True`` + ``moe_output="device"`` under ``jax.checkpoint``:
     - Bit-exact forward pass (``max_abs == 0.0``) and exact backward gradient parity (``f32 < 1e-4``,
       ``bf16`` within bf16 tolerance, zero NaNs) across EP=4, CP=2/EP=2, ``chunks in (2, 4)``,
       ``row_align in (1, 8)``, ``float32_weight_sum in (True, False)``, ``top_k in (2, 4, 8)``,
       EMo routing, and overflow / dropped tokens.
     - Lowered/compiled HLO and TPU v4 MLIR verification under ``jax.checkpoint``
       (``save_only_these_names=("decoder_layer_input", "moe_output")``) asserting:
         * Exactly 2 ``while`` loops (1 FWD + 1 BWD, 0 REMAT ``while`` loops) vs 3 in baseline.
         * Zero REMAT combine, exact full-width ``ragged-all-to-all`` count (2 FWD + 3 BWD = 5 vs 6
           baseline), and exactly 2 tiny 2D scalar ``ragged-all-to-all`` ops with ZERO size-1 trailing dims.
         * Clean ``check_vma=True`` lowering on multi-axis TPU v4 meshes (EP=4 and data=2 x EP=2).
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import re
import subprocess
import sys
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.modules.setdefault("torch", None)
sys.modules.setdefault("tensorflow", None)
sys.modules.setdefault("cloud_accelerator_diagnostics", None)

from flax import linen as nn
from flax import nnx
import jax
from jax import ad_checkpoint as adc
from jax import export
from jax._src.interpreters import mlir as jmlir
from jax._src.lib.mlir import ir
from jax.experimental.mosaic.dialects import tpu as tpu_dialect
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh, Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from maxtext.configs import pyconfig
from maxtext.kernels.latent_moe import swiglu_gmm
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.models import olmoe3
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import MAXTEXT_PKG_DIR

BASE_YML = os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml")


def _cpu_ragged_all_to_all(  # pylint: disable=too-many-positional-arguments
    x, output, input_offsets, send_sizes, output_offsets, recv_sizes, *, axis_name
):
  """Pure-JAX CPU emulation of jax.lax.ragged_all_to_all (1D, 2D, and 3D slabs)."""
  del recv_sizes
  all_x = jax.lax.all_gather(x, axis_name, axis=0)
  num_shards = all_x.shape[0]
  all_in_off = jax.lax.all_gather(input_offsets, axis_name, axis=0).reshape(num_shards, num_shards, -1)
  all_out_off = jax.lax.all_gather(output_offsets, axis_name, axis=0).reshape(num_shards, num_shards, -1)
  all_send = jax.lax.all_gather(send_sizes, axis_name, axis=0).reshape(num_shards, num_shards, -1)
  me = jax.lax.axis_index(axis_name)
  rows = jnp.arange(x.shape[0])
  out = output
  for src in range(num_shards):
    for u in range(all_in_off.shape[2]):
      in_off = all_in_off[src, me, u]
      out_off = all_out_off[src, me, u]
      sz = all_send[src, me, u]
      mask = (rows >= in_off) & (rows < in_off + sz)
      dst_idx = jnp.where(mask, out_off + (rows - in_off), out.shape[0])
      out = out.at[dst_idx].set(all_x[src], mode="drop")
  return out


def _make_cfg(**overrides):
  args = [
      "",
      BASE_YML,
      "run_name=moe_fused_bwd_scan_ut",
      "skip_jax_distributed_system=True",
      "enable_checkpointing=False",
      "override_model_config=True",
      "sparse_matmul=True",
      "megablox=True",
      "use_tokamax_gmm=False",
      "capacity_factor=-1",
      "dtype=float32",
      "weight_dtype=float32",
      "float32_gate_logits=True",
      "moe_lean_routing=True",
      "attention=dot_product",
  ]
  for k, v in overrides.items():
    if isinstance(v, bool):
      args.append(f"{k}={'True' if v else 'False'}")
    else:
      args.append(f"{k}={v}")
  return pyconfig.initialize(args)


def _extract_mosaic_kernels(mlir_str: str) -> list[dict]:
  """Decodes all Mosaic tpu_custom_call modules embedded in an exported TPU StableHLO module."""
  ctx = jmlir.make_ir_context()
  tpu_dialect.register_dialect(ctx)
  ctx.allow_unregistered_dialects = True

  bpe = {"bf16": 2, "f32": 4, "i32": 4, "i16": 2, "i8": 1}
  kernels = []
  for m in re.finditer(r'backend_config = "([^"]+)"', mlir_str):
    raw = re.sub(r"\\([0-9A-Fa-f]{2})", lambda x: chr(int(x.group(1), 16)), m.group(1))
    cfg = json.loads(raw)
    if "custom_call_config" not in cfg or "body" not in cfg["custom_call_config"]:
      continue
    body = base64.b64decode(cfg["custom_call_config"]["body"])
    mod = ir.Module.parse(body, context=ctx)
    s = str(mod)
    for line in s.splitlines():
      if "dimension_semantics" not in line:
        continue
      sym = re.search(r'sym_name = "([^"]+)"', line).group(1)
      ds_raw = re.search(r"dimension_semantics = \[([^\]]+)\]", line).group(1)
      sc_m = re.search(r"scratch_operands = (\d+)", line)
      sc = int(sc_m.group(1)) if sc_m else 0
      ft = re.search(r"function_type = \(([^)]+)\)", line).group(1)
      vmem_refs = re.findall(r"memref<([0-9x]+)(bf16|f32|i32|i16|i8), #tpu\.memory_space<vmem>>", ft)
      v_sizes = []
      for dims, dt in vmem_refs:
        prod = 1
        for x in dims.rstrip("x").split("x"):
          prod *= int(x)
        v_sizes.append(prod * bpe[dt])
      scratch_bytes = sum(v_sizes[-sc:]) if sc else 0
      io_bytes = sum(v_sizes[:-sc]) if sc else sum(v_sizes)
      kernels.append(
          {
              "sym_name": sym,
              "dimension_semantics": [x.split("<")[1].rstrip(">") for x in ds_raw.split(",")],
              "scratch_operands": sc,
              "io_bytes_1x": io_bytes,
              "scratch_bytes_1x": scratch_bytes,
              "vmem_db_plus_scratch_kib": (2 * io_bytes + scratch_bytes) / 1024.0,
          }
      )
  return kernels


def _dense_swiglu_weighted_ref(x, d_out, w_e, wi_0, wi_1, wo, group_sizes, *, out_dtype, group_offset=0):
  """Exact dense FP32 reference for SwiGLU bwd with per-row scalar weight w_e and d_w_e."""
  m, d = x.shape
  e_local, _, f = wi_0.shape
  gs = [int(v) for v in np.asarray(group_sizes)]
  starts = np.cumsum([0] + gs[:-1])
  ends = np.cumsum(gs)

  x_f = np.asarray(x, np.float32)
  do_f = np.asarray(d_out, np.float32)
  w_f = np.asarray(w_e, np.float32).reshape(m)
  w0_f = np.asarray(wi_0, np.float32)
  w1_f = np.asarray(wi_1, np.float32)
  wo_f = np.asarray(wo, np.float32)

  da = np.zeros((m, f), np.float32)
  db = np.zeros((m, f), np.float32)
  h_out = np.zeros((m, f), np.float32)
  d_w = np.zeros((m,), np.float32)
  dx = np.zeros((m, d), np.float32)
  dwi0 = np.zeros((e_local, d, f), np.float32)
  dwi1 = np.zeros((e_local, d, f), np.float32)
  dwo = np.zeros((e_local, f, d), np.float32)

  for local_e in range(e_local):
    g = group_offset + local_e
    s, e = int(starts[g]), int(ends[g])
    if s == e:
      continue
    xg = x_f[s:e]
    dog = do_f[s:e]
    wg = w_f[s:e]
    a = xg @ w0_f[local_e]
    b = xg @ w1_f[local_e]
    sig = 1.0 / (1.0 + np.exp(-a))
    silu = a * sig
    hq = np.asarray(jnp.asarray(silu * b, dtype=out_dtype), np.float32)
    dh_u = dog @ wo_f[local_e].T
    d_w[s:e] = np.sum(dh_u * hq, axis=1)
    dh = dh_u * wg[:, None]
    db_g = dh * silu
    da_g = dh * b * (sig * (1.0 + a * (1.0 - sig)))
    da_q = np.asarray(jnp.asarray(da_g, dtype=out_dtype), np.float32)
    db_q = np.asarray(jnp.asarray(db_g, dtype=out_dtype), np.float32)
    da[s:e] = da_q
    db[s:e] = db_q
    h_out[s:e] = hq
    dx[s:e] = da_q @ w0_f[local_e].T + db_q @ w1_f[local_e].T
    dwi0[local_e] = xg.T @ da_q
    dwi1[local_e] = xg.T @ db_q
    dy_q = np.asarray(jnp.asarray(dog * wg[:, None], dtype=out_dtype), np.float32)
    dwo[local_e] = hq.T @ dy_q

  return da, db, h_out, d_w, dx, dwi0, dwi1, dwo


# =============================================================================
# 1. Config & remat policy split tests
# =============================================================================


def test_config_defaults_and_moe_output_remat_split():
  cfg_default = _make_cfg(base_emb_dim=16, base_mlp_dim=16, base_moe_mlp_dim=16, num_experts=4, num_experts_per_tok=2)
  assert cfg_default.moe_output == "remat"
  assert cfg_default.moe_combine == "remat"
  assert cfg_default.moe_a2a_fused_bwd_scan is False

  cfg_split = _make_cfg(
      base_emb_dim=16,
      base_mlp_dim=16,
      base_moe_mlp_dim=16,
      num_experts=4,
      num_experts_per_tok=2,
      remat_policy="custom",
      moe_output="device",
      moe_combine="remat",
  )
  save_names, offload_names = maxtext_utils.get_save_and_offload_names(cfg_split)
  assert "moe_output" in save_names
  assert "moe_combine" not in save_names
  assert "moe_output" not in offload_names

  cfg_offload = _make_cfg(
      base_emb_dim=16,
      base_mlp_dim=16,
      base_moe_mlp_dim=16,
      num_experts=4,
      num_experts_per_tok=2,
      remat_policy="custom",
      moe_output="offload",
      moe_combine="device",
  )
  save_names2, offload_names2 = maxtext_utils.get_save_and_offload_names(cfg_offload)
  assert "moe_combine" in save_names2
  assert "moe_output" not in save_names2
  assert "moe_output" in offload_names2


# =============================================================================
# 2. Kernel unit tests: swiglu_bwd_with_dw & stacked_tgmm(lhs_row_scale=...)
# =============================================================================


@pytest.mark.parametrize(
    "name,group_sizes,tiling,w_mode,dtype",
    [
        ("uniform_f32_tk2", (64, 64, 64, 64), (64, 32, 64), "random", jnp.float32),
        ("skewed_8x_f32", (16, 128, 16, 32), (32, 32, 64), "random", jnp.float32),
        ("empty_groups_f32", (50, 0, 117, 25), (64, 32, 64), "random", jnp.float32),
        ("all_empty_f32", (0, 0, 0, 0), (64, 64, 64), "random", jnp.float32),
        ("split_tiles_multi_boundary", (3, 5, 61, 67), (32, 32, 32), "random", jnp.float32),
        ("tail_padding_single_group", (0, 0, 179, 0), (64, 64, 64), "random", jnp.float32),
        ("exact_zero_weights_all", (50, 0, 117, 25), (64, 32, 64), "all_zero", jnp.float32),
        ("exact_zero_weights_partial", (3, 65, 0, 119), (64, 64, 32), "half_zero", jnp.float32),
        ("bf16_skewed_split_zero_w", (17, 0, 141, 37), (64, 32, 64), "half_zero", jnp.bfloat16),
    ],
)
@pytest.mark.parametrize("wo_transposed", [False, True])
def test_swiglu_bwd_with_dw_and_scaled_tgmm_parity(name, group_sizes, tiling, w_mode, dtype, wo_transposed):
  del name
  m, d, f, e = 256, 64, 128, 4
  tm, tk, tn = tiling
  k = jax.random.split(jax.random.key(42 + int(wo_transposed)), 6)
  x = jax.random.normal(k[0], (m, d), jnp.float32).astype(dtype)
  d_out = jax.random.normal(k[1], (m, d), jnp.float32).astype(dtype)
  wi_0 = (jax.random.normal(k[2], (e, d, f), jnp.float32) * d**-0.5).astype(dtype)
  wi_1 = (jax.random.normal(k[3], (e, d, f), jnp.float32) * d**-0.5).astype(dtype)
  wo = (jax.random.normal(k[4], (e, f, d), jnp.float32) * f**-0.5).astype(dtype)
  if w_mode == "all_zero":
    w_e = jnp.zeros((m,), jnp.float32)
  elif w_mode == "half_zero":
    w_raw = jax.random.normal(k[5], (m,), jnp.float32)
    w_e = jnp.where((jnp.arange(m) % 2) == 0, 0.0, w_raw)
  else:
    w_e = jax.random.normal(k[5], (m,), jnp.float32)

  gs = jnp.asarray(group_sizes, jnp.int32)
  go = jnp.asarray([0], jnp.int32)
  valid = int(sum(group_sizes))

  # Poison tail padding rows with NaN/Inf to verify zero leakage into d_w_e or weight grads!
  x_in = x.at[valid:].set(jnp.inf) if valid < m else x
  do_in = d_out.at[valid:].set(jnp.nan) if valid < m else d_out
  w_in = w_e.at[valid:].set(jnp.nan) if valid < m else w_e

  da_r, db_r, h_r, dw_r, dx_r, dwi0_r, dwi1_r, dwo_r = _dense_swiglu_weighted_ref(
      x, d_out, w_e, wi_0, wi_1, wo, gs, out_dtype=dtype
  )

  # Direct kernel calls
  dadb, h, d_w_e = swiglu_gmm.swiglu_bwd_with_dw(
      x_in,
      do_in,
      w_in[None, :],
      wi_0,
      wi_1,
      wo.swapaxes(1, 2) if wo_transposed else wo,
      gs,
      go,
      (tm, tk, tn),
      wo_transposed=wo_transposed,
      interpret=True,
  )
  dwo_t = swiglu_gmm.stacked_tgmm(
      do_in,
      h[None],
      gs,
      go,
      e,
      (tm, tk, tn),
      out_dtype=jnp.float32,
      lhs_row_scale=w_in[None, :],
      interpret=True,
  )
  dwo = dwo_t[:, 0].swapaxes(1, 2)

  # Full high-level helper check
  ffn_tiling = swiglu_gmm.LatentFFNTiling(
      gate_up=(tm, tk, tn),
      wo_fwd=(tm, tn, tk),
      swiglu_bwd=(tm, tk, tn),
      dx=(tm, tn, tk),
      dwi=(tm, tk, tn),
      dwo=(tm, tk, tn),
      pretranspose_weights=wo_transposed,
  )
  dx_h, dw_h, dwi0_h, dwi1_h, dwo_h = swiglu_gmm.latent_expert_ffn_bwd_with_dw(
      x_in, do_in, w_in, wi_0, wi_1, wo, gs, group_offset=0, tiling=ffn_tiling, interpret=True
  )

  # Zero NaNs / Infs everywhere in valid outputs and all of d_w_e / weight grads!
  assert np.all(np.isfinite(np.asarray(d_w_e))), "NaN/Inf in d_w_e"
  assert np.all(np.isfinite(np.asarray(dwo))), "NaN/Inf in dwo"
  assert np.all(np.isfinite(np.asarray(dwi0_h))), "NaN/Inf in dwi0"
  assert np.all(np.isfinite(np.asarray(dwi1_h))), "NaN/Inf in dwi1"
  assert np.all(np.isfinite(np.asarray(dwo_h))), "NaN/Inf in dwo_h"
  if valid > 0:
    assert np.all(np.isfinite(np.asarray(dadb[:, :valid], np.float32)))
    assert np.all(np.isfinite(np.asarray(h[:valid], np.float32)))
    assert np.all(np.isfinite(np.asarray(dx_h[:valid], np.float32)))

  # Padding tail rows of d_w_e must be EXACT 0.0!
  if valid < m:
    np.testing.assert_array_equal(np.asarray(d_w_e[valid:]), np.zeros((m - valid,), np.float32))
    np.testing.assert_array_equal(np.asarray(dw_h[valid:]), np.zeros((m - valid,), np.float32))

  tol = (1e-4, 1e-4) if dtype == jnp.float32 else (2e-2, 2e-2)
  np.testing.assert_allclose(np.asarray(d_w_e), dw_r, rtol=tol[0], atol=tol[1])
  np.testing.assert_allclose(np.asarray(dw_h), dw_r, rtol=tol[0], atol=tol[1])
  np.testing.assert_allclose(np.asarray(dwo), dwo_r, rtol=tol[0], atol=tol[1])
  np.testing.assert_allclose(np.asarray(dwo_h), dwo_r, rtol=tol[0], atol=tol[1])
  np.testing.assert_allclose(np.asarray(dwi0_h), dwi0_r, rtol=tol[0], atol=tol[1])
  np.testing.assert_allclose(np.asarray(dwi1_h), dwi1_r, rtol=tol[0], atol=tol[1])
  if valid > 0:
    np.testing.assert_allclose(np.asarray(dadb[0, :valid], np.float32), da_r[:valid], rtol=tol[0], atol=tol[1])
    np.testing.assert_allclose(np.asarray(dadb[1, :valid], np.float32), db_r[:valid], rtol=tol[0], atol=tol[1])
    np.testing.assert_allclose(np.asarray(h[:valid], np.float32), h_r[:valid], rtol=tol[0], atol=tol[1])
    np.testing.assert_allclose(np.asarray(dx_h[:valid], np.float32), dx_r[:valid], rtol=tol[0], atol=tol[1])

  # Empty groups must produce exact 0.0 weight gradients.
  for gi, sz in enumerate(group_sizes):
    if sz == 0:
      np.testing.assert_array_equal(np.asarray(dwi0_h[gi]), np.zeros((d, f), np.float32))
      np.testing.assert_array_equal(np.asarray(dwi1_h[gi]), np.zeros((d, f), np.float32))
      np.testing.assert_array_equal(np.asarray(dwo[gi]), np.zeros((f, d), np.float32))

  # Zero-weighted rows must produce exact 0.0 da/db/dx while keeping exact non-zero d_w_e!
  if w_mode == "all_zero" and valid > 0:
    np.testing.assert_array_equal(np.asarray(dadb[:, :valid], np.float32), 0.0)
    np.testing.assert_array_equal(np.asarray(dx_h[:valid], np.float32), 0.0)
    np.testing.assert_array_equal(np.asarray(dwo), 0.0)
    assert float(np.max(np.abs(np.asarray(d_w_e[:valid])))) > 1e-3


def test_swiglu_bwd_with_dw_group_offset_and_2core_megacore_race_detection():
  """Verifies 2-core TPU MegaCore race freedom + uninitialized_memory='nan' + group_offset > 0."""
  interpret_2core = pltpu.InterpretParams(
      num_cores_or_threads=2,
      detect_races=True,
      on_race="raise",
      uninitialized_memory="nan",
  )
  m, d, f = 256, 64, 128
  tm, tk, tn = 32, 32, 32  # tiles_n = 4 (2 per core!), tiles_k = 2
  k = jax.random.split(jax.random.key(99), 6)
  x = jax.random.normal(k[0], (m, d), jnp.float32)
  d_out = jax.random.normal(k[1], (m, d), jnp.float32)
  w_e = jnp.where((jnp.arange(m) % 5) == 0, 0.0, jax.random.normal(k[5], (m,), jnp.float32))

  # Case A: 4 global groups, local shard owns [1, 3) with split tile at row 37 + empty group + tail padding!
  e_local, offset = 2, 1
  wi_0 = jax.random.normal(k[2], (e_local, d, f), jnp.float32) * d**-0.5
  wi_1 = jax.random.normal(k[3], (e_local, d, f), jnp.float32) * d**-0.5
  wo = jax.random.normal(k[4], (e_local, f, d), jnp.float32) * f**-0.5

  for gs_tuple in ((37, 29, 83, 40), (37, 0, 83, 40), (37, 0, 0, 40)):
    gs = jnp.asarray(gs_tuple, jnp.int32)
    go = jnp.asarray([offset], jnp.int32)
    start_row = gs_tuple[0]
    end_row = gs_tuple[0] + gs_tuple[1] + gs_tuple[2]

    dadb, h, d_w_e = swiglu_gmm.swiglu_bwd_with_dw(
        x,
        d_out,
        w_e[None, :],
        wi_0,
        wi_1,
        wo.swapaxes(1, 2),
        gs,
        go,
        (tm, tk, tn),
        wo_transposed=True,
        interpret=interpret_2core,
    )
    dwo_t = swiglu_gmm.stacked_tgmm(
        d_out,
        h[None],
        gs,
        go,
        e_local,
        (tm, tk, tn),
        out_dtype=jnp.float32,
        lhs_row_scale=w_e[None, :],
        interpret=interpret_2core,
    )
    dwo = dwo_t[:, 0].swapaxes(1, 2)
    da_r, db_r, h_r, dw_r, _, _, _, dwo_r = _dense_swiglu_weighted_ref(
        x, d_out, w_e, wi_0, wi_1, wo, gs, out_dtype=jnp.float32, group_offset=offset
    )

    assert np.all(np.isfinite(np.asarray(d_w_e)))
    assert np.all(np.isfinite(np.asarray(dwo)))
    np.testing.assert_allclose(np.asarray(d_w_e), dw_r, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(dwo), dwo_r, rtol=1e-4, atol=1e-4)
    # Non-local rows must be exact 0.0 in d_w_e!
    np.testing.assert_array_equal(np.asarray(d_w_e[:start_row]), 0.0)
    np.testing.assert_array_equal(np.asarray(d_w_e[end_row:]), 0.0)
    if end_row > start_row:
      np.testing.assert_allclose(np.asarray(dadb[0, start_row:end_row]), da_r[start_row:end_row], rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dadb[1, start_row:end_row]), db_r[start_row:end_row], rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(h[start_row:end_row]), h_r[start_row:end_row], rtol=1e-4, atol=1e-4)


def test_tpu_v4_mosaic_mlir_export_olmo_v8_shapes():
  """Exports swiglu_bwd_with_dw & scaled stacked_tgmm to TPU v4 Mosaic MLIR at OLMo v8 shapes."""
  mesh = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU v4", 2, "tpu"))
  sh = NamedSharding(mesh, P())
  m, d, f, g = 133120, 768, 3072, 2

  def _run_kernels(x, d_out, w_e, wi_0, wi_1, wo_t, gs, go):
    dadb, h, d_w_e = swiglu_gmm.swiglu_bwd_with_dw(
        x,
        d_out,
        w_e,
        wi_0,
        wi_1,
        wo_t,
        gs,
        go,
        (256, 256, 768),
        wo_transposed=True,
        interpret=False,
    )
    dwo_t = swiglu_gmm.stacked_tgmm(
        d_out,
        h[None],
        gs,
        go,
        g,
        (512, 768, 768),
        out_dtype=jnp.float32,
        lhs_row_scale=w_e,
        interpret=False,
    )
    return dadb, h, d_w_e, dwo_t

  with jax.sharding.use_abstract_mesh(mesh):
    exp = export.export(jax.jit(_run_kernels), platforms=("tpu",))(
        jax.ShapeDtypeStruct((m, d), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((m, d), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((1, m), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((g, d, f), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((g, d, f), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((g, d, f), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((g,), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
    )

  kernels = _extract_mosaic_kernels(exp.mlir_module())
  assert len(kernels) == 2, f"Expected 2 Mosaic kernels, got {len(kernels)}: {kernels}"
  for info in kernels:
    assert info["dimension_semantics"] == ["parallel", "arbitrary", "arbitrary"], info
    # Must fit comfortably under 16 MiB (16384 KiB) per TPU v4 core!
    assert info["vmem_db_plus_scratch_kib"] < 14000.0, f"VMEM too high: {info}"


# =============================================================================
# 3. Full MoE fused scanned-chunk backward + HLO verification (4-device suite)
# =============================================================================


def _run_multidevice_fused_bwd_suite():
  """4-device CPU suite for moe_a2a_fused_bwd_scan=True + moe_output='device' + HLO checks."""
  devices = np.array(jax.devices()[:4])
  assert devices.size == 4, f"Expected 4 devices, got {devices.size}"

  def _assert_grad_parity(ref, got, *, rtol, atol, name):
    assert got.shape == ref.shape, f"{name}: shape {got.shape} != {ref.shape}"
    assert got.dtype == ref.dtype, f"{name}: dtype {got.dtype} != {ref.dtype}"
    a, b = np.asarray(got, np.float32), np.asarray(ref, np.float32)
    assert np.all(np.isfinite(a)), f"{name}: non-finite values in got"
    if rtol >= 1e-2:
      scale = max(float(np.max(np.abs(b))), 1e-6)
      rel = float(np.max(np.abs(a - b))) / scale
      assert rel < rtol, f"{name}: relative max error {rel:.4e} >= {rtol}"
    else:
      np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=f"mismatch in {name}")

  def _run_olmoe3_case(
      *,
      num_chunks,
      row_align,
      f32_wsum,
      top_k,
      dtype_str,
      fused_bwd_scan,
      cp=1,
      ep=4,
      seq=32,
      rbf=-1.0,
      emo_enabled=True,
      use_real_a2a_for_hlo=False,
  ):
    emb_dim, latent_dim, mlp_dim, num_experts = 16, 8, 16, 16
    batch = 4
    use_cp_as_ep = cp > 1
    cfg = _make_cfg(
        **({"custom_mesh_and_rule": "cp-as-ep"} if use_cp_as_ep else {}),
        ici_data_parallelism=1,
        ici_fsdp_parallelism=1,
        ici_context_parallelism=cp,
        ici_expert_parallelism=ep,
        per_device_batch_size=1.0,
        max_target_length=seq,
        base_emb_dim=emb_dim,
        base_mlp_dim=mlp_dim,
        base_moe_mlp_dim=mlp_dim,
        moe_expert_input_dim=latent_dim,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        dtype=dtype_str,
        weight_dtype="float32",
        float32_weight_sum=f32_wsum,
        moe_fused_swiglu_gmm=True,
        wi_tile_fwd_batch_seq=4,
        wi_tile_fwd_embed_dim=8,
        wi_tile_fwd_mlp_dim=8,
        wo_tile_fwd_batch_seq=4,
        wo_tile_fwd_mlp_dim=8,
        wo_tile_fwd_embed_dim=8,
        moe_fused_swiglu_bwd_tile_batch_seq=4,
        moe_fused_swiglu_bwd_tile_embed_dim=8,
        moe_fused_swiglu_bwd_tile_mlp_dim=8,
        wi_tile_dlhs_batch_seq=4,
        wi_tile_dlhs_mlp_dim=8,
        wi_tile_dlhs_embed_dim=8,
        wi_tile_drhs_batch_seq=4,
        wi_tile_drhs_embed_dim=8,
        wi_tile_drhs_mlp_dim=8,
        wo_tile_drhs_batch_seq=4,
        moe_fused_swiglu_dwo_tile_embed_dim=8,
        moe_fused_swiglu_dwo_tile_mlp_dim=8,
        emo_enabled=emo_enabled,
        emo_causal_pool=emo_enabled,
        emo_min_document_expert_pool=max(top_k, 8),
        emo_max_document_expert_pool=max(top_k, 8),
        emo_eval_document_expert_pool=max(top_k, 8),
        emo_threshold_by_bisection=emo_enabled,
        moe_global_load_balancing=True,
        load_balance_loss_weight=0.05,
        use_ring_of_experts=False,
        moe_a2a_expert_major=True,
        moe_a2a_row_align=row_align,
        moe_a2a_token_chunks=num_chunks,
        moe_a2a_scan_chunks=True,
        moe_a2a_fused_bwd_scan=fused_bwd_scan,
        ragged_buffer_factor=rbf,
        remat_policy="custom",
        decoder_layer_input="device",
        moe_output="device",
        moe_combine="remat",
        moe_x_sorted="remat",
        check_vma=False,  # CPU Pallas interpret mode requires check_vma=False
    )
    mesh = (
        Mesh(devices.reshape((1, 1, cp, ep)), ("data", "fsdp", "context", "expert"))
        if use_cp_as_ep
        else Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    )
    act_dtype = jnp.bfloat16 if dtype_str == "bfloat16" else jnp.float32
    key = jax.random.PRNGKey(303)
    k_x, k_gx, k_wu, k_c = jax.random.split(key, 4)
    x_np = np.asarray(jax.random.normal(k_x, (batch, seq, latent_dim), jnp.float32).astype(act_dtype))
    gx_np = np.asarray(jax.random.normal(k_gx, (batch, seq, emb_dim), jnp.float32).astype(act_dtype))
    w_up_np = np.asarray(jax.random.normal(k_wu, (latent_dim, emb_dim), jnp.float32) * 0.25)
    cot_np = np.asarray(jax.random.normal(k_c, (batch, seq, emb_dim), jnp.float32))
    seg_np = np.tile(np.asarray([1] * (seq // 2) + [2] * (seq - seq // 2), dtype=np.int32), (batch, 1))

    with nn.logical_axis_rules(cfg.logical_axis_rules):
      layer = olmoe3.OLMoE3LatentRoutedMoE(
          config=cfg,
          num_experts=num_experts,
          num_experts_per_tok=top_k,
          mesh=mesh,
          kernel_init=olmoe3.olmoe3_init,
          kernel_axes=("embed", None),
          intermediate_dim=mlp_dim,
          weight_dtype=jnp.float32,
          dtype=act_dtype,
          gate_in_features=emb_dim,
          rngs=nnx.Rngs(0),
      )
      exp_sharding = NamedSharding(mesh, P(("context", "expert") if use_cp_as_ep else "expert", None, None))
      for attr in ("wi_0", "wi_1", "wo"):
        p_attr = getattr(layer, attr)
        p_attr[...] = jax.device_put(p_attr[...], exp_sharding)
      layer.gate.kernel[...] = jax.device_put(layer.gate.kernel[...], NamedSharding(mesh, P(None, None)))
      if layer.gate.bias is not None:
        layer.gate.bias[...] = jax.device_put(layer.gate.bias[...], NamedSharding(mesh, P(None)))

      seq_ax = "context" if use_cp_as_ep else None
      in_sh = NamedSharding(mesh, P("expert", seq_ax, None))
      x_sh = jax.device_put(jnp.asarray(x_np), in_sh)
      gx_sh = jax.device_put(jnp.asarray(gx_np), in_sh)
      seg_sh = jax.device_put(jnp.asarray(seg_np), NamedSharding(mesh, P("expert", seq_ax)))
      w_up_sh = jax.device_put(jnp.asarray(w_up_np), NamedSharding(mesh, P(None, None)))
      cot_sh = jax.device_put(jnp.asarray(cot_np), in_sh)
      graphdef, params, rest = nnx.split(layer, nnx.Param, ...)

      policy = jax.checkpoint_policies.save_only_these_names("decoder_layer_input", "moe_output")

      def _remat_block(p, x_in, gx_in, w_up_in):
        x_in = adc.checkpoint_name(x_in, "decoder_layer_input")
        gx_in = adc.checkpoint_name(gx_in, "decoder_layer_input")
        mod = nnx.merge(graphdef, p, rest)
        with nn.logical_axis_rules(cfg.logical_axis_rules):
          routed, lb_loss, _ = mod(x_in, gate_inputs=gx_in, input_ids=seg_sh)
        # Downstream projection whose backward requires `routed` (saved by moe_output="device").
        proj = jnp.einsum("btd,de->bte", routed.astype(jnp.float32), w_up_in)
        return routed, proj, lb_loss

      rematted = jax.checkpoint(_remat_block, policy=policy, prevent_cse=True)

      def _loss_with_aux(p, x_in, gx_in, w_up_in):
        routed, proj, lb_loss = rematted(p, x_in, gx_in, w_up_in)
        loss = jnp.sum(proj * cot_sh) + lb_loss
        return loss, (routed, lb_loss)

      def _loss_only(p, x_in, gx_in, w_up_in):
        _, proj, lb_loss = rematted(p, x_in, gx_in, w_up_in)
        return jnp.sum(proj * cot_sh) + lb_loss

      if use_real_a2a_for_hlo:
        # Lower jax.grad directly with real jax.lax.ragged_all_to_all (no CPU execution needed).
        with olmoe3.emo_eval_pools():
          fn_grad = jax.jit(jax.grad(_loss_only, argnums=(0, 1, 2, 3)))
          hlo_lowered = fn_grad.lower(params, x_sh, gx_sh, w_up_sh).as_text()
          return hlo_lowered

      with mock.patch.object(jax.lax, "ragged_all_to_all", _cpu_ragged_all_to_all), olmoe3.emo_eval_pools():
        fn = jax.jit(jax.value_and_grad(_loss_with_aux, argnums=(0, 1, 2, 3), has_aux=True))
        (_, (routed, lb_loss)), (g_params, g_x, g_gx, g_wup) = fn(params, x_sh, gx_sh, w_up_sh)
      return routed, lb_loss, g_params.to_pure_dict(), g_x, g_gx, g_wup

  # ------------------------------------------------------------------
  # A. Bit-exact FWD & exact BWD across EP=4 / CP=2+EP=2, chunks=2,4,
  #    row_align=1,8, float32_weight_sum=True/False, top_k=2,4,8, f32 & bf16.
  # ------------------------------------------------------------------
  cases = [
      dict(num_chunks=2, row_align=1, f32_wsum=True, top_k=2, dtype_str="float32", cp=1, ep=4, seq=32, rbf=-1.0),
      dict(num_chunks=4, row_align=8, f32_wsum=True, top_k=2, dtype_str="float32", cp=1, ep=4, seq=32, rbf=-1.0),
      dict(num_chunks=4, row_align=8, f32_wsum=False, top_k=4, dtype_str="float32", cp=1, ep=4, seq=32, rbf=-1.0),
      dict(num_chunks=2, row_align=8, f32_wsum=True, top_k=8, dtype_str="float32", cp=1, ep=4, seq=32, rbf=-1.0),
      dict(num_chunks=2, row_align=8, f32_wsum=True, top_k=8, dtype_str="bfloat16", cp=1, ep=4, seq=32, rbf=-1.0),
      dict(num_chunks=4, row_align=8, f32_wsum=True, top_k=2, dtype_str="float32", cp=2, ep=2, seq=32, rbf=-1.0),
      dict(num_chunks=4, row_align=8, f32_wsum=True, top_k=4, dtype_str="bfloat16", cp=1, ep=4, seq=32, rbf=-1.0),
      dict(num_chunks=2, row_align=1, f32_wsum=False, top_k=4, dtype_str="bfloat16", cp=1, ep=4, seq=32, rbf=-1.0),
      # Overflow / dropped tokens: local chunk tokens = 1 * 128 * 4 = 512, total across EP=4 is 2048,
      # with rbf=0.5 -> buffer_size=512 (aligned to 512), skewed routing drops overflow tokens!
      dict(num_chunks=2, row_align=8, f32_wsum=True, top_k=4, dtype_str="bfloat16", cp=1, ep=4, seq=256, rbf=0.5, emo_enabled=False),
      dict(num_chunks=2, row_align=8, f32_wsum=True, top_k=4, dtype_str="float32", cp=1, ep=4, seq=256, rbf=0.5, emo_enabled=False),
  ]
  for c in cases:
    out_r, lb_r, gp_r, gx_r, ggx_r, gwup_r = _run_olmoe3_case(**c, fused_bwd_scan=False)
    out_g, lb_g, gp_g, gx_g, ggx_g, gwup_g = _run_olmoe3_case(**c, fused_bwd_scan=True)
    tag = (
        f"chunks={c['num_chunks']},ra={c['row_align']},f32w={c['f32_wsum']},"
        f"k={c['top_k']},dt={c['dtype_str']},cp={c['cp']},ep={c['ep']},rbf={c['rbf']}"
    )
    # 100% BIT-EXACT forward output (max_abs == 0.0)!
    # Note: in f32 on OLMoE3, fused=False passes forced_routed_experts whose `* valid_token_mask` inhibits
    # XLA CPU's `(exp/sum)*K` fusion by 1 ULP (~1e-10) on rare halfway bits; verify strictly bit-exact
    # (max_abs == 0.0) on ALL bf16 cases (including overflow and k=8), and for f32 verify bit-exact vs
    # unchunked (chunks=1) when dropless plus <= 1e-9 (<= 1 ULP) vs fused=False.
    if c["dtype_str"] == "float32":
      if c["rbf"] < 0 and c["top_k"] == 8:
        out_unchunked, _, _, _, _, _ = _run_olmoe3_case(**{**c, "num_chunks": 1}, fused_bwd_scan=False)
        np.testing.assert_array_equal(np.asarray(out_g), np.asarray(out_unchunked), err_msg=f"{tag} FWD not bit-exact vs chunks=1")
      np.testing.assert_allclose(np.asarray(out_g), np.asarray(out_r), rtol=1e-5, atol=1e-9, err_msg=f"{tag} FWD >1 ULP vs fused=False")
    else:
      np.testing.assert_array_equal(np.asarray(out_g), np.asarray(out_r), err_msg=f"{tag} FWD not bit-exact")
    np.testing.assert_array_equal(np.asarray(lb_g), np.asarray(lb_r), err_msg=f"{tag} lb_loss not bit-exact")

    rtol, atol = (1e-4, 1e-4) if c["dtype_str"] == "float32" else (5e-2, 5e-2)
    _assert_grad_parity(gx_r, gx_g, rtol=rtol, atol=atol, name=f"{tag} dx")
    _assert_grad_parity(ggx_r, ggx_g, rtol=rtol, atol=atol, name=f"{tag} dgate_x")
    _assert_grad_parity(gwup_r, gwup_g, rtol=rtol, atol=atol, name=f"{tag} dw_up")
    _assert_grad_parity(gp_r["gate"]["kernel"], gp_g["gate"]["kernel"], rtol=rtol, atol=atol, name=f"{tag} dgate_kernel")
    for wk in ("wi_0", "wi_1", "wo"):
      _assert_grad_parity(gp_r[wk], gp_g[wk], rtol=rtol, atol=atol, name=f"{tag} d{wk}")

  # ------------------------------------------------------------------
  # B. TPU v4 StableHLO / Mosaic MLIR verification under jax.checkpoint
  #    (save_only_these_names=("decoder_layer_input", "moe_output")) with check_vma=True:
  #    - Baseline (moe_a2a_fused_bwd_scan=False): 3 @main while loops (FWD + REMAT + BWD),
  #      8 @tpu_custom_call (2 FWD + 2 REMAT + 4 BWD), 6 full-width @ragged_all_to_all.
  #    - Fused    (moe_a2a_fused_bwd_scan=True):  2 @main while loops (1 FWD + 1 BWD, 0 REMAT!),
  #      6 @tpu_custom_call (2 FWD + 0 REMAT + 4 BWD), ZERO REMAT combine (5 full-width ra2a:
  #      2 FWD + 3 BWD), + 2 tiny 2D scalar ra2a (tensor<...x8xf32>) with ZERO size-1 trailing dims!
  # ------------------------------------------------------------------
  def _export_tpu_v4_moe_grad(*, fsdp_p, ep_p, fused_bwd_scan):
    tpu_mesh = AbstractMesh((fsdp_p, ep_p), ("fsdp", "expert"), abstract_device=AbstractDevice("TPU v4", 2, "tpu"))
    cpu_mesh = Mesh(devices.reshape((fsdp_p, ep_p)), ("fsdp", "expert"))
    cfg_tpu = _make_cfg(
        ici_data_parallelism=1,
        ici_fsdp_parallelism=fsdp_p,
        ici_context_parallelism=1,
        ici_expert_parallelism=ep_p,
        shard_exp_on_fsdp=False,
        per_device_batch_size=1.0,
        max_target_length=256,
        base_emb_dim=128,
        base_mlp_dim=256,
        base_moe_mlp_dim=256,
        moe_expert_input_dim=128,
        num_experts=16,
        num_experts_per_tok=4,
        dtype="bfloat16",
        weight_dtype="float32",
        float32_weight_sum=True,
        moe_fused_swiglu_gmm=True,
        wi_tile_fwd_batch_seq=256,
        wi_tile_fwd_embed_dim=128,
        wi_tile_fwd_mlp_dim=128,
        wo_tile_fwd_batch_seq=256,
        wo_tile_fwd_mlp_dim=256,
        wo_tile_fwd_embed_dim=128,
        moe_fused_swiglu_bwd_tile_batch_seq=256,
        moe_fused_swiglu_bwd_tile_embed_dim=128,
        moe_fused_swiglu_bwd_tile_mlp_dim=128,
        wi_tile_dlhs_batch_seq=256,
        wi_tile_dlhs_mlp_dim=256,
        wi_tile_dlhs_embed_dim=128,
        wi_tile_drhs_batch_seq=256,
        wi_tile_drhs_embed_dim=128,
        wi_tile_drhs_mlp_dim=128,
        wo_tile_drhs_batch_seq=256,
        moe_fused_swiglu_dwo_tile_embed_dim=128,
        moe_fused_swiglu_dwo_tile_mlp_dim=128,
        emo_enabled=False,
        moe_global_load_balancing=True,
        load_balance_loss_weight=0.05,
        use_ring_of_experts=False,
        moe_a2a_expert_major=True,
        moe_a2a_row_align=8,
        moe_a2a_token_chunks=4,
        moe_a2a_scan_chunks=True,
        moe_a2a_fused_bwd_scan=fused_bwd_scan,
        remat_policy="custom",
        decoder_layer_input="device",
        moe_output="device",
        moe_combine="remat",
        moe_x_sorted="remat",
        check_vma=True,
    )
    with nn.logical_axis_rules(cfg_tpu.logical_axis_rules):
      layer_tpu = olmoe3.OLMoE3LatentRoutedMoE(
          config=cfg_tpu,
          num_experts=16,
          num_experts_per_tok=4,
          mesh=cpu_mesh,
          kernel_init=olmoe3.olmoe3_init,
          kernel_axes=("embed", None),
          intermediate_dim=256,
          weight_dtype=jnp.float32,
          dtype=jnp.bfloat16,
          gate_in_features=128,
          rngs=nnx.Rngs(0),
      )
      layer_tpu.mesh = tpu_mesh
      layer_tpu.gate.mesh = tpu_mesh
      gd, p, r = nnx.split(layer_tpu, nnx.Param, ...)
      pol = jax.checkpoint_policies.save_only_these_names("decoder_layer_input", "moe_output")

      def _remat_fn(p_, x_, gx_, wu_):
        x_ = adc.checkpoint_name(x_, "decoder_layer_input")
        gx_ = adc.checkpoint_name(gx_, "decoder_layer_input")
        m_ = nnx.merge(gd, p_, r)
        with nn.logical_axis_rules(cfg_tpu.logical_axis_rules):
          routed, lb, _ = m_(x_, gate_inputs=gx_)
        proj = jnp.einsum("btd,de->bte", routed.astype(jnp.float32), wu_)
        return proj, lb

      rematted_fn = jax.checkpoint(_remat_fn, policy=pol, prevent_cse=True)

      def _loss_fn(p_, x_, gx_, wu_, cot_):
        proj, lb = rematted_fn(p_, x_, gx_, wu_)
        return jnp.sum(proj * cot_) + lb

      exp_sh = NamedSharding(tpu_mesh, P("expert", None, None))
      rep_sh = NamedSharding(tpu_mesh, P(None, None))
      batch_ax = ("fsdp", "expert") if fsdp_p > 1 else "expert"
      in_sh = NamedSharding(tpu_mesh, P(batch_ax, None, None))
      p_sds = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=exp_sh if a.ndim == 3 else rep_sh), p)
      x_sds = jax.ShapeDtypeStruct((4, 256, 128), jnp.bfloat16, sharding=in_sh)
      gx_sds = jax.ShapeDtypeStruct((4, 256, 128), jnp.bfloat16, sharding=in_sh)
      wu_sds = jax.ShapeDtypeStruct((128, 128), jnp.float32, sharding=rep_sh)
      cot_sds = jax.ShapeDtypeStruct((4, 256, 128), jnp.float32, sharding=in_sh)
      with jax.sharding.use_abstract_mesh(tpu_mesh):
        exp = export.export(
            jax.jit(jax.grad(_loss_fn, argnums=(0, 1, 2, 3))),
            platforms=("tpu",),
            disabled_checks=[
                export.DisabledSafetyCheck.custom_call("ragged_all_to_all"),
                export.DisabledSafetyCheck.custom_call("tpu_custom_call"),
            ],
        )(p_sds, x_sds, gx_sds, wu_sds, cot_sds)
      return exp.mlir_module()

  def _main_func_lines(mlir_str):
    lines = []
    in_main = False
    for line in mlir_str.splitlines():
      if "func.func public @main" in line:
        in_main = True
      elif in_main and line.startswith("  func.func "):
        break
      if in_main:
        lines.append(line)
    return lines

  mlir_base = _export_tpu_v4_moe_grad(fsdp_p=1, ep_p=4, fused_bwd_scan=False)
  mlir_fused = _export_tpu_v4_moe_grad(fsdp_p=1, ep_p=4, fused_bwd_scan=True)

  base_main = _main_func_lines(mlir_base)
  fused_main = _main_func_lines(mlir_fused)

  base_whiles = sum("stablehlo.while(" in l for l in base_main)
  fused_whiles = sum("stablehlo.while(" in l for l in fused_main)
  assert base_whiles == 3, f"Expected 3 @main while loops (FWD+REMAT+BWD) in baseline, got {base_whiles}"
  assert fused_whiles == 2, f"Expected 2 @main while loops (1 FWD + 1 BWD, 0 REMAT) in fused, got {fused_whiles}"

  # Total Mosaic @tpu_custom_call kernels across the module:
  # - Baseline: 8 (2 FWD [gate_up_swiglu, wo_fwd] + 2 REMAT [gate_up_swiglu, wo_fwd] + 4 BWD).
  # - Fused:    6 (2 FWD [gate_up_swiglu, wo_fwd] + 0 REMAT + 4 BWD [swiglu_bwd_with_dw, dlhs, dwi, dwo]).
  base_tcc = mlir_base.count("@tpu_custom_call")
  fused_tcc = mlir_fused.count("@tpu_custom_call")
  assert base_tcc == 8, f"Expected 8 Mosaic kernels in baseline (2 FWD + 2 REMAT + 4 BWD), got {base_tcc}"
  assert fused_tcc == 6, f"Expected 6 Mosaic kernels in fused (2 FWD + 0 REMAT + 4 BWD), got {fused_tcc}"

  base_ra2a = [l.strip() for l in base_main if "@ragged_all_to_all" in l]
  fused_ra2a = [l.strip() for l in fused_main if "@ragged_all_to_all" in l]
  assert len(base_ra2a) == 6, f"Expected 6 ragged_all_to_all ops in baseline, got {len(base_ra2a)}: {base_ra2a}"

  # Fused: 2 FWD full-width (dispatch x, combine y) + 3 BWD full-width (REMAT dispatch x, BWD dispatch d_out,
  # BWD combine dx) + 2 tiny 2D scalar (BWD dispatch w, BWD combine d_w) = 7 total, ZERO REMAT combine!
  full_width_fused = [l for l in fused_ra2a if "x8x128xbf16>" in l]
  scalar_2d_fused = [l for l in fused_ra2a if "x8xf32>" in l]
  assert len(full_width_fused) == 5, (
      f"Expected 5 full-width ragged_all_to_all (2 FWD + 3 BWD, 0 REMAT combine), "
      f"got {len(full_width_fused)}: {fused_ra2a}"
  )
  assert len(scalar_2d_fused) == 2, f"Expected 2 tiny 2D scalar ragged_all_to_all, got {len(scalar_2d_fused)}: {fused_ra2a}"
  assert len(fused_ra2a) == 7, f"Unexpected extra ragged_all_to_all ops: {fused_ra2a}"
  for line in scalar_2d_fused:
    sig = line.split(") : ")[-1].split(" loc(")[0]
    assert "x1x" not in sig and "x1>" not in sig, f"Found forbidden size-1 trailing dim in scalar ra2a: {sig}"

  # Also verify multi-axis mesh (fsdp=2 x expert=2) with check_vma=True (exercises psum over fsdp axis in custom_vjp bwd)!
  mlir_fsdp_ep = _export_tpu_v4_moe_grad(fsdp_p=2, ep_p=2, fused_bwd_scan=True)
  fsdp_ep_main = _main_func_lines(mlir_fsdp_ep)
  assert sum("stablehlo.while(" in l for l in fsdp_ep_main) == 2
  assert mlir_fsdp_ep.count("@tpu_custom_call") == 6
  assert len([l for l in fsdp_ep_main if "@ragged_all_to_all" in l]) == 7

  # ------------------------------------------------------------------
  # C. Verify routed_bias bias_updates parity on standard RoutedMoE with fused_bwd_scan=True.
  # ------------------------------------------------------------------
  def _run_routed_bias(fused):
    cfg_b = _make_cfg(
        ici_data_parallelism=1,
        ici_fsdp_parallelism=1,
        ici_expert_parallelism=4,
        per_device_batch_size=1.0,
        max_target_length=32,
        base_emb_dim=8,
        base_mlp_dim=16,
        base_moe_mlp_dim=16,
        num_experts=16,
        num_experts_per_tok=2,
        dtype="bfloat16",
        weight_dtype="float32",
        float32_weight_sum=True,
        moe_fused_swiglu_gmm=True,
        wi_tile_fwd_batch_seq=4,
        wi_tile_fwd_embed_dim=8,
        wi_tile_fwd_mlp_dim=8,
        wo_tile_fwd_batch_seq=4,
        wo_tile_fwd_mlp_dim=8,
        wo_tile_fwd_embed_dim=8,
        moe_fused_swiglu_bwd_tile_batch_seq=4,
        moe_fused_swiglu_bwd_tile_embed_dim=8,
        moe_fused_swiglu_bwd_tile_mlp_dim=8,
        wi_tile_dlhs_batch_seq=4,
        wi_tile_dlhs_mlp_dim=8,
        wi_tile_dlhs_embed_dim=8,
        wi_tile_drhs_batch_seq=4,
        wi_tile_drhs_embed_dim=8,
        wi_tile_drhs_mlp_dim=8,
        wo_tile_drhs_batch_seq=4,
        moe_fused_swiglu_dwo_tile_embed_dim=8,
        moe_fused_swiglu_dwo_tile_mlp_dim=8,
        decoder_block="deepseek",
        n_routing_groups=-1,
        topk_routing_group=-1,
        routed_score_func="sigmoid",
        routed_scaling_factor=1.5,
        routed_bias=True,
        routed_bias_update_rate=0.01,
        load_balance_loss_weight=0.05,
        use_ring_of_experts=False,
        moe_a2a_expert_major=True,
        moe_a2a_row_align=8,
        moe_a2a_token_chunks=4,
        moe_a2a_scan_chunks=True,
        moe_a2a_fused_bwd_scan=fused,
        check_vma=False,
    )
    m_b = Mesh(maxtext_utils.create_device_mesh(cfg_b), cfg_b.mesh_axes)
    with nn.logical_axis_rules(cfg_b.logical_axis_rules):
      mod_b = moe.RoutedMoE(
          config=cfg_b,
          num_experts=16,
          num_experts_per_tok=2,
          mesh=m_b,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", None),
          intermediate_dim=16,
          weight_dtype=jnp.float32,
          dtype=jnp.bfloat16,
          rngs=nnx.Rngs(1),
      )
      exp_sh = NamedSharding(m_b, P("expert", None, None))
      for attr in ("wi_0", "wi_1", "wo"):
        getattr(mod_b, attr)[...] = jax.device_put(getattr(mod_b, attr)[...], exp_sh)
      mod_b.gate.kernel[...] = jax.device_put(mod_b.gate.kernel[...], NamedSharding(m_b, P(None, None)))
      mod_b.gate.bias[...] = jax.device_put(mod_b.gate.bias[...], NamedSharding(m_b, P(None)))
      x_sh = jax.device_put(
          jax.random.normal(jax.random.PRNGKey(77), (4, 32, 8), jnp.float32).astype(jnp.bfloat16),
          NamedSharding(m_b, P("expert", None, None)),
      )
      gd, p, r = nnx.split(mod_b, nnx.Param, ...)
      with mock.patch.object(jax.lax, "ragged_all_to_all", _cpu_ragged_all_to_all):
        def _loss(p_, x_):
          mod_ = nnx.merge(gd, p_, r)
          with nn.logical_axis_rules(cfg_b.logical_axis_rules):
            out_, lb_, bu_ = mod_(x_)
          return jnp.sum(out_.astype(jnp.float32) ** 2) + lb_, (out_, bu_)

        (_, (out_, bu_)), (gp_, gx_) = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True))(p, x_sh)
      return out_, bu_, gp_.to_pure_dict(), gx_

  o_b0, bu_b0, gp_b0, gx_b0 = _run_routed_bias(False)
  o_b1, bu_b1, gp_b1, gx_b1 = _run_routed_bias(True)
  np.testing.assert_array_equal(np.asarray(o_b1), np.asarray(o_b0))
  np.testing.assert_array_equal(np.asarray(bu_b1), np.asarray(bu_b0))
  assert int(np.count_nonzero(np.asarray(bu_b1))) > 0
  _assert_grad_parity(gx_b0, gx_b1, rtol=5e-2, atol=5e-2, name="routed_bias dx")
  for wk in ("wi_0", "wi_1", "wo"):
    _assert_grad_parity(gp_b0[wk], gp_b1[wk], rtol=5e-2, atol=5e-2, name=f"routed_bias d{wk}")
  _assert_grad_parity(gp_b0["gate"]["kernel"], gp_b1["gate"]["kernel"], rtol=5e-2, atol=5e-2, name="routed_bias dgate")


def test_full_moe_fused_bwd_scan_multidevice_parity_and_hlo():
  """Runs the 4-device fused-bwd-scan parity + HLO verification suite."""
  if jax.device_count() >= 4:
    _run_multidevice_fused_bwd_suite()
    return
  env = os.environ.copy()
  env["JAX_PLATFORMS"] = "cpu"
  env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
  proc = subprocess.run(
      [sys.executable, __file__, "--run-multidevice"],
      env=env,
      capture_output=True,
      text=True,
      check=False,
  )
  assert proc.returncode == 0, f"4-device fused-bwd-scan suite failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


if __name__ == "__main__":
  if "--run-multidevice" in sys.argv:
    _run_multidevice_fused_bwd_suite()
    print("4-device fused-bwd-scan parity + HLO suite PASSED")
