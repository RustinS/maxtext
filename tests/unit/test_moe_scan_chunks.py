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

"""Unit tests for ``moe_a2a_scan_chunks`` (``jax.lax.scan`` over MoE A2A token chunks).

Verifies forward + full backward gradient parity (``dx``, ``dlogits``, ``dpre_bias_logits``,
``dw0``, ``dw1``, ``dwo``, ``bias_updates``, ``has_overflow``, ``required_rbf``, ``lb_loss``)
between ``moe_a2a_scan_chunks=True`` and ``False`` across:
  - ``moe_a2a_token_chunks`` in ``(2, 4)``
  - ``pre_bias_logits`` ``None`` and non-``None`` (DeepSeek routing)
  - ``defer_small_all_reduces`` ``False`` and ``True``
  - ``shard_sizes`` ``None`` (``EP=1`` / ``moe_a2a_expert_major=False``) and non-``None``
    (``EP>1`` + ``moe_a2a_expert_major=True``, both ``row_align=1`` and ``row_align=8``)
  - Outer ``jax.checkpoint`` / ``jax.remat`` with custom ``save_only_these_names`` policy
  - ``moe_fused_swiglu_gmm=True`` (``latent_expert_ffn`` Pallas interpret mode) + EMo ``nnx.Rngs``
  - ``has_overflow`` (both ``False`` and ``True``) and ``required_rbf`` (non-``None``)
  - ``moe_chunk_barrier=True`` interaction and ``moe_a2a_pipeline_chunks=True`` precedence
  - HLO ``while``-loop lowering verification (confirms scan is not unrolled)
"""

from __future__ import annotations

import os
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
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.layers.initializers import nd_dense_init
from maxtext.models import olmoe3
from maxtext.utils import maxtext_utils
from maxtext.utils.globals import MAXTEXT_PKG_DIR

BASE_YML = os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml")


def _cpu_ragged_all_to_all(  # pylint: disable=too-many-positional-arguments
    x, output, input_offsets, send_sizes, output_offsets, recv_sizes, *, axis_name
):
  """Pure-JAX CPU emulation of jax.lax.ragged_all_to_all (supports multi-update expert-major params)."""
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
      "run_name=moe_scan_chunks_ut",
      "skip_jax_distributed_system=True",
      "enable_checkpointing=False",
      "override_model_config=True",
      "sparse_matmul=True",
      "megablox=False",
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


def _assert_grad_parity(ref, got, *, rtol=1e-5, atol=1e-6, name=""):
  if ref is None:
    assert got is None, f"{name}: expected None, got {type(got)}"
    return
  assert got is not None, f"{name}: expected array, got None"
  assert got.shape == ref.shape, f"{name}: shape {got.shape} != {ref.shape}"
  assert got.dtype == ref.dtype, f"{name}: dtype {got.dtype} != {ref.dtype}"
  np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=rtol, atol=atol, err_msg=f"mismatch in {name}")


def test_default_flag_is_false_and_non_divisible_seq_raises():
  cfg_default = _make_cfg(base_emb_dim=16, base_mlp_dim=16, base_moe_mlp_dim=16, num_experts=4, num_experts_per_tok=2)
  assert cfg_default.moe_a2a_scan_chunks is False

  cfg_bad = _make_cfg(
      base_emb_dim=16,
      base_mlp_dim=16,
      base_moe_mlp_dim=16,
      num_experts=4,
      num_experts_per_tok=2,
      max_target_length=10,
      per_device_batch_size=1,
      moe_a2a_token_chunks=4,
      moe_a2a_scan_chunks=True,
  )
  mesh = Mesh(maxtext_utils.create_device_mesh(cfg_bad), cfg_bad.mesh_axes)
  with nn.logical_axis_rules(cfg_bad.logical_axis_rules):
    layer = moe.RoutedMoE(
        config=cfg_bad,
        num_experts=4,
        num_experts_per_tok=2,
        mesh=mesh,
        kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
        kernel_axes=("embed", "mlp"),
        intermediate_dim=16,
        dtype=jnp.float32,
        weight_dtype=jnp.float32,
        rngs=nnx.Rngs(0),
    )
    x = jnp.ones((1, 10, 16), jnp.float32)
    logits = jnp.ones((1, 10, 4), jnp.float32)
    with pytest.raises(ValueError, match="divisible by moe_a2a_token_chunks"):
      layer.sparse_matmul(
          x, logits, None, layer.wi_0[...], layer.wi_1[...], layer.wo[...], None, None, None
      )


@pytest.mark.parametrize("num_chunks", [2, 4])
@pytest.mark.parametrize("with_pre_bias", [False, True])
@pytest.mark.parametrize("use_remat", [False, True])
@pytest.mark.parametrize("mlp_bias", [False, True])
def test_scan_vs_unrolled_direct_sparse_matmul(num_chunks, with_pre_bias, use_remat, mlp_bias):
  """Exact forward + full backward parity on RoutedMoE.sparse_matmul (EP=1, shard_sizes=None)."""
  batch, seq, emb_dim, mlp_dim, num_experts, top_k = 2, 16, 16, 24, 8, 2
  common = dict(
      base_emb_dim=emb_dim,
      base_mlp_dim=mlp_dim,
      base_moe_mlp_dim=mlp_dim,
      num_experts=num_experts,
      num_experts_per_tok=top_k,
      max_target_length=seq,
      per_device_batch_size=batch,
      moe_a2a_token_chunks=num_chunks,
      load_balance_loss_weight=0.05,
      decoder_block="deepseek",
      routed_bias=True,
      routed_bias_update_rate=0.01,
      routed_score_func="sigmoid",
      routed_scaling_factor=1.5,
      n_routing_groups=-1,
      topk_routing_group=-1,
      mlp_bias=mlp_bias,
      # Also exercise moe_chunk_barrier=True alongside scan (scan serializes without barrier).
      moe_chunk_barrier=(num_chunks == 4 and use_remat),
  )
  if with_pre_bias:
    common.update(
        model_name="deepseek4-tiny",
        decoder_block="deepseek4",
    )

  key = jax.random.PRNGKey(100 + num_chunks * 10 + int(with_pre_bias))
  k_x, k_l, k_p, k_c = jax.random.split(key, 4)
  x = jax.random.normal(k_x, (batch, seq, emb_dim), jnp.float32)
  logits = jax.random.normal(k_l, (batch, seq, num_experts), jnp.float32)
  pre_bias = jax.nn.sigmoid(jax.random.normal(k_p, (batch, seq, num_experts), jnp.float32)) if with_pre_bias else None
  cotangent_w = jax.random.normal(k_c, (batch, seq, emb_dim), jnp.float32)

  policy = jax.checkpoint_policies.save_only_these_names("decoder_layer_input")

  def _run(scan_chunks: bool):
    cfg = _make_cfg(**common, moe_a2a_scan_chunks=scan_chunks)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with nn.logical_axis_rules(cfg.logical_axis_rules):
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=num_experts,
          num_experts_per_tok=top_k,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=mlp_dim,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          rngs=nnx.Rngs(7),
      )
      w0, w1, wo = layer.wi_0[...], layer.wi_1[...], layer.wo[...]
      w0_b = layer.wi_0_bias[...] if mlp_bias else None
      w1_b = layer.wi_1_bias[...] if mlp_bias else None
      wo_b = layer.wo_bias[...] if mlp_bias else None
      graphdef, state = nnx.split(layer)

      def _fwd(x_in, l_in, p_in, w0_in, w1_in, wo_in, w0b_in, w1b_in, wob_in):
        x_tagged = adc.checkpoint_name(x_in, "decoder_layer_input")
        mod = nnx.merge(graphdef, state)
        with nn.logical_axis_rules(cfg.logical_axis_rules):
          out, lb_loss, bias_upd = mod.sparse_matmul(
              x_tagged, l_in, p_in, w0_in, w1_in, wo_in, w0b_in, w1b_in, wob_in
          )
        inter = nnx.state(mod, nnx.Intermediate).to_pure_dict()
        has_ov = inter["moe_has_overflow"][0]
        return out, lb_loss, bias_upd, has_ov

      body = jax.checkpoint(_fwd, policy=policy, prevent_cse=True) if use_remat else _fwd

      def _loss_and_aux(x_in, l_in, p_in, w0_in, w1_in, wo_in, w0b_in, w1b_in, wob_in):
        out, lb_loss, bias_upd, has_ov = body(x_in, l_in, p_in, w0_in, w1_in, wo_in, w0b_in, w1b_in, wob_in)
        loss = jnp.sum(out * cotangent_w) + lb_loss
        return loss, (out, lb_loss, bias_upd, has_ov)

      argnums = (0, 1, 2, 3, 4, 5, 6, 7, 8) if with_pre_bias else (0, 1, 3, 4, 5, 6, 7, 8)
      if not mlp_bias:
        argnums = tuple(a for a in argnums if a < 6)
      fn = jax.jit(jax.value_and_grad(_loss_and_aux, argnums=argnums, has_aux=True))
      args = (x, logits, pre_bias, w0, w1, wo, w0_b, w1_b, wo_b)
      (_, aux), grads = fn(*args)
      hlo = fn.lower(*args).as_text() if (num_chunks == 4 and use_remat and not mlp_bias and not with_pre_bias) else None
      return aux, grads, hlo

  (out_ref, lb_ref, bu_ref, ov_ref), grads_ref, hlo_ref = _run(False)
  (out_got, lb_got, bu_got, ov_got), grads_got, hlo_got = _run(True)

  # Forward output, lb_loss, bias_updates, has_overflow must match bit-for-bit!
  np.testing.assert_array_equal(np.asarray(out_got), np.asarray(out_ref))
  np.testing.assert_array_equal(np.asarray(lb_got), np.asarray(lb_ref))
  assert bu_ref is not None and bu_got is not None
  np.testing.assert_array_equal(np.asarray(bu_got), np.asarray(bu_ref))
  assert int(np.count_nonzero(np.asarray(bu_got))) > 0
  np.testing.assert_array_equal(np.asarray(ov_got), np.asarray(ov_ref))

  # Full backward gradients parity.
  for idx, (g_ref, g_got) in enumerate(zip(grads_ref, grads_got)):
    _assert_grad_parity(g_ref, g_got, rtol=1e-5, atol=1e-6, name=f"grad[{idx}]")

  # Confirm scan emits HLO while loops (forward, remat-forward, backward) instead of unrolling.
  if hlo_ref is not None and hlo_got is not None:
    assert hlo_got.count("while(") >= 3, f"Expected scan while loops in HLO, got {hlo_got.count('while(')}"
    assert hlo_got.count("while(") > hlo_ref.count("while(")
    assert len(hlo_got.splitlines()) < len(hlo_ref.splitlines())


def test_scan_vs_unrolled_fused_swiglu_gmm_olmoe3_emo_and_remat():
  """OLMoE3LatentRoutedMoE + moe_fused_swiglu_gmm=True + EMo + nnx.Rngs + outer jax.checkpoint."""
  batch, seq, emb_dim, latent_dim, mlp_dim, num_experts, top_k = 1, 16, 16, 8, 16, 8, 2
  common = dict(
      decoder_block="olmoe3",
      base_emb_dim=emb_dim,
      base_mlp_dim=mlp_dim,
      base_moe_mlp_dim=mlp_dim,
      moe_expert_input_dim=latent_dim,
      num_experts=num_experts,
      num_experts_per_tok=top_k,
      max_target_length=seq,
      per_device_batch_size=batch,
      megablox=True,
      use_tokamax_gmm=False,
      moe_fused_swiglu_gmm=True,
      # Small tile sizes matching our tiny test dimensions for CPU interpret mode.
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
      moe_a2a_token_chunks=4,
      emo_enabled=True,
      emo_causal_pool=True,
      emo_threshold_by_bisection=True,
      emo_min_document_expert_pool=4,
      emo_max_document_expert_pool=4,
      emo_eval_document_expert_pool=4,
      load_balance_loss_weight=0.05,
      check_vma=False,  # CPU Pallas interpret mode requires check_vma=False
  )
  x = jax.random.normal(jax.random.PRNGKey(11), (batch, seq, latent_dim), jnp.float32)
  gate_x = jax.random.normal(jax.random.PRNGKey(12), (batch, seq, emb_dim), jnp.float32)
  seg = jnp.concatenate([jnp.ones((batch, 6), jnp.int32), jnp.full((batch, seq - 6), 2, jnp.int32)], axis=1)
  cot_w = jax.random.normal(jax.random.PRNGKey(13), (batch, seq, latent_dim), jnp.float32)
  policy = jax.checkpoint_policies.save_only_these_names("decoder_layer_input")

  def _run(scan_chunks: bool):
    cfg = _make_cfg(**common, moe_a2a_scan_chunks=scan_chunks)
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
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
          dtype=jnp.float32,
          gate_in_features=emb_dim,
          rngs=nnx.Rngs(3),
      )
      graphdef, params, rest = nnx.split(layer, nnx.Param, ...)

      def _fwd(p, x_in, gx_in):
        x_in = adc.checkpoint_name(x_in, "decoder_layer_input")
        mod = nnx.merge(graphdef, p, rest)
        with nn.logical_axis_rules(cfg.logical_axis_rules):
          out, lb_loss, _ = mod(x_in, gate_inputs=gx_in, input_ids=seg)
        return out, lb_loss

      rematted = jax.checkpoint(_fwd, policy=policy, prevent_cse=True)

      def _loss(p, x_in, gx_in):
        out, lb_loss = rematted(p, x_in, gx_in)
        return jnp.sum(out * cot_w) + lb_loss, (out, lb_loss)

      (_, (out, lb)), (g_params, g_x, g_gx) = jax.jit(
          jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)
      )(params, x, gate_x)
      return out, lb, g_params.to_pure_dict(), g_x, g_gx

  out_ref, lb_ref, gp_ref, gx_ref, ggx_ref = _run(False)
  out_got, lb_got, gp_got, gx_got, ggx_got = _run(True)

  np.testing.assert_array_equal(np.asarray(out_got), np.asarray(out_ref))
  np.testing.assert_array_equal(np.asarray(lb_got), np.asarray(lb_ref))
  _assert_grad_parity(gx_ref, gx_got, rtol=1e-5, atol=1e-6, name="dx")
  _assert_grad_parity(ggx_ref, ggx_got, rtol=1e-5, atol=1e-6, name="dgate_x")
  for k in ("wi_0", "wi_1", "wo"):
    _assert_grad_parity(gp_ref[k], gp_got[k], rtol=1e-5, atol=1e-6, name=f"d{k}")
  _assert_grad_parity(gp_ref["gate"]["kernel"], gp_got["gate"]["kernel"], rtol=1e-5, atol=1e-6, name="dgate_kernel")


def _run_multidevice_suite():
  """4-device CPU test suite covering EP>1, shard_sizes not-None/None, defer_small_ars, overflow, required_rbf."""
  devices = np.array(jax.devices()[:4])
  assert devices.size == 4, f"Expected 4 devices, got {devices.size}"
  policy = jax.checkpoint_policies.save_only_these_names("decoder_layer_input")

  # ------------------------------------------------------------------
  # Suite 1: Production Track 1 cp-as-ep (CP=2, EP=2), shard_sizes NOT None
  #          (moe_a2a_expert_major=True), num in (2, 4), row_align in (1, 8),
  #          and shard_sizes None (moe_a2a_expert_major=False), plus pipeline precedence.
  # ------------------------------------------------------------------
  emb_dim, latent_dim, mlp_dim, num_experts, top_k = 16, 8, 16, 16, 2
  batch, seq = 4, 32
  x_np = np.asarray(jax.random.normal(jax.random.PRNGKey(21), (batch, seq, emb_dim), jnp.float32))
  cot_np = np.asarray(jax.random.normal(jax.random.PRNGKey(22), (batch, seq, latent_dim), jnp.float32))
  seg_np = np.asarray(
      [
          [1] * 32,
          [1] * 12 + [2] * 4 + [3] * 16,
          [1] * 8 + [2] * 8 + [3] * 8 + [4] * 8,
          [1] * 5 + [2] * 11 + [3] * 10 + [4] * 6,
      ],
      dtype=np.int32,
  )

  def _run_cp_as_ep(*, num_chunks, expert_major, row_align, scan_chunks, pipeline_chunks=False, cp=2, ep=2, check_vma=False):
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
        emo_enabled=True,
        emo_causal_pool=True,
        emo_min_document_expert_pool=4,
        emo_max_document_expert_pool=4,
        emo_eval_document_expert_pool=4,
        emo_threshold_by_bisection=True,
        moe_global_load_balancing=True,
        load_balance_loss_weight=0.05,
        use_ring_of_experts=False,
        moe_a2a_expert_major=expert_major,
        moe_a2a_row_align=row_align,
        moe_a2a_token_chunks=num_chunks,
        moe_a2a_scan_chunks=scan_chunks,
        moe_a2a_pipeline_chunks=pipeline_chunks,
        check_vma=check_vma,
    )
    mesh = (
        Mesh(devices.reshape((1, 1, cp, ep)), ("data", "fsdp", "context", "expert"))
        if use_cp_as_ep
        else Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    )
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
          dtype=jnp.float32,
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
      x_sh = jax.device_put(jnp.asarray(x_np[..., :latent_dim]), NamedSharding(mesh, P("expert", seq_ax, None)))
      gx_sh = jax.device_put(jnp.asarray(x_np), NamedSharding(mesh, P("expert", seq_ax, None)))
      seg_sh = jax.device_put(jnp.asarray(seg_np), NamedSharding(mesh, P("expert", seq_ax)))
      cot_sh = jax.device_put(jnp.asarray(cot_np), NamedSharding(mesh, P("expert", seq_ax, None)))
      graphdef, params, rest = nnx.split(layer, nnx.Param, ...)

      with mock.patch.object(jax.lax, "ragged_all_to_all", _cpu_ragged_all_to_all), olmoe3.emo_eval_pools():
        def _fwd(p, x_in, gx_in):
          x_in = adc.checkpoint_name(x_in, "decoder_layer_input")
          mod = nnx.merge(graphdef, p, rest)
          with nn.logical_axis_rules(cfg.logical_axis_rules):
            out, lb_loss, bias_upd = mod(x_in, gate_inputs=gx_in, input_ids=seg_sh)
          inter = nnx.state(mod, nnx.Intermediate).to_pure_dict()
          has_ov = inter["moe_has_overflow"][0]
          return out, lb_loss, bias_upd, has_ov

        rematted = jax.checkpoint(_fwd, policy=policy, prevent_cse=True)

        def _loss(p, x_in, gx_in):
          out, lb_loss, bias_upd, has_ov = rematted(p, x_in, gx_in)
          return jnp.sum(out * cot_sh) + lb_loss, (out, lb_loss, bias_upd, has_ov)

        fn = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True))
        (_, aux), (g_params, g_x, g_gx) = fn(params, x_sh, gx_sh)
        hlo = fn.lower(params, x_sh, gx_sh).as_text()
      return aux, g_params.to_pure_dict(), g_x, g_gx, hlo

  for num_chunks, expert_major, row_align, cp, ep, check_vma in [
      (2, True, 1, 2, 2, False),   # shard_sizes NOT None, num=2, CP=2 EP=2
      (4, True, 1, 2, 2, False),   # shard_sizes NOT None, num=4, CP=2 EP=2 (Track 1 / hero topology)
      (4, True, 8, 2, 2, False),   # shard_sizes NOT None, num=4, row_align=8 (arm2_t1_c4_ra8)
      (4, False, 1, 2, 2, False),  # shard_sizes None, num=4, CP=2 EP=2
      (4, True, 1, 1, 4, True),    # shard_sizes NOT None, num=4, EP=4, check_vma=True
  ]:
    (out_r, lb_r, bu_r, ov_r), gp_r, gx_r, ggx_r, hlo_r = _run_cp_as_ep(
        num_chunks=num_chunks,
        expert_major=expert_major,
        row_align=row_align,
        scan_chunks=False,
        cp=cp,
        ep=ep,
        check_vma=check_vma,
    )
    (out_g, lb_g, bu_g, ov_g), gp_g, gx_g, ggx_g, hlo_g = _run_cp_as_ep(
        num_chunks=num_chunks,
        expert_major=expert_major,
        row_align=row_align,
        scan_chunks=True,
        cp=cp,
        ep=ep,
        check_vma=check_vma,
    )
    tag = f"cp_as_ep(num={num_chunks},em={expert_major},ra={row_align},cp={cp},ep={ep},vma={check_vma})"
    np.testing.assert_array_equal(np.asarray(out_g), np.asarray(out_r), err_msg=f"{tag} out")
    np.testing.assert_array_equal(np.asarray(lb_g), np.asarray(lb_r), err_msg=f"{tag} lb")
    assert bu_r is None and bu_g is None, f"{tag} expected None bias_updates for OLMoE3"
    np.testing.assert_array_equal(np.asarray(ov_g), np.asarray(ov_r), err_msg=f"{tag} has_overflow")
    _assert_grad_parity(gx_r, gx_g, rtol=1e-5, atol=1e-6, name=f"{tag} dx")
    _assert_grad_parity(ggx_r, ggx_g, rtol=1e-5, atol=1e-6, name=f"{tag} dgate_x")
    for k in ("wi_0", "wi_1", "wo"):
      _assert_grad_parity(gp_r[k], gp_g[k], rtol=1e-5, atol=1e-6, name=f"{tag} d{k}")
    _assert_grad_parity(gp_r["gate"]["kernel"], gp_g["gate"]["kernel"], rtol=1e-5, atol=1e-6, name=f"{tag} dgate")
    assert hlo_g.count("while(") > hlo_r.count("while("), f"{tag}: expected scan HLO while loops"

  # Verify moe_a2a_pipeline_chunks=True takes precedence over moe_a2a_scan_chunks=True.
  (out_p0, lb_p0, bu_p0, _), gp_p0, gx_p0, ggx_p0, hlo_p0 = _run_cp_as_ep(
      num_chunks=4, expert_major=True, row_align=1, scan_chunks=False, pipeline_chunks=True
  )
  (out_p1, lb_p1, bu_p1, _), gp_p1, gx_p1, ggx_p1, hlo_p1 = _run_cp_as_ep(
      num_chunks=4, expert_major=True, row_align=1, scan_chunks=True, pipeline_chunks=True
  )
  np.testing.assert_array_equal(np.asarray(out_p1), np.asarray(out_p0))
  np.testing.assert_array_equal(np.asarray(lb_p1), np.asarray(lb_p0))
  assert bu_p0 is None and bu_p1 is None
  _assert_grad_parity(gx_p0, gx_p1, rtol=1e-6, atol=1e-7, name="pipeline_precedence dx")
  _assert_grad_parity(ggx_p0, ggx_p1, rtol=1e-6, atol=1e-7, name="pipeline_precedence dgate_x")
  assert hlo_p1.count("while(") == hlo_p0.count("while(")

  # ------------------------------------------------------------------
  # Suite 2: Ring-of-experts via _route_once_dispatch_in_chunks (num_moe_token_chunks=1,
  #          moe_a2a_token_chunks in (2, 4)) exercising defer_small_all_reduces=True/False,
  #          has_overflow=True/False, required_rbf non-None, pre_bias_logits non-None,
  #          and outer jax.checkpoint!
  # ------------------------------------------------------------------
  roe_batch, roe_seq, roe_emb, roe_mlp, roe_exp, roe_k = 8, 32, 32, 32, 8, 2
  roe_x_np = np.asarray(jax.random.normal(jax.random.PRNGKey(31), (roe_batch, roe_seq, roe_emb), jnp.float32))
  roe_l_np = np.asarray(jax.random.normal(jax.random.PRNGKey(32), (roe_batch, roe_seq, roe_exp), jnp.float32))
  roe_p_np = np.asarray(jax.nn.sigmoid(jax.random.normal(jax.random.PRNGKey(33), (roe_batch, roe_seq, roe_exp), jnp.float32)))
  roe_cot_np = np.asarray(jax.random.normal(jax.random.PRNGKey(34), (roe_batch, roe_seq, roe_emb), jnp.float32))

  def _run_roe(*, num_chunks, defer_small_ars, rbf, scan_chunks):
    cfg = _make_cfg(
        model_name="deepseek3-671b",
        decoder_block="deepseek",
        base_emb_dim=roe_emb,
        base_mlp_dim=roe_mlp,
        base_moe_mlp_dim=roe_mlp,
        num_experts=roe_exp,
        num_experts_per_tok=roe_k,
        n_routing_groups=-1,
        topk_routing_group=-1,
        routed_score_func="sigmoid",
        routed_scaling_factor=1.5,
        per_device_batch_size=2,
        ici_expert_parallelism=2,
        ici_fsdp_parallelism=2,
        max_target_length=roe_seq,
        use_ring_of_experts=True,
        use_ragged_sort=True,
        megablox=True,
        use_tokamax_gmm=False,
        wi_tile_fwd_batch_seq=16,
        wi_tile_fwd_embed_dim=16,
        wi_tile_fwd_mlp_dim=16,
        wi_tile_dlhs_batch_seq=16,
        wi_tile_dlhs_mlp_dim=16,
        wi_tile_dlhs_embed_dim=16,
        wi_tile_drhs_batch_seq=16,
        wi_tile_drhs_embed_dim=16,
        wi_tile_drhs_mlp_dim=16,
        wo_tile_fwd_batch_seq=16,
        wo_tile_fwd_mlp_dim=16,
        wo_tile_fwd_embed_dim=16,
        wo_tile_dlhs_batch_seq=16,
        wo_tile_dlhs_embed_dim=16,
        wo_tile_dlhs_mlp_dim=16,
        wo_tile_drhs_batch_seq=16,
        wo_tile_drhs_mlp_dim=16,
        wo_tile_drhs_embed_dim=16,
        ragged_gather_fallback=True,
        ragged_gather_reduce_fallback=True,
        ragged_buffer_factor=rbf,
        log_required_ragged_buffer_factor=True,
        num_moe_token_chunks=1,
        moe_a2a_token_chunks=num_chunks,
        moe_a2a_scan_chunks=scan_chunks,
        routed_bias=True,
        routed_bias_update_rate=0.01,
        load_balance_loss_weight=0.05,
        defer_small_all_reduces=defer_small_ars,
        check_vma=False,  # CPU fallback ragged sort
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh), nn.logical_axis_rules(cfg.logical_axis_rules):
      layer = moe.RoutedMoE(
          config=cfg,
          num_experts=roe_exp,
          num_experts_per_tok=roe_k,
          mesh=mesh,
          kernel_init=nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("embed", "mlp"),
          intermediate_dim=roe_mlp,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          rngs=nnx.Rngs(5),
      )
      w0, w1, wo = layer.wi_0[...], layer.wi_1[...], layer.wo[...]
      graphdef, state = nnx.split(layer)
      x_in = jnp.asarray(roe_x_np)
      l_in = jnp.asarray(roe_l_np)
      p_in = jnp.asarray(roe_p_np)
      cot_in = jnp.asarray(roe_cot_np)

      def _fwd(x_a, l_a, p_a, w0_a, w1_a, wo_a):
        x_a = adc.checkpoint_name(x_a, "decoder_layer_input")
        mod = nnx.merge(graphdef, state)
        with nn.logical_axis_rules(cfg.logical_axis_rules):
          out, lb_loss, bias_upd = mod.sparse_matmul(x_a, l_a, p_a, w0_a, w1_a, wo_a, None, None, None)
        inter = nnx.state(mod, nnx.Intermediate).to_pure_dict()
        has_ov = jnp.any(inter["moe_has_overflow"][0])
        req_rbf = inter["moe_required_rbf"][0]
        return out, lb_loss, bias_upd, has_ov, req_rbf

      rematted = jax.checkpoint(_fwd, policy=policy, prevent_cse=True)

      def _loss(x_a, l_a, p_a, w0_a, w1_a, wo_a):
        out, lb_loss, bias_upd, has_ov, req_rbf = rematted(x_a, l_a, p_a, w0_a, w1_a, wo_a)
        return jnp.sum(out * cot_in) + lb_loss, (out, lb_loss, bias_upd, has_ov, req_rbf)

      (_, (out, lb_loss, bias_upd, has_ov, req_rbf)), grads = jax.jit(
          jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)
      )(x_in, l_in, p_in, w0, w1, wo)
      bias_final = (
          moe.finalize_deferred_bias_signal(bias_upd, cfg) if defer_small_ars else bias_upd
      )
      return (out, lb_loss, bias_upd, bias_final, has_ov, req_rbf), grads

  for num_chunks in (2, 4):
    for defer_small_ars in (False, True):
      for rbf in (0.3, -1.0):
        (out_r, lb_r, bu_r, buf_r, ov_r, rbf_r), grads_r = _run_roe(
            num_chunks=num_chunks, defer_small_ars=defer_small_ars, rbf=rbf, scan_chunks=False
        )
        (out_g, lb_g, bu_g, buf_g, ov_g, rbf_g), grads_g = _run_roe(
            num_chunks=num_chunks, defer_small_ars=defer_small_ars, rbf=rbf, scan_chunks=True
        )
        tag = f"roe(num={num_chunks},defer={defer_small_ars},rbf={rbf})"
        np.testing.assert_array_equal(np.asarray(out_g), np.asarray(out_r), err_msg=f"{tag} out")
        np.testing.assert_array_equal(np.asarray(lb_g), np.asarray(lb_r), err_msg=f"{tag} lb")
        np.testing.assert_array_equal(np.asarray(bu_g), np.asarray(bu_r), err_msg=f"{tag} raw_bias_updates")
        np.testing.assert_array_equal(np.asarray(buf_g), np.asarray(buf_r), err_msg=f"{tag} finalized_bias_updates")
        if defer_small_ars:
          assert bu_g.shape == (2, num_chunks, roe_exp), f"{tag}: unexpected deferred shape {bu_g.shape}"
        else:
          assert bu_g.shape == (roe_exp,), f"{tag}: unexpected bias shape {bu_g.shape}"
        assert bool(ov_g) == bool(ov_r) == (rbf > 0), f"{tag}: has_overflow mismatch ({bool(ov_g)} vs {bool(ov_r)})"
        assert rbf_g is not None and rbf_r is not None
        np.testing.assert_array_equal(np.asarray(rbf_g), np.asarray(rbf_r), err_msg=f"{tag} required_rbf")
        assert float(rbf_g) > 0.0
        for name, gr, gg in zip(("dx", "dlogits", "dpre_bias_logits", "dw0", "dw1", "dwo"), grads_r, grads_g):
          _assert_grad_parity(gr, gg, rtol=1e-5, atol=1e-6, name=f"{tag} {name}")


def test_scan_vs_unrolled_multidevice_ep_shard_sizes_defer_ars_overflow_required_rbf():
  """Runs the 4-device EP/CP suite in-process when >=4 devices exist, else in an isolated subprocess."""
  if jax.device_count() >= 4:
    _run_multidevice_suite()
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
  assert proc.returncode == 0, f"4-device suite failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


if __name__ == "__main__":
  if "--run-multidevice" in sys.argv:
    _run_multidevice_suite()
    print("4-device multi-device scan_chunks suite PASSED")
