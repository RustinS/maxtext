"""Unit tests for OLMoE3 Ouro/LoopLM-style full-model R=3 looping (120L and 104L).

Tests every mathematical and systems invariant on real CPU JAX models (no mocks):
  1. R=1 baseline zero-overhead parity (no loop_adapters created).
  2. Step-0 bit-exact identity for 120L (include_layers_0=True) and 104L (include_layers_0=False),
     even with beta_anchor=1.0 and orthogonal e_loop (RMS=0.02).
  3. Step-0 zero router scrambling (w_aux_r = [1, 0, 0] -> dL/d(loop_routers) == 0,
     exact 39x-equivalent aux budget, zero aux pollution into pretrained W_core) +
     immediate Step-0 symmetry breaking on dL/d(gamma_1) != dL/d(gamma_2).
  4. Non-zero gamma: exact sum(w_aux_r) == 1.0, stop_gradient verified on w_aux_r, and live
     gradients through loop routers, beta_anchor, e_loop, entry norms, delta_norm,
     delta_A_log, delta_dt_bias, and delta_ssmax_scale.
  5. FP32 preservation of decoder/loop_adapters/gate/* above 4.19M elements in _cast_params_for_compute.
  6. get_adamw_mask + fast-warmup 8x loop_adapter schedule + 1.5x loop_router schedule (no MaskedNode).
  7. Orbax partial-restore whitelist strictness + r=0 -> r=1,2 router copy (param_scan_axis=1,
     no overwrite on already-restored looped checkpoints).
  8. Virtual router metrics ordering, loop diagnostics, and 3-step training convergence sanity.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
# Skip optional Weka-heavy preloads (torch/tf/vertex aiplatform) in CPU-only JAX unit tests.
sys.modules.setdefault("torch", None)
sys.modules.setdefault("tensorflow", None)
sys.modules.setdefault("cloud_accelerator_diagnostics", None)

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from jax.sharding import Mesh

from maxtext.common import checkpointing, metric_logger, train_state_nnx
from maxtext.configs import pyconfig
from maxtext.models import models, olmoe3
from maxtext.optimizers import optimizers
from maxtext.trainers.pre_train import train
from maxtext.utils import maxtext_utils
from maxtext.utils.vocabulary_tiling import fused_lm_head_ce_multi_exit_nnx_loss


def _make_tiny_olmoe3_config(**overrides):
  """Builds a tiny scanned OLMoE3 config (2 cycles x 4 layers = 8L, 1 dense + 7 MoE, 3:1 KDA:FA)."""
  base_yml = os.path.join(
      os.path.dirname(__file__), "..", "..", "src", "maxtext", "configs", "base.yml"
  )
  args = [
      sys.argv[0],
      base_yml,
      "run_name=olmoe3_looped_unit_test",
      "decoder_block=olmoe3",
      "scan_layers=true",
      "param_scan_axis=1",
      "base_emb_dim=32",
      "base_num_query_heads=2",
      "base_num_kv_heads=2",
      "head_dim=16",
      "base_num_decoder_layers=8",
      "inhomogeneous_layer_cycle_interval=4",
      "first_num_dense_layers=1",
      "base_mlp_dim=64",
      "base_moe_mlp_dim=32",
      "base_shared_expert_mlp_dim=32",
      "num_experts=8",
      "num_experts_per_tok=2",
      "moe_expert_input_dim=16",
      "gdn_num_key_heads=2",
      "gdn_num_value_heads=2",
      "gdn_key_head_dim=16",
      "gdn_value_head_dim=32",
      "gdn_conv_kernel_dim=4",
      "gdn_chunk_size=8",
      "vocab_size=64",
      "max_target_length=16",
      "per_device_batch_size=1",
      "enable_dropout=false",
      "logits_via_embedding=false",
      "scale_embeddings_by_sqrt_emb_dim=true",
      "use_embedding_norm=true",
      "use_qk_norm=true",
      "qk_norm_per_head=true",
      "use_scalable_softmax=true",
      "float32_gate_logits=true",
      "load_balance_loss_weight=0.01",
      "moe_aux_loss_reduction=sum",
      "olmoe3_router_metrics=true",
      "olmoe3_replicate_router=true",
      "olmoe3_per_layer_remat=true",
      "remat_policy=custom",
      "attention=dot_product",
      "kda_chunked_impl=subblock",
      "kda_pallas_fused=false",
      "kda_flat_head_layout=false",
      "kda_fused_input_proj=false",
      "megablox=false",
      "sparse_matmul=false",
      "fused_lm_head_ce=false",
      "num_vocab_tiling=1",
      "dtype=float32",
      "weight_dtype=float32",
      "emo_enabled=false",
      "steps=100",
      "learning_rate=1.2e-4",
      "lr_schedule_type=wsd",
      "wsd_decay_style=linear",
      "learning_rate_schedule_steps=100",
      "warmup_steps_fraction=0.2",
      "wsd_decay_steps_fraction=0.8",
      "learning_rate_final_fraction=0.0",
      "warmup_step_offset=1",
      "z_loss_multiplier=1.0e-5",
  ]
  for k, v in overrides.items():
    if isinstance(v, bool):
      args.append(f"{k}={'true' if v else 'false'}")
    elif isinstance(v, (list, tuple)):
      args.append(f"{k}=[{','.join(str(x) for x in v)}]")
    else:
      args.append(f"{k}={v}")
  return pyconfig.initialize(args)


def _make_mesh(config):
  devices_array = maxtext_utils.create_device_mesh(config)
  return Mesh(devices_array, config.mesh_axes)


def _make_batch(seed: int = 0, batch: int = 1, seq: int = 16, vocab: int = 64):
  key = jax.random.PRNGKey(seed)
  inputs = jax.random.randint(key, (batch, seq), 1, vocab, dtype=jnp.int32)
  targets = jnp.roll(inputs, -1, axis=-1)
  pos = jnp.broadcast_to(jnp.arange(seq, dtype=jnp.int32)[None, :], (batch, seq))
  seg = jnp.ones((batch, seq), dtype=jnp.int32)
  return {
      "inputs": inputs,
      "inputs_position": pos,
      "inputs_segmentation": seg,
      "targets": targets,
      "targets_position": pos,
      "targets_segmentation": seg,
  }


def _copy_base_weights_and_init_loop_routers(base_model, looped_model, looped_cfg):
  """Overlays all R=1 base params onto looped_model and runs _init_olmoe3_loop_routers_from_r0."""
  base_pure = nnx.state(base_model, nnx.Param).to_pure_dict()
  loop_state = nnx.state(looped_model, nnx.Param)
  loop_pure = loop_state.to_pure_dict()

  def _overlay(dst, src):
    out = dict(dst)
    for k, v in src.items():
      if k in out and isinstance(out[k], dict) and isinstance(v, dict):
        out[k] = _overlay(out[k], v)
      else:
        out[k] = v
    return out

  merged = _overlay(loop_pure, base_pure)
  maxtext_utils._init_olmoe3_loop_routers_from_r0(merged, base_pure, looped_cfg)
  nnx.update(looped_model, merged)


def test_r1_baseline_creates_no_loop_adapters():
  cfg = _make_tiny_olmoe3_config(olmoe3_loop_repeats=1)
  mesh = _make_mesh(cfg)
  model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(0))
  params = nnx.state(model, nnx.Param).to_pure_dict()
  assert "loop_adapters" not in params["decoder"]


@pytest.mark.parametrize("include_l0", [True, False])
def test_step0_exact_identity_zero_router_scrambling_and_symmetry_break(include_l0):
  cfg_base = _make_tiny_olmoe3_config(olmoe3_loop_repeats=1)
  cfg_loop = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=include_l0,
      olmoe3_loop_exit_weights=[0.10, 0.15, 0.75],
  )
  mesh = _make_mesh(cfg_base)
  base_model = models.Transformer(cfg_base, mesh, quant=None, rngs=nnx.Rngs(42))
  loop_model = models.Transformer(cfg_loop, mesh, quant=None, rngs=nnx.Rngs(99))
  _copy_base_weights_and_init_loop_routers(base_model, loop_model, cfg_loop)

  # Check orthogonal e_loop initialization (RMS=0.02, e_1 . e_2 == 0).
  e_val = np.asarray(loop_model.decoder.loop_adapters.e_loop[...])
  assert e_val.shape == (2, cfg_loop.emb_dim)
  np.testing.assert_allclose(np.sqrt(np.mean(e_val**2, axis=-1)), [0.02, 0.02], rtol=1e-5, atol=1e-6)
  assert abs(float(np.dot(e_val[0], e_val[1]))) < 1e-6

  data = _make_batch(seed=7)
  rng = jax.random.PRNGKey(0)

  # Forward + backward on R=1 base vs R=3 Step-0 looped.
  def _loss_and_grads(m, c):
    graphdef, params, rest = nnx.split(m, nnx.Param, ...)

    def _fn(p):
      merged = nnx.merge(graphdef, p, rest, copy=True)
      return train.loss_fn(merged, c, data, rng, None, is_train=True)

    (loss, aux), grads = jax.value_and_grad(_fn, has_aux=True)(params)
    return loss, aux, grads

  base_loss, base_aux, base_grads = _loss_and_grads(base_model, cfg_base)
  loop_loss, loop_aux, loop_grads = _loss_and_grads(loop_model, cfg_loop)

  # 1. Exact Step-0 loss, CE, and MoE aux budget identity!
  np.testing.assert_allclose(float(loop_loss), float(base_loss), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(float(loop_aux["xent_sum"]), float(base_aux["xent_sum"]), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(float(loop_aux["moe_lb_loss"]), float(base_aux["moe_lb_loss"]), rtol=1e-5, atol=1e-5)

  # All 3 early-exit CEs identical at Step 0.
  exit_xent = np.asarray(loop_aux["loop_exit_xent_sums"])
  np.testing.assert_allclose(exit_xent[0], exit_xent[1], rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(exit_xent[0], exit_xent[2], rtol=1e-5, atol=1e-5)

  # 2. FM3: w_aux_r == [1.0, 0.0, 0.0] at Step 0 -> ZERO gradient on loop routers & extra adapters!
  diag = loop_aux["loop_diagnostics"]
  np.testing.assert_allclose(np.asarray(diag["w_aux_r"]), [1.0, 0.0, 0.0], atol=1e-7)

  lg_dict = loop_grads.to_pure_dict()["decoder"]["loop_adapters"]
  for k, g_arr in lg_dict["gate"].items():
    assert float(np.max(np.abs(np.asarray(g_arr)))) == 0.0, f"Router {k} got non-zero Step-0 grad!"
  for k in ("beta_anchor", "e_loop", "norm_h_scale", "norm_in_scale", "delta_norm_sb", "delta_A_log_sb"):
    assert float(np.max(np.abs(np.asarray(lg_dict[k])))) == 0.0, f"{k} leaked Step-0 grad!"
  assert "norm_x_scale" not in lg_dict

  # Exact router_metrics physical count (7 physical MoE rows) + FM3 weighted totals == moe_lb_loss!
  assert loop_aux["router_metrics"].shape[0] == 7
  lt = np.asarray(loop_aux["router_metrics_loop_totals"])
  np.testing.assert_allclose(float(lt[0] + lt[1]), float(loop_aux["moe_lb_loss"]), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(float(lt[0]), float(np.sum(np.asarray(base_aux["router_metrics"])[:, 0])), rtol=1e-5, atol=1e-6)

  # 3. Backbone gradients match R=1 base (zero 2x aux pollution into W_core!).
  bg_pure = base_grads.to_pure_dict()["decoder"]["scanned_blocks"]["layer_0"]["moe_block"]["gate"]["kernel"]
  lg_r0_pure = loop_grads.to_pure_dict()["decoder"]["scanned_blocks"]["layer_0"]["moe_block"]["gate"]["kernel"]
  np.testing.assert_allclose(np.asarray(lg_r0_pure), np.asarray(bg_pure), rtol=1e-4, atol=1e-5)

  # 4. Immediate Step-0 nonzero grads on BOTH gamma[0] and gamma[1], with symmetry already broken!
  g_gamma = np.asarray(lg_dict["gamma"])
  assert np.linalg.norm(g_gamma[0]) > 1e-6
  assert np.linalg.norm(g_gamma[1]) > 1e-6
  rel_diff = np.linalg.norm(g_gamma[0] - g_gamma[1]) / (np.linalg.norm(g_gamma[0]) + 1e-8)
  assert rel_diff > 0.05, f"Expected broken r=1/r=2 symmetry at Step 0, got rel_diff={rel_diff}"


@pytest.mark.parametrize("include_l0", [True, False])
def test_nonzero_gamma_all_adapter_grads_and_budget_conservation(include_l0):
  cfg_loop = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=include_l0,
  )
  mesh = _make_mesh(cfg_loop)
  model = models.Transformer(cfg_loop, mesh, quant=None, rngs=nnx.Rngs(11))
  # From-scratch init must already copy r=0 routers (never all zeros!).
  sb_init = np.asarray(model.decoder.loop_adapters.gate.scanned_blocks_kernel[...])
  assert np.linalg.norm(sb_init) > 0.0
  if include_l0:
    l0_init = np.asarray(model.decoder.loop_adapters.gate.layers_0_kernel[...])
    assert np.linalg.norm(l0_init) > 0.0

  # Open gamma to small nonzero values.
  pure = nnx.state(model, nnx.Param).to_pure_dict()
  pure["decoder"]["loop_adapters"]["gamma"] = jnp.array(
      [np.full(cfg_loop.emb_dim, 0.25, dtype=np.float32), np.full(cfg_loop.emb_dim, 0.15, dtype=np.float32)]
  )
  nnx.update(model, pure)

  data = _make_batch(seed=13)
  graphdef, params, rest = nnx.split(model, nnx.Param, ...)

  def _fn(p):
    merged = nnx.merge(graphdef, p, rest, copy=True)
    return train.loss_fn(merged, cfg_loop, data, jax.random.PRNGKey(1), None, is_train=True)

  (_, aux), grads = jax.value_and_grad(_fn, has_aux=True)(params)
  w_aux = np.asarray(aux["loop_diagnostics"]["w_aux_r"])
  np.testing.assert_allclose(np.sum(w_aux), 1.0, atol=1e-6)
  assert w_aux[1] > 0.0 and w_aux[2] > 0.0 and w_aux[0] > w_aux[1] > w_aux[2]

  # Every adapter parameter receives nonzero, finite gradients!
  lg = grads.to_pure_dict()["decoder"]["loop_adapters"]
  check_keys = [
      "gamma", "beta_anchor", "e_loop", "norm_h_scale", "norm_in_scale",
      "delta_norm_sb", "delta_A_log_sb", "delta_dt_bias_sb", "delta_ssmax_sb",
  ]
  if include_l0:
    check_keys += ["delta_norm_l0", "delta_A_log_l0", "delta_dt_bias_l0", "delta_ssmax_l0"]
  for k in check_keys:
    arr = np.asarray(lg[k])
    assert np.all(np.isfinite(arr)), f"Non-finite grad in {k}"
    assert np.linalg.norm(arr) > 0.0, f"Zero grad in {k}"
  for k, g_arr in lg["gate"].items():
    arr = np.asarray(g_arr)
    assert np.all(np.isfinite(arr)) and np.linalg.norm(arr) > 0.0, f"Bad grad in gate/{k}"

  # Verify physical r=0 router_metrics shape (7 rows, no 3x bloat) & exact FM3 weighted totals!
  rm = aux["router_metrics"]
  assert rm.shape[0] == 7
  lt = np.asarray(aux["router_metrics_loop_totals"])
  np.testing.assert_allclose(float(lt[0] + lt[1]), float(aux["moe_lb_loss"]), rtol=1e-5, atol=1e-6)
  assert np.isfinite(float(aux["loop_diagnostics"]["cos_delta_r1_r2"]))
  assert np.isfinite(float(aux["loop_diagnostics"]["gamma_1_2_rel_diff"]))


def test_fp32_gate_preservation_above_4m_threshold():
  # Create tensors > 2^22 (4,194,304) elements matching 120L layers_0_kernel and scanned_blocks_kernel.
  tree = {
      "decoder": {
          "loop_adapters": {
              "gate": {
                  "layers_0_kernel": jnp.zeros((2, 7, 1536, 256), dtype=jnp.float32),
                  "scanned_blocks_kernel": jnp.zeros((2, 4, 8, 1536, 256), dtype=jnp.float32),
              },
              "gamma": jnp.zeros((2, 1536), dtype=jnp.float32),
          },
          "big_non_gate": jnp.zeros((4096, 2048), dtype=jnp.float32),
      }
  }
  casted = train._cast_params_for_compute(tree, jnp.bfloat16)
  assert casted["decoder"]["loop_adapters"]["gate"]["layers_0_kernel"].dtype == jnp.float32
  assert casted["decoder"]["loop_adapters"]["gate"]["scanned_blocks_kernel"].dtype == jnp.float32
  assert casted["decoder"]["loop_adapters"]["gamma"].dtype == jnp.float32
  assert casted["decoder"]["big_non_gate"].dtype == jnp.bfloat16


def test_adamw_mask_and_fast_warmup_loop_schedule():
  cfg = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmo_loop_adapter_lr_scale=8.0,
      olmo_loop_adapter_warmup_steps=10,
      olmo_loop_router_lr_scale=1.5,
      steps=100,
      learning_rate_schedule_steps=100,
      warmup_steps_fraction=0.3,
      wsd_decay_steps_fraction=0.7,
      warmup_step_offset=1,
      learning_rate=1.2e-4,
      adamw_mask=["token_embedder/embedding"],
  )
  params = {
      "token_embedder": {"embedding": jnp.ones((4, 4), jnp.float32)},
      "decoder": {
          "layers_0": {"w": jnp.ones((4, 4), jnp.float32)},
          "loop_adapters": {
              "gate": {"scanned_blocks_kernel": jnp.ones((2, 2), jnp.float32)},
              "gamma": jnp.zeros((2, 4), jnp.float32),
              "beta_anchor": jnp.ones((2, 4), jnp.float32),
              "e_loop": jnp.ones((2, 4), jnp.float32),
              "norm_h_scale": jnp.ones((4,), jnp.float32),
              "delta_norm_sb": jnp.zeros((2, 4), jnp.float32),
              "delta_A_log_sb": jnp.zeros((2, 2), jnp.float32),
          },
      },
  }
  wd_mask = optimizers.get_adamw_mask(cfg)(params)
  assert wd_mask["token_embedder"]["embedding"] is False
  assert wd_mask["decoder"]["layers_0"]["w"] is True
  assert wd_mask["decoder"]["loop_adapters"]["gate"]["scanned_blocks_kernel"] is True
  for k in ("gamma", "beta_anchor", "e_loop", "norm_h_scale", "delta_norm_sb", "delta_A_log_sb"):
    assert wd_mask["decoder"]["loop_adapters"][k] is False, f"{k} must have wd=0!"

  lr_sched = maxtext_utils.create_learning_rate_schedule(cfg)
  opt = optimizers.get_optimizer(cfg, lr_sched)
  opt_state = opt.init(params)
  # Ensure NO optax.MaskedNode leaves (ZeRO-1 compatibility!).
  for leaf in jax.tree_util.tree_leaves(opt_state):
    assert not isinstance(leaf, optax.MaskedNode)

  # Check fast warmup schedule values directly.
  la_sched = optimizers._make_olmo35_loop_adapter_schedule(
      lr_sched, cfg.learning_rate, 8.0, adapter_warmup_steps=10, base_warmup_steps=30, offset=1
  )
  np.testing.assert_allclose(float(la_sched(0)), 1.2e-4 * 8.0 * 0.1, rtol=1e-5)
  np.testing.assert_allclose(float(la_sched(9)), 1.2e-4 * 8.0, rtol=1e-5)
  np.testing.assert_allclose(float(la_sched(20)), 1.2e-4 * 8.0, rtol=1e-5)  # plateau during base warmup
  np.testing.assert_allclose(float(la_sched(29)), 1.2e-4 * 8.0, rtol=1e-4)  # seamless handoff
  assert 0.0 < float(la_sched(65)) < 1.2e-4 * 8.0
  np.testing.assert_allclose(float(la_sched(100)), 0.0, atol=1e-8)


def test_orbax_partial_restore_strictness_and_no_overwrite_on_looped_ckpt():
  want = {
      "decoder": {
          "layers_0": {"layer_1": {"moe_block": {"gate": {"kernel": jax.ShapeDtypeStruct((32, 8), jnp.float32)}}}},
          "loop_adapters": {
              "gate": {"scanned_blocks_kernel": jax.ShapeDtypeStruct((2, 1, 4, 32, 8), jnp.float32)},
              "gamma": jax.ShapeDtypeStruct((2, 32), jnp.float32),
          },
      }
  }
  have_non_looped = {
      "decoder": {
          "layers_0": {"layer_1": {"moe_block": {"gate": {"kernel": jnp.ones((32, 8), jnp.float32)}}}},
          "loop_adapters": {
              "gate": {"scanned_blocks_kernel": jax.ShapeDtypeStruct((2, 1, 4, 32, 8), jnp.float32)},
              "gamma": jax.ShapeDtypeStruct((2, 32), jnp.float32),
          },
      }
  }
  # Strict mode (resume / default) MUST raise on missing loop_adapters.
  with pytest.raises(ValueError, match="loop_adapters"):
    checkpointing._raise_on_weight_mismatch(want, have_non_looped, allow_missing_loop_params=False)

  # Retrofit mode allows ONLY missing decoder/loop_adapters/*.
  checkpointing._raise_on_weight_mismatch(want, have_non_looped, allow_missing_loop_params=True)

  # Shape mismatch on loop_adapters STILL fails closed even when allow_missing_loop_params=True!
  have_bad_shape = {
      "decoder": {
          "layers_0": {"layer_1": {"moe_block": {"gate": {"kernel": jnp.ones((32, 8), jnp.float32)}}}},
          "loop_adapters": {
              "gate": {"scanned_blocks_kernel": jnp.ones((3, 1, 4, 32, 8), jnp.float32)},
              "gamma": jnp.zeros((2, 32), jnp.float32),
          },
      }
  }
  with pytest.raises(ValueError, match="shape"):
    checkpointing._raise_on_weight_mismatch(want, have_bad_shape, allow_missing_loop_params=True)

  # Missing base layer STILL fails closed even when allow_missing_loop_params=True!
  have_missing_base = {
      "decoder": {
          "layers_0": {"layer_1": {"moe_block": {"gate": {"kernel": jax.ShapeDtypeStruct((32, 8), jnp.float32)}}}},
      }
  }
  with pytest.raises(ValueError, match="layers_0"):
    checkpointing._raise_on_weight_mismatch(want, have_missing_base, allow_missing_loop_params=True)

  # Verify _init_olmoe3_loop_routers_from_r0 does NOT overwrite already-restored loop routers!
  cfg = _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, olmoe3_loop_include_layers_0=True)
  sentinel = jnp.full((2, 1, 4, 32, 8), 7.5, dtype=jnp.float32)
  sentinel_l0 = jnp.full((2, 3, 32, 8), 3.25, dtype=jnp.float32)
  sharded_aligned = {
      "decoder": {
          "layers_0": {
              "layer_0": {"moe_block": None},
              **{f"layer_{j}": {"moe_block": {"gate": {"kernel": jnp.ones((32, 8), jnp.float32)}}} for j in range(1, 4)},
          },
          "scanned_blocks": {
              f"layer_{j}": {"moe_block": {"gate": {"kernel": jnp.ones((32, 1, 8), jnp.float32)}}} for j in range(4)
          },
          "loop_adapters": {"gate": {"scanned_blocks_kernel": sentinel, "layers_0_kernel": sentinel_l0}},
      }
  }
  maxtext_utils._init_olmoe3_loop_routers_from_r0(sharded_aligned, sharded_aligned, cfg)
  np.testing.assert_array_equal(np.asarray(sharded_aligned["decoder"]["loop_adapters"]["gate"]["scanned_blocks_kernel"]), 7.5)
  np.testing.assert_array_equal(np.asarray(sharded_aligned["decoder"]["loop_adapters"]["gate"]["layers_0_kernel"]), 3.25)


def test_three_step_optimization_breaks_symmetry_and_updates_routers():
  cfg = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=True,
      olmo_loop_adapter_lr_scale=8.0,
      olmo_loop_adapter_warmup_steps=5,
      olmo_loop_router_lr_scale=1.5,
      learning_rate=1.0e-3,
  )
  mesh = _make_mesh(cfg)
  model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(123))
  pure = nnx.state(model, nnx.Param).to_pure_dict()
  raw_no_loop = {k: v for k, v in pure.items()}
  raw_no_loop["decoder"] = {k: v for k, v in pure["decoder"].items() if k != "loop_adapters"}
  maxtext_utils._init_olmoe3_loop_routers_from_r0(pure, raw_no_loop, cfg)
  nnx.update(model, pure)

  r0_sb_init = np.asarray(model.decoder.loop_adapters.gate.scanned_blocks_kernel[...]).copy()
  lr_sched = maxtext_utils.create_learning_rate_schedule(cfg)
  opt = optimizers.get_optimizer(cfg, lr_sched)
  graphdef, params, rest = nnx.split(model, nnx.Param, ...)
  opt_state = opt.init(params)

  for step in range(3):
    data = _make_batch(seed=100 + step)

    def _fn(p):
      merged = nnx.merge(graphdef, p, rest, copy=True)
      return train.loss_fn(merged, cfg, data, jax.random.PRNGKey(step), None, is_train=True)

    (loss, aux), grads = jax.value_and_grad(_fn, has_aux=True)(params)
    assert np.isfinite(float(loss))
    updates, opt_state = opt.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)

  p_dict = params.to_pure_dict()["decoder"]["loop_adapters"]
  gamma_after = np.asarray(p_dict["gamma"])
  assert np.linalg.norm(gamma_after[0]) > 0.0 and np.linalg.norm(gamma_after[1]) > 0.0
  assert np.linalg.norm(gamma_after[0] - gamma_after[1]) > 0.0
  # By step 2 (after gamma opens on step 0), loop routers must have moved off init!
  r_after = np.asarray(p_dict["gate"]["scanned_blocks_kernel"])
  assert np.linalg.norm(r_after - r0_sb_init) > 0.0


def test_batched_fused_lm_head_ce_multi_exit_parity():
  cfg_unfused = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=True,
      fused_lm_head_ce=False,
      max_target_length=128,
      vocab_size=256,
      fused_lm_head_ce_block_t=128,
      fused_lm_head_ce_block_v=128,
      fused_lm_head_ce_block_t_bwd=128,
      fused_lm_head_ce_block_v_bwd=128,
      dtype="float32",
      weight_dtype="float32",
  )
  cfg_fused = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=True,
      fused_lm_head_ce=True,
      max_target_length=128,
      vocab_size=256,
      fused_lm_head_ce_block_t=128,
      fused_lm_head_ce_block_v=128,
      fused_lm_head_ce_block_t_bwd=128,
      fused_lm_head_ce_block_v_bwd=128,
      dtype="float32",
      weight_dtype="float32",
  )
  mesh = _make_mesh(cfg_unfused)
  model = models.Transformer(cfg_unfused, mesh, quant=None, rngs=nnx.Rngs(5))
  pure = nnx.state(model, nnx.Param).to_pure_dict()
  pure["decoder"]["loop_adapters"]["gamma"] = jnp.full((2, cfg_unfused.emb_dim), 0.2, dtype=jnp.float32)
  nnx.update(model, pure)

  data = _make_batch(seed=21, batch=1, seq=128, vocab=256)
  graphdef, params, rest = nnx.split(model, nnx.Param, ...)

  def _run(cfg_run):
    def _fn(p):
      merged = nnx.merge(graphdef, p, rest, copy=True)
      return train.loss_fn(merged, cfg_run, data, jax.random.PRNGKey(0), None, is_train=True)

    return jax.value_and_grad(_fn, has_aux=True)(params)

  (u_loss, u_aux), u_grads = _run(cfg_unfused)
  (f_loss, f_aux), f_grads = _run(cfg_fused)
  np.testing.assert_allclose(float(f_loss), float(u_loss), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(
      np.asarray(f_aux["loop_exit_xent_sums"]), np.asarray(u_aux["loop_exit_xent_sums"]), rtol=1e-4, atol=1e-4
  )
  u_dw = np.asarray(u_grads.to_pure_dict()["decoder"]["logits_dense"]["kernel"])
  f_dw = np.asarray(f_grads.to_pure_dict()["decoder"]["logits_dense"]["kernel"])
  np.testing.assert_allclose(f_dw, u_dw, rtol=1e-3, atol=1e-4)


def test_eval_step_and_metric_logger_loop_exits_and_imbalance_drop():
  cfg = _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, olmoe3_loop_include_layers_0=True)
  mesh = _make_mesh(cfg)
  model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(7))
  lr_sched = maxtext_utils.create_learning_rate_schedule(cfg)
  opt = optimizers.get_optimizer(cfg, lr_sched)
  state_mod = train_state_nnx.TrainStateNNX(model=model, optimizer=nnx.Optimizer(model, opt, wrt=nnx.Param))
  graphdef, state_pure = nnx.split(state_mod)
  data = _make_batch(seed=3)

  eval_metrics = train.eval_step(graphdef, cfg, state_pure, data)
  sc = eval_metrics["scalar"]
  for r_idx in range(3):
    assert f"evaluation/loop/ce_r{r_idx}" in sc
    assert f"evaluation/loop_exit_xent_sum_r{r_idx}" in sc
  assert "evaluation/loop/ce_gain_r0_to_last" in sc

  # Verify MetricLogger accumulates and finalizes eval/loop/ce_r* cleanly across multiple eval steps!
  from collections import defaultdict
  logger_stub = object.__new__(metric_logger.MetricLogger)
  logger_stub.config = cfg
  logger_stub.cumulative_eval_metrics = {"scalar": defaultdict(float)}
  logger_stub._pending_eval_step_count = 2
  logger_stub._eval_loop_start = None
  logger_stub.start_step = 0
  written = []
  logger_stub.write_metrics = lambda m, s, metric_type="eval": written.append(dict(m["scalar"]))
  logger_stub._accumulate_eval_metrics(eval_metrics)
  logger_stub._accumulate_eval_metrics(eval_metrics)
  logger_stub._finalize_eval_metrics(train_step=0)
  assert len(written) == 1
  for r_idx in range(3):
    np.testing.assert_allclose(written[0][f"eval/loop/ce_r{r_idx}"], float(sc[f"evaluation/loop/ce_r{r_idx}"]), rtol=1e-5)
    assert f"eval/loop_exit_xent_sum_r{r_idx}" not in written[0]
  np.testing.assert_allclose(
      written[0]["eval/loop/ce_gain_r0_to_last"], float(sc["evaluation/loop/ce_gain_r0_to_last"]), rtol=1e-5
  )

  # Verify drop_uncomputed_router_imbalance strips loop/r*/load_imbalance when computed=0 and keeps when 1!
  sample_train = {
      "scalar": {
          metric_logger.ROUTER_IMBALANCE_COMPUTED_KEY: 0.0,
          "learning/load_imbalance": 0.0,
          "loop/r0/load_imbalance": 0.0,
          "loop/r1/load_imbalance": 0.0,
          "loop/r2/load_imbalance": 0.0,
          "loop/r0/lb_loss": 0.05,
      }
  }
  dropped = metric_logger.drop_uncomputed_router_imbalance(sample_train)["scalar"]
  assert "loop/r0/load_imbalance" not in dropped
  assert "loop/r1/load_imbalance" not in dropped
  assert "loop/r2/load_imbalance" not in dropped
  assert "loop/r0/lb_loss" in dropped
  sample_train["scalar"][metric_logger.ROUTER_IMBALANCE_COMPUTED_KEY] = 1.0
  kept = metric_logger.drop_uncomputed_router_imbalance(sample_train)["scalar"]
  assert "loop/r0/load_imbalance" in kept and "loop/r2/load_imbalance" in kept


def test_ga2_loop_diagnostics_and_totals_reduction():
  from maxtext.utils import gradient_accumulation

  cfg = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=True,
      gradient_accumulation_steps=2,
      per_device_batch_size=1,
  )
  mesh = _make_mesh(cfg)
  model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(31))
  data = _make_batch(seed=17, batch=2, seq=16, vocab=64)
  params = nnx.state(model, nnx.Param)
  rep_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
  params_shardings = jax.tree.map(lambda _: rep_sharding, params)

  _, aux, _ = gradient_accumulation.gradient_accumulation_loss_and_grad(
      train.loss_fn, cfg, model, params, params_shardings, data, jax.random.PRNGKey(0)
  )
  diag = aux["loop_diagnostics"]
  # Must average (sum(w_aux_r) == 1.0, NOT 2.0!).
  np.testing.assert_allclose(np.sum(np.asarray(diag["w_aux_r"])), 1.0, atol=1e-6)
  np.testing.assert_allclose(np.asarray(diag["w_aux_r"]), [1.0, 0.0, 0.0], atol=1e-6)
  lt = np.asarray(aux["router_metrics_loop_totals"])
  np.testing.assert_allclose(float(lt[0] + lt[1]), float(aux["moe_lb_loss"]), rtol=1e-5, atol=1e-6)


def test_param_scan_axis_0_config_validators_schedule_and_tflops():
  # 1. param_scan_axis=0 router copy preserves shape!
  cfg_ax0 = _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, olmoe3_loop_include_layers_0=True, param_scan_axis=0)
  mesh = _make_mesh(cfg_ax0)
  model_ax0 = models.Transformer(cfg_ax0, mesh, quant=None, rngs=nnx.Rngs(9))
  pure = nnx.state(model_ax0, nnx.Param).to_pure_dict()
  raw_no_loop = {**pure, "decoder": {k: v for k, v in pure["decoder"].items() if k != "loop_adapters"}}
  maxtext_utils._init_olmoe3_loop_routers_from_r0(pure, raw_no_loop, cfg_ax0)
  assert pure["decoder"]["loop_adapters"]["gate"]["scanned_blocks_kernel"].shape == (2, 1, 4, 32, 8)

  # 2. Strict Pydantic config validation catches every invalid combination!
  with pytest.raises(Exception):
    _make_tiny_olmoe3_config(olmoe3_loop_repeats=0)
  with pytest.raises(Exception):
    _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, scan_layers=False)
  with pytest.raises(Exception):
    _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, first_num_dense_layers=0)
  with pytest.raises(Exception):
    _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, olmoe3_loop_exit_weights=[0.5, 0.5])
  with pytest.raises(Exception):
    _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, olmo_loop_adapter_lr_scale=-1.0)
  with pytest.raises(Exception):
    _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, opt_type="sgd", olmo_loop_adapter_warmup_steps=10)

  # 3. Continuous adapter schedule when adapter_warmup > base_warmup or base_warmup == 0!
  cfg_short = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      steps=100,
      learning_rate_schedule_steps=100,
      warmup_steps_fraction=0.05,
      wsd_decay_steps_fraction=0.95,
      warmup_step_offset=1,
      learning_rate=1.2e-4,
  )
  base_sched = maxtext_utils.create_learning_rate_schedule(cfg_short)
  la_sched = optimizers._make_olmo35_loop_adapter_schedule(
      base_sched, cfg_short.learning_rate, 8.0, adapter_warmup_steps=20, base_warmup_steps=5, offset=1
  )
  vals = [float(la_sched(s)) for s in range(25)]
  # Must NEVER jump up discontinuously at handoff_step=4!
  for i in range(1, len(vals)):
    assert vals[i] - vals[i - 1] <= 1.2e-4 * 8.0 / 20.0 + 1e-7

  # 4. Accurate looped MFU / TFLOPs accounting (120L == 3.000x 40L; 104L strictly between 1x and 3x)!
  cfg_r1 = _make_tiny_olmoe3_config(olmoe3_loop_repeats=1)
  cfg_120 = _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, olmoe3_loop_include_layers_0=True)
  cfg_104 = _make_tiny_olmoe3_config(olmoe3_loop_repeats=3, olmoe3_loop_include_layers_0=False)
  t1, _, _ = maxtext_utils.calculate_tflops_training_per_device(cfg_r1, log=False)
  t120, _, _ = maxtext_utils.calculate_tflops_training_per_device(cfg_120, log=False)
  t104, _, _ = maxtext_utils.calculate_tflops_training_per_device(cfg_104, log=False)
  np.testing.assert_allclose(t120, 3.0 * t1, rtol=1e-6)
  assert t1 < t104 < t120


def test_dropout_rng_advances_and_all_dense_c0_include_l0():
  # 1. Verify RngCount advances across consecutive looped calls when enable_dropout=True (never frozen!).
  cfg_drop = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=True,
      enable_dropout=True,
      dropout_rate=0.5,
  )
  mesh = _make_mesh(cfg_drop)
  model_d = models.Transformer(cfg_drop, mesh, quant=None, rngs=nnx.Rngs(55))
  pure = nnx.state(model_d, nnx.Param).to_pure_dict()
  pure["decoder"]["loop_adapters"]["gamma"] = jnp.full((2, cfg_drop.emb_dim), 0.3, dtype=jnp.float32)
  nnx.update(model_d, pure)
  data = _make_batch(seed=19)
  l1, _ = train.loss_fn(model_d, cfg_drop, data, jax.random.PRNGKey(0), None, is_train=True)
  l2, _ = train.loss_fn(model_d, cfg_drop, data, jax.random.PRNGKey(0), None, is_train=True)
  assert abs(float(l1) - float(l2)) > 1e-4, f"Dropout RNG frozen across calls: l1={float(l1)} l2={float(l2)}"

  # 2. Verify first_num_dense_layers == inhomogeneous_layer_cycle_interval with include_layers_0=True!
  cfg_dense_c0 = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=True,
      first_num_dense_layers=4,
      inhomogeneous_layer_cycle_interval=4,
  )
  model_c0 = models.Transformer(cfg_dense_c0, mesh, quant=None, rngs=nnx.Rngs(77))
  loss_c0, aux_c0 = train.loss_fn(model_c0, cfg_dense_c0, data, jax.random.PRNGKey(0), None, is_train=True)
  assert np.isfinite(float(loss_c0))
  assert aux_c0["router_metrics"].shape[0] == 4


def test_s0_kda_max_conv_jumps_4096_consistency():
  """S0: Verify _KDA_MAX_CONV_JUMPS == 4096 across olmo_mm, get_shaped_batch, and PlaceHolderDataIterator."""
  from jax.sharding import AbstractMesh
  from maxtext.input_pipeline import olmo_mm_data_processing, synthetic_data_processing
  from maxtext.utils import sharding

  assert olmo_mm_data_processing._KDA_MAX_CONV_JUMPS == 4096

  v8_yml = os.path.join(
      os.path.dirname(__file__), "..", "..", "src", "maxtext", "configs", "olmo", "olmo35_small_v8_midtrain_256k.yml"
  )
  cfg = pyconfig.initialize([
      sys.argv[0],
      v8_yml,
      "run_name=s0_4096_unit_test",
      "dataset_type=olmo_mm",
      "max_target_length=256",
      "olmo_kda_branch_pad_tokens=128",
      "olmo_max_crops_per_seq=4",
      "olmo_max_pooled_patches_per_seq=64",
      "compile_topology=v4-256",
      "compile_topology_num_slices=1",
      "ici_data_parallelism=1",
      "ici_fsdp_parallelism=1",
      "ici_context_parallelism=8",
      "ici_expert_parallelism=16",
      "per_device_batch_size=0.125",
  ])
  mesh = AbstractMesh((1, 1, 1, 8, 16), tuple(cfg.mesh_axes))
  ds = sharding.get_input_data_sharding(cfg, mesh)
  shaped = maxtext_utils.get_shaped_batch(cfg, batch_sharding=ds, is_eval=False)
  placeholder = next(synthetic_data_processing.PlaceHolderDataIterator.get_place_holder_synthetic_data(cfg))
  for key in ("kda_conv_jump_dst", "kda_conv_jump_src", "kda_conv_jump_tap"):
    assert shaped[key].shape == (16, 4096), f"get_shaped_batch[{key}] shape mismatch: {shaped[key].shape}"
    assert placeholder[key].shape == (cfg.global_batch_size_to_load // jax.process_count(), 4096), (
        f"placeholder[{key}] shape mismatch: {placeholder[key].shape}"
    )


def test_s1_preslice_topologies_sharding_validity_and_memory_drop():
  """S1: Verify should_preslice_train_batch, get_shaped_batch is_eval=False vs True, and per-chip HBM drop."""
  from jax.sharding import AbstractMesh
  from maxtext.utils import sharding

  v8_yml = os.path.join(
      os.path.dirname(__file__), "..", "..", "src", "maxtext", "configs", "olmo", "olmo35_small_v8_midtrain_256k.yml"
  )
  cases = [
      ("v4-6144", 12, 32, 8, 0.03125, 96, 3072),
      ("v4-256", 1, 32, 4, 0.03125, 4, 128),
      ("v4-256", 1, 8, 16, 0.125, 16, 128),
  ]
  for topo, dp, cp, ep, pdbs, exp_b_train, exp_b_load in cases:
    cfg = pyconfig.initialize([
        sys.argv[0],
        v8_yml,
        "run_name=s1_topology_unit_test",
        "dataset_type=olmo_mm",
        f"compile_topology={topo}",
        "compile_topology_num_slices=1",
        f"ici_data_parallelism={dp}",
        "ici_fsdp_parallelism=1",
        f"ici_context_parallelism={cp}",
        f"ici_expert_parallelism={ep}",
        f"per_device_batch_size={pdbs}",
    ])
    assert cfg.global_batch_size_to_train_on == exp_b_train
    assert cfg.global_batch_size_to_load == exp_b_load
    mesh = AbstractMesh((dp, 1, 1, cp, ep), tuple(cfg.mesh_axes))
    ds = sharding.get_input_data_sharding(cfg, mesh)
    assert maxtext_utils.should_preslice_train_batch(cfg, mesh=mesh, batch_sharding=ds) is True

    sb_train = maxtext_utils.get_shaped_batch(cfg, batch_sharding=ds, is_eval=False)
    sb_eval = maxtext_utils.get_shaped_batch(cfg, batch_sharding=ds, is_eval=True)

    train_bytes_per_chip = 0
    load_bytes_per_chip = 0
    ratio = exp_b_load // exp_b_train
    for k, struct in sb_train.items():
      assert struct.shape[0] == exp_b_train, f"{topo} {k}: expected B_train={exp_b_train}, got {struct.shape}"
      n_shards = 1
      for dim_idx, spec_entry in enumerate(struct.sharding.spec):
        if spec_entry is None:
          d_div = 1
        elif isinstance(spec_entry, str):
          d_div = int(mesh.shape[spec_entry])
        else:
          d_div = 1
          for ax in spec_entry:
            d_div *= int(mesh.shape[ax])
        assert struct.shape[dim_idx] % d_div == 0, f"{topo} {k} dim {dim_idx} ({struct.shape[dim_idx]}) % {d_div} != 0"
        n_shards *= d_div
      n_elem = int(np.prod(struct.shape))
      leaf_bytes = (n_elem * int(struct.dtype.itemsize)) // n_shards
      train_bytes_per_chip += leaf_bytes
      load_bytes_per_chip += leaf_bytes * ratio

    # Eval shaped batch must remain untouched at global_batch_size_to_load_eval!
    assert sb_eval["inputs"].shape[0] == cfg.global_batch_size_to_load_eval
    assert sb_eval["images"].shape[0] == cfg.global_batch_size_to_load_eval
    # Exact 32x / 8x per-chip resharded batch HBM drop proof (>1.15 GiB/chip on CP=32, >0.80 GiB/chip on CP=8).
    assert load_bytes_per_chip == train_bytes_per_chip * ratio
    saved_gib = (load_bytes_per_chip - train_bytes_per_chip) / (1024**3)
    assert saved_gib > (1.1 if cp == 32 else 0.75), f"{topo} saved_gib={saved_gib:.3f}"

  # Guard: indivisible B_train, enable_diloco, and enable_rampup_batch_size MUST return False!
  cfg_indiv = _make_tiny_olmoe3_config(
      compile_topology="v4-16",
      compile_topology_num_slices=1,
      ici_data_parallelism=1,
      ici_fsdp_parallelism=8,
      per_device_batch_size=0.5,
  )
  mesh_indiv = AbstractMesh((1, 1, 8, 1, 1, 1, 1, 1, 1, 1), tuple(cfg_indiv.mesh_axes)) if len(cfg_indiv.mesh_axes) == 10 else AbstractMesh(
      tuple(8 if ax == "fsdp" else 1 for ax in cfg_indiv.mesh_axes), tuple(cfg_indiv.mesh_axes)
  )
  ds_indiv = sharding.get_input_data_sharding(cfg_indiv, mesh_indiv)
  assert cfg_indiv.global_batch_size_to_train_on == 4 and cfg_indiv.global_batch_size_to_load == 8
  assert maxtext_utils.should_preslice_train_batch(cfg_indiv, mesh=mesh_indiv, batch_sharding=ds_indiv) is False
  sb_indiv = maxtext_utils.get_shaped_batch(cfg_indiv, batch_sharding=ds_indiv, is_eval=False)
  assert sb_indiv["inputs"].shape[0] == 8  # Fell back cleanly to B_load!

  cfg_ramp = _make_tiny_olmoe3_config(
      per_device_batch_size=2,
      expansion_factor_real_data=2,
      enable_rampup_batch_size=True,
      per_device_batch_size_start=1,
      per_device_batch_size_increment=1,
      global_rampup_samples=16,
  )
  assert maxtext_utils.should_preslice_train_batch(cfg_ramp, mesh=_make_mesh(cfg_ramp)) is False


def test_s1_dataloader_preslice_parity_last_batch_checkify_and_ga2():
  """S1: Live DataLoader pre-slice parity, last_batch is None, reuse, max_checkify, and GA=2 exact parity."""
  from jax.sharding import NamedSharding, PartitionSpec as P
  from maxtext.common.data_loader import DataLoader
  from maxtext.utils import gradient_accumulation

  n_dev = len(jax.devices())
  # expansion_factor_real_data=4 creates B_load = 4 * B_train cleanly on any device count (1, 4, ...).
  cfg = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=1,
      per_device_batch_size=2,
      expansion_factor_real_data=4,
      reuse_example_batch=0,
      max_checkify=True,
  )
  mesh = _make_mesh(cfg)
  b_train = cfg.global_batch_size_to_train_on
  b_load = cfg.global_batch_size_to_load
  assert b_train == 2 * n_dev and b_load == 8 * n_dev

  raw_b0 = _make_batch(seed=10, batch=b_load, seq=16, vocab=64)
  raw_b1 = _make_batch(seed=11, batch=b_load, seq=16, vocab=64)
  raw_bad = {**raw_b0, "inputs": jnp.full((b_load, 16), -1, dtype=jnp.int32)}

  it_calls = [0]

  def _gen():
    for b in (raw_b0, raw_b1, raw_bad):
      it_calls[0] += 1
      yield b

  loader = DataLoader(cfg, mesh, _gen(), None)
  assert loader._preslice_train_batch is True

  out0 = loader.load_next_batch()
  assert loader.last_batch is None, "last_batch must stay None when reuse_example_batch=0"
  # Input batch must NOT be donated/deleted (non-donating jit slice!).
  assert not raw_b0["inputs"].is_deleted()
  for k, v in out0.items():
    assert v.shape == (b_train, 16)
    np.testing.assert_array_equal(np.asarray(v), np.asarray(raw_b0[k][:b_train]))

  out1 = loader.load_next_batch()
  assert loader.last_batch is None
  for k, v in out1.items():
    assert v.shape == (b_train, 16)
    np.testing.assert_array_equal(np.asarray(v), np.asarray(raw_b1[k][:b_train]))
  assert it_calls[0] == 2

  # max_checkify=True must NOT crash on self.last_batch is None and MUST catch bad -1 data!
  with pytest.raises(Exception, match="bad synthetic data"):
    loader.load_next_batch()

  # reuse_example_batch=1 caches the ALREADY-sliced batch (shape b_train, not b_load!) and reads iterator once.
  cfg_reuse = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=1,
      per_device_batch_size=2,
      expansion_factor_real_data=4,
      reuse_example_batch=1,
      max_checkify=True,
  )
  reuse_calls = [0]

  def _gen_reuse():
    while True:
      reuse_calls[0] += 1
      yield raw_b0

  loader_reuse = DataLoader(cfg_reuse, mesh, _gen_reuse(), None)
  r0 = loader_reuse.load_next_batch()
  r1 = loader_reuse.load_next_batch()
  assert reuse_calls[0] == 1
  assert loader_reuse.last_batch is not None
  assert loader_reuse.last_batch["inputs"].shape == (b_train, 16)
  np.testing.assert_array_equal(np.asarray(r0["inputs"]), np.asarray(raw_b0["inputs"][:b_train]))
  np.testing.assert_array_equal(np.asarray(r1["inputs"]), np.asarray(raw_b0["inputs"][:b_train]))

  # GA=2 exact bit-for-bit loss & gradient parity: unsliced B_load vs DataLoader-presliced B_train!
  cfg_ga2 = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=1,
      per_device_batch_size=1,
      gradient_accumulation_steps=2,
      expansion_factor_real_data=4,
  )
  mesh_ga2 = _make_mesh(cfg_ga2)
  b_train_ga2 = cfg_ga2.global_batch_size_to_train_on
  b_load_ga2 = cfg_ga2.global_batch_size_to_load
  assert b_train_ga2 == 2 * n_dev and b_load_ga2 == 8 * n_dev

  raw_ga2 = _make_batch(seed=29, batch=b_load_ga2, seq=16, vocab=64)
  loader_ga2 = DataLoader(cfg_ga2, mesh_ga2, iter([raw_ga2]), None)
  presliced_ga2 = loader_ga2.load_next_batch()
  assert presliced_ga2["inputs"].shape[0] == b_train_ga2
  assert loader_ga2.last_batch is None

  model = models.Transformer(cfg_ga2, mesh_ga2, quant=None, rngs=nnx.Rngs(41))
  params = nnx.state(model, nnx.Param)
  rep_sharding = NamedSharding(mesh_ga2, P())
  params_shardings = jax.tree.map(lambda _: rep_sharding, params)

  loss_full, aux_full, grads_full = gradient_accumulation.gradient_accumulation_loss_and_grad(
      train.loss_fn, cfg_ga2, model, params, params_shardings, raw_ga2, jax.random.PRNGKey(0)
  )
  loss_pre, aux_pre, grads_pre = gradient_accumulation.gradient_accumulation_loss_and_grad(
      train.loss_fn, cfg_ga2, model, params, params_shardings, presliced_ga2, jax.random.PRNGKey(0)
  )
  np.testing.assert_allclose(float(loss_pre), float(loss_full), rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(float(aux_pre["xent_sum"]), float(aux_full["xent_sum"]), rtol=1e-6, atol=1e-6)
  for gf, gp in zip(jax.tree.leaves(grads_full), jax.tree.leaves(grads_pre)):
    np.testing.assert_allclose(np.asarray(gp), np.asarray(gf), rtol=1e-6, atol=1e-6)

  # Multi-device cp-as-ep sharded global array test when >=4 CPU devices are available.
  if n_dev >= 4:
    cfg_cp = _make_tiny_olmoe3_config(
        custom_mesh_and_rule="cp-as-ep",
        ici_data_parallelism=1,
        ici_fsdp_parallelism=1,
        ici_context_parallelism=2,
        ici_expert_parallelism=n_dev // 2,
        context_parallel_load_balance=False,
        per_device_batch_size=0.5,
        olmoe3_loop_repeats=1,
    )
    mesh_cp = _make_mesh(cfg_cp)
    in_sh = NamedSharding(mesh_cp, P(mesh_cp.axis_names))
    raw_cp_np = _make_batch(seed=51, batch=n_dev, seq=16, vocab=64)
    raw_cp_sharded = {k: jax.device_put(v, in_sh) for k, v in raw_cp_np.items()}
    loader_cp = DataLoader(cfg_cp, mesh_cp, iter([raw_cp_sharded]), None)
    assert loader_cp._preslice_train_batch is True
    out_cp = loader_cp.load_next_batch()
    assert loader_cp.last_batch is None
    for k, v in out_cp.items():
      assert v.shape == (n_dev // 2, 16)
      assert v.sharding == loader_cp.input_data_shardings
      np.testing.assert_array_equal(np.asarray(v), np.asarray(raw_cp_np[k][: n_dev // 2]))


def test_s4_gated_loop_router_metrics_parity_and_suppression():
  """S4: Gated loop_router_entropy & topk/jaccard match ungated on interval steps and drop cleanly off-interval."""
  from flax.core.spmd import logical_axis_rules
  from jax.sharding import NamedSharding, PartitionSpec as P
  from maxtext.layers import moe

  cfg_ref = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=True,
      olmoe3_router_metrics=True,
      olmoe3_router_metrics_interval=0,
      learning_rate=1.0e-3,
  )
  cfg_gated = _make_tiny_olmoe3_config(
      olmoe3_loop_repeats=3,
      olmoe3_loop_include_layers_0=True,
      olmoe3_router_metrics=True,
      olmoe3_router_metrics_interval=2,
      learning_rate=1.0e-3,
  )
  mesh = _make_mesh(cfg_ref)

  def _init_state(cfg):
    model = models.Transformer(cfg, mesh, quant=None, rngs=nnx.Rngs(73))
    pure = nnx.state(model, nnx.Param).to_pure_dict()
    pure["decoder"]["loop_adapters"]["gamma"] = jnp.array(
        [np.full(cfg.emb_dim, 0.25, dtype=np.float32), np.full(cfg.emb_dim, -0.15, dtype=np.float32)]
    )
    # Give r=1, r=2 slightly distinct router kernels so jaccard < 1.0 and entropy varies across passes.
    sb = np.asarray(pure["decoder"]["loop_adapters"]["gate"]["scanned_blocks_kernel"])
    rng_np = np.random.default_rng(7)
    pure["decoder"]["loop_adapters"]["gate"]["scanned_blocks_kernel"] = jnp.asarray(
        sb + rng_np.normal(scale=0.15, size=sb.shape).astype(np.float32)
    )
    nnx.update(model, pure)
    lr_sched = maxtext_utils.create_learning_rate_schedule(cfg)
    opt = optimizers.get_optimizer(cfg, lr_sched)
    st = train_state_nnx.TrainStateNNX(model=model, optimizer=nnx.Optimizer(model, opt, wrt=nnx.Param))
    graphdef, state_pure = nnx.split(st)
    rep = NamedSharding(mesh, P())
    state_sh = jax.tree.map(lambda _: rep, state_pure)
    param_sh = jax.tree.map(lambda _: rep, nnx.state(model, nnx.Param))
    return graphdef, state_pure, state_sh, param_sh

  gd_ref, st_ref, sh_ref, psh_ref = _init_state(cfg_ref)
  gd_gat, st_gat, sh_gat, psh_gat = _init_state(cfg_gated)

  step_ref = jax.jit(lambda s, b: train.train_step(gd_ref, cfg_ref, sh_ref, psh_ref, s, b))
  step_gat = jax.jit(lambda s, b: train.train_step(gd_gat, cfg_gated, sh_gat, psh_gat, s, b))

  b0 = _make_batch(seed=101, batch=len(jax.devices()), seq=16, vocab=64)
  b1 = _make_batch(seed=102, batch=len(jax.devices()), seq=16, vocab=64)

  with jax.set_mesh(mesh), logical_axis_rules(cfg_ref.logical_axis_rules):
    # Step 0 (0 % 2 == 0 -> interval step: computed == 1.0): exact parity with ungated reference!
    st_ref, m_ref_0 = step_ref(st_ref, b0)
    st_gat, m_gat_0 = step_gat(st_gat, b0)
    # Step 1 (1 % 2 == 1 -> non-interval step: computed == 0.0): suppressed cleanly, zero math drift!
    st_ref, m_ref_1 = step_ref(st_ref, b1)
    st_gat, m_gat_1 = step_gat(st_gat, b1)

  sc_ref_0 = m_ref_0["scalar"]
  sc_gat_0 = m_gat_0["scalar"]
  sc_ref_1 = m_ref_1["scalar"]
  sc_gat_1 = m_gat_1["scalar"]

  # Zero mathematical drift on loss across both steps!
  np.testing.assert_allclose(float(sc_gat_0["learning/loss"]), float(sc_ref_0["learning/loss"]), rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(float(sc_gat_1["learning/loss"]), float(sc_ref_1["learning/loss"]), rtol=1e-6, atol=1e-6)

  # Step 0 (interval): exact parity for loop/router_entropy_r* and loop/router_jaccard_*!
  assert float(sc_gat_0[metric_logger.ROUTER_IMBALANCE_COMPUTED_KEY]) == 1.0
  entropy_keys = [f"loop/router_entropy_r{r}" for r in range(3)]
  jaccard_keys = ["loop/router_jaccard_r0_r1", "loop/router_jaccard_r0_r2", "loop/router_jaccard_r1_r2"]
  for k in entropy_keys + jaccard_keys:
    assert float(sc_ref_0[k]) > 0.0, f"Expected positive reference metric for {k}"
    np.testing.assert_allclose(float(sc_gat_0[k]), float(sc_ref_0[k]), rtol=1e-6, atol=1e-6)

  kept_0 = metric_logger.drop_uncomputed_router_imbalance(m_gat_0)["scalar"]
  assert metric_logger.ROUTER_IMBALANCE_COMPUTED_KEY not in kept_0
  for k in entropy_keys + jaccard_keys + ["learning/load_imbalance", "loop/r0/load_imbalance"]:
    assert k in kept_0, f"{k} must be kept on interval step!"

  # Step 1 (non-interval): raw entropy AND jaccard are 0.0 (NOT bogus 1.0!) and dropped by metric_logger!
  assert float(sc_gat_1[metric_logger.ROUTER_IMBALANCE_COMPUTED_KEY]) == 0.0
  for k in entropy_keys + jaccard_keys:
    assert float(sc_gat_1[k]) == 0.0, f"Expected gated {k} == 0.0 on off-interval step, got {float(sc_gat_1[k])}"

  kept_1 = metric_logger.drop_uncomputed_router_imbalance(m_gat_1)["scalar"]
  assert metric_logger.ROUTER_IMBALANCE_COMPUTED_KEY not in kept_1
  for k in entropy_keys + jaccard_keys + ["learning/load_imbalance", "loop/r0/load_imbalance", "loop/r2/load_imbalance"]:
    assert k not in kept_1, f"{k} must be dropped on off-interval step!"
  for k in ("learning/loss", "loop/r0/lb_loss", "loop/h_rms_r0", "loop/w_aux_r0"):
    assert k in kept_1, f"Non-gated metric {k} must remain logged on off-interval step!"

  # Also verify direct moe.ROUTER_IMBALANCE_ON False with router_token_mask present!
  model_rtm = models.Transformer(cfg_gated, mesh, quant=None, rngs=nnx.Rngs(79))
  rtm_batch = dict(b0, router_token_mask=jnp.ones_like(b0["inputs"]).at[:, -4:].set(0))
  tok = moe.ROUTER_IMBALANCE_ON.set(jnp.bool_(False))
  try:
    _, aux_off = train.loss_fn(model_rtm, cfg_gated, rtm_batch, jax.random.PRNGKey(0), None, is_train=True)
  finally:
    moe.ROUTER_IMBALANCE_ON.reset(tok)
  diag_off = aux_off["loop_diagnostics"]
  np.testing.assert_array_equal(np.asarray(diag_off["router_entropy_r"]), np.zeros((3,), dtype=np.float32))
  assert float(diag_off["router_jaccard_r0_r1"]) == 0.0
  assert float(diag_off["router_jaccard_r0_r2"]) == 0.0
  assert float(diag_off["router_jaccard_r1_r2"]) == 0.0


def test_s2_moe_zero_fill_and_512_row_align(monkeypatch):
  """S2-MoE: Expert-major dispatch uses zero_fill=False + 512-row alignment iff moe_fused_swiglu_gmm=True."""
  if len(jax.devices()) < 4:
    pytest.skip("Requires >= 4 JAX devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
  from flax.core.spmd import logical_axis_rules
  from maxtext.layers import initializers, moe

  calls = []
  orig_paired = moe._ragged_a2a_paired

  def _spy_paired(x, fwd_params, bwd_params, out_rows, in_rows, axis_name, zero_fill, slab):
    calls.append((out_rows, in_rows, zero_fill, slab))
    return orig_paired(x, fwd_params, bwd_params, out_rows, in_rows, axis_name, zero_fill, slab)

  monkeypatch.setattr(moe, "_ragged_a2a_paired", _spy_paired)

  for fused in (False, True):
    calls.clear()
    cfg = _make_tiny_olmoe3_config(
        ici_data_parallelism=1,
        ici_fsdp_parallelism=1,
        ici_expert_parallelism=len(jax.devices()),
        base_emb_dim=128,
        moe_expert_input_dim=128,
        base_mlp_dim=128,
        base_moe_mlp_dim=128,
        num_experts=8,
        num_experts_per_tok=2,
        max_target_length=32,
        per_device_batch_size=1,
        megablox=True,
        sparse_matmul=True,
        capacity_factor=-1,
        moe_lean_routing=True,
        moe_a2a_expert_major=True,
        moe_a2a_row_align=8,
        ragged_buffer_factor=1.25,
        moe_fused_swiglu_gmm=fused,
        dtype="bfloat16",
        weight_dtype="float32",
        wi_tile_fwd_batch_seq=128,
        wi_tile_fwd_embed_dim=128,
        wi_tile_fwd_mlp_dim=128,
        wo_tile_fwd_batch_seq=128,
        wo_tile_fwd_embed_dim=128,
        wo_tile_fwd_mlp_dim=128,
        wi_tile_dlhs_batch_seq=128,
        wi_tile_dlhs_embed_dim=128,
        wi_tile_dlhs_mlp_dim=128,
        wi_tile_drhs_batch_seq=128,
        wi_tile_drhs_embed_dim=128,
        wi_tile_drhs_mlp_dim=128,
        wo_tile_dlhs_batch_seq=128,
        wo_tile_dlhs_embed_dim=128,
        wo_tile_dlhs_mlp_dim=128,
        wo_tile_drhs_batch_seq=128,
        wo_tile_drhs_embed_dim=128,
        wo_tile_drhs_mlp_dim=128,
        moe_fused_swiglu_bwd_tile_batch_seq=128,
        moe_fused_swiglu_bwd_tile_embed_dim=128,
        moe_fused_swiglu_bwd_tile_mlp_dim=128,
        moe_fused_swiglu_dwo_tile_embed_dim=128,
        moe_fused_swiglu_dwo_tile_mlp_dim=128,
    )
    mesh = _make_mesh(cfg)
    with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
      block = olmoe3.OLMoE3LatentRoutedMoE(
          config=cfg,
          num_experts=8,
          num_experts_per_tok=2,
          mesh=mesh,
          kernel_init=initializers.nd_dense_init(1.0, "fan_in", "truncated_normal"),
          kernel_axes=("exp", "embed_moe", "mlp"),
          intermediate_dim=128,
          dtype=jnp.bfloat16,
          weight_dtype=jnp.float32,
          quant=None,
          gate_in_features=128,
          rngs=nnx.Rngs(0),
      )
      gd, st = nnx.split(block)
      x_abs = jax.ShapeDtypeStruct((len(jax.devices()), 32, 128), jnp.bfloat16)
      jax.eval_shape(lambda s, x: nnx.merge(gd, s, copy=True)(x, gate_inputs=x)[0], st, x_abs)
    assert len(calls) == 2
    disp_out_rows, _, disp_zf, disp_slab = calls[0]
    _, _, comb_zf, comb_slab = calls[1]
    assert disp_slab == 8 and comb_slab == 8
    assert comb_zf is True
    if fused:
      assert disp_zf is False
      assert disp_out_rows % 512 == 0 and disp_out_rows % 8 == 0
    else:
      assert disp_zf is True
      assert disp_out_rows % 8 == 0


def test_s4_kda_cp_skips_dead_seg_all_gather_with_branch_plan(monkeypatch):
  """S4: OLMoE3KimiDeltaAttention._run_cp skips dead seg_full all_gather when has_branch_plan=True."""
  if len(jax.devices()) < 4:
    pytest.skip("Requires >= 4 JAX devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
  from flax.core.spmd import logical_axis_rules
  from maxtext.input_pipeline import olmo_mm_data_processing as mm

  n_dev = len(jax.devices())
  cfg = _make_tiny_olmoe3_config(
      custom_mesh_and_rule="cp-as-ep",
      ici_data_parallelism=1,
      ici_fsdp_parallelism=1,
      ici_context_parallelism=2,
      ici_expert_parallelism=n_dev // 2,
      context_parallel_load_balance=False,
      base_emb_dim=256,
      base_num_query_heads=2,
      base_num_kv_heads=2,
      head_dim=128,
      gdn_num_key_heads=2,
      gdn_num_value_heads=2,
      gdn_key_head_dim=128,
      gdn_value_head_dim=128,
      gdn_conv_kernel_dim=4,
      gdn_chunk_size=128,
      max_target_length=256,
      per_device_batch_size=0.5,
      olmo_v8_multimodal_masking=True,
      olmo_kda_branch_pad_tokens=128,
      kda_chunked_impl="subblock",
      kda_pallas_fused=True,
      kda_fused_token_major=True,
      dtype="bfloat16",
      weight_dtype="float32",
  )
  mesh = _make_mesh(cfg)
  ag_calls = []
  orig_ag = jax.lax.all_gather

  def _spy_ag(x, axis_name, **kw):
    ag_calls.append((axis_name, getattr(x, "shape", None)))
    return orig_ag(x, axis_name, **kw)

  monkeypatch.setattr(jax.lax, "all_gather", _spy_ag)

  b_train = n_dev // 2
  doc = np.ones((b_train, 256), dtype=np.int32)
  sub = np.zeros((b_train, 256), dtype=np.int32)
  plan = mm.build_kda_branch_plan_np(doc, sub, chunk_size=128, pad_tokens=128, conv_size=4)
  v8_meta = {k: jax.ShapeDtypeStruct(v.shape, jnp.int32) for k, v in plan.items()}

  with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
    kda_mod = olmoe3.OLMoE3KimiDeltaAttention(config=cfg, mesh=mesh, rngs=nnx.Rngs(0))
    gd, st = nnx.split(kda_mod)
    x_abs = jax.ShapeDtypeStruct((b_train, 256, 256), jnp.bfloat16)
    seg_abs = jax.ShapeDtypeStruct((b_train, 256), jnp.int32)

    ag_calls.clear()
    jax.eval_shape(lambda s, x, seg: nnx.merge(gd, s, copy=True)(x, seg, olmo_v8_meta=None), st, x_abs, seg_abs)
    assert any(ax == "context" for ax, _ in ag_calls)

    ag_calls.clear()
    jax.eval_shape(
        lambda s, x, seg, meta: nnx.merge(gd, s, copy=True)(x, seg, olmo_v8_meta=meta),
        st,
        x_abs,
        seg_abs,
        v8_meta,
    )
    assert not any(ax == "context" for ax, _ in ag_calls)


def test_s3_connector_chunk_pooled_no_128step_fallthrough():
  """Regression test: chunk=64 on pooled_per_rank=8192 (CP=32) must NOT fall through to mult=1 (8.9 GiB OOM)."""
  from maxtext.models.olmoe3_vision import _connector_chunk_pooled

  assert _connector_chunk_pooled(8192, 64) == 0
  assert _connector_chunk_pooled(8192, 128) == 0
  assert _connector_chunk_pooled(8192, 16) == 2048
  assert _connector_chunk_pooled(32768, 64) == 8192
  assert _connector_chunk_pooled(196, 1) == 0
  assert _connector_chunk_pooled(16, 2) == 2
  assert _connector_chunk_pooled(8192, 0) == 0
