"""Tests for OLMoE3 emofixF (oe-planning#143): emo_resample_shared_across_layers and emo_pool_probe.

Specifically verifies that:
  1. Key derivation matches Akshita's 867f4482e bit-for-bit when shared_across_layers=True.
  2. Under scan_layers=True (5x8L-style OLMoE3ScannableBlock with per-layer rngs.fork() + nnx_scan across cycles)
     AND CP>1 AND v8_branched metadata, ALL MoE layers across BOTH layers_0 and scanned_blocks draw the EXACT same
     EMo pool table per step (identical emo_pool_fingerprint), while redrawing fresh pools on each step.
  3. With emo_resample_shared_across_layers=False, distinct layers emit distinct fingerprints.
  4. Bridge-like load_balance_loss_weight=0.0 with emo_pool_probe=True runs cleanly without shape mismatch.

Run on CPU with:
  XLA_FLAGS="--xla_force_host_platform_device_count=4" pytest tests/unit/olmoe3_emofixf_test.py
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import Mesh, PartitionSpec as P

from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.layers import moe
from maxtext.models import models, olmoe3
from maxtext.trainers.pre_train import train as pre_train
from maxtext.utils import maxtext_utils


def _config(extra=()):
  return pyconfig.initialize(
      [
          "",
          "src/maxtext/configs/base.yml",
          "model_name=olmoe3-30m",
          "override_model_config=True",
          "run_name=emofixf_test",
          "base_output_directory=/tmp",
          "max_target_length=64",
          "per_device_batch_size=2",
          "base_num_decoder_layers=12",
          "inhomogeneous_layer_cycle_interval=4",
          "first_num_dense_layers=1",
          "base_emb_dim=64",
          "base_mlp_dim=128",
          "base_moe_mlp_dim=64",
          "base_shared_expert_mlp_dim=64",
          "moe_expert_input_dim=64",
          "head_dim=32",
          "num_query_heads=2",
          "num_kv_heads=2",
          "num_experts=32",
          "num_experts_per_tok=4",
          "vocab_size=256",
          "dtype=float32",
          "weight_dtype=float32",
          "attention=dot_product",
          "context_parallel_load_balance=False",
          "sparse_matmul=True",
          "megablox=False",
          "emo_enabled=True",
          "emo_causal_pool=True",
          "emo_resample_per_step=True",
          "emo_document_expert_pool_choices=[8,16,32]",
          "emo_document_expert_pool_probs=[0.1,0.4,0.5]",
          "olmoe3_router_metrics=True",
          "emo_pool_probe=True",
          "load_balance_loss_weight=0.01",
          *extra,
      ]
  )


def _batch(batch_size, seq_len, seed=0):
  rng = np.random.default_rng(seed)
  tokens = jnp.asarray(rng.integers(1, 250, (batch_size, seq_len)), dtype=jnp.int32)
  # Pack 4 documents per row so document pool shares are well-populated.
  seg = jnp.asarray(np.repeat(np.arange(1, 5, dtype=np.int32), seq_len // 4))[None, :]
  seg = jnp.broadcast_to(seg, (batch_size, seq_len))
  pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32), (batch_size, seq_len))
  return {
      "inputs": tokens,
      "inputs_position": pos,
      "inputs_segmentation": seg,
      "targets": tokens,
      "targets_position": pos,
      "targets_segmentation": seg,
  }


class EmoFixFTest(unittest.TestCase):
  def test_routing_rng_shared_key_matches_reference(self):
    mesh = Mesh(np.array(jax.devices()[:4]), ("data",))
    root = jax.random.key(63, impl="unsafe_rbg")
    step_tok = moe.EMO_TRAIN_STEP.set(jnp.asarray(17, jnp.int32))
    root_tok = moe.EMO_SHARED_ROOT_KEY.set(root)
    try:
      keys = []
      for layer_idx in (1, 5, 19):
        # Simulate forked per-layer rngs as in OLMoE3ScannableBlock / nnx_scan.
        forked = nnx.Rngs(params=jax.random.fold_in(root, 100 + layer_idx))
        ltok = moe.EMO_LAYER_INDEX.set(layer_idx)
        try:
          k, axes = moe._emo_routing_rng(forked, mesh, P("data", None, None), None, shared_across_layers=True)
        finally:
          moe.EMO_LAYER_INDEX.reset(ltok)
        self.assertEqual(axes, ("data",))
        keys.append(tuple(np.asarray(jax.random.key_data(k)).ravel().tolist()))
      self.assertEqual(len(set(keys)), 1, "All layers must share one key even with forked per-layer rngs")
      # Bit-exact match to Akshita's 867f4482e derivation: rbg(root) -> fold("EMO") -> fold(0) -> fold(step).
      rbg_root = jax.random.wrap_key_data(jax.random.key_data(root), dtype="rbg")
      expected = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(rbg_root, 0x454D4F), 0), jnp.int32(17))
      self.assertEqual(keys[0], tuple(np.asarray(jax.random.key_data(expected)).ravel().tolist()))
    finally:
      moe.EMO_SHARED_ROOT_KEY.reset(root_tok)
      moe.EMO_TRAIN_STEP.reset(step_tok)

  def _run_scanned_probe(self, shared: bool, cp: int = 2, lb_weight: float = 0.01):
    dp = 4 // cp
    cfg = _config(
        (
            "scan_layers=True",
            "olmoe3_per_layer_remat=True",
            "remat_policy=full",
            f"ici_data_parallelism={dp}",
            f"ici_context_parallelism={cp}",
            "ici_fsdp_parallelism=1",
            "ici_expert_parallelism=1",
            f"emo_resample_shared_across_layers={shared}",
            f"load_balance_loss_weight={lb_weight}",
        )
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh):
      model = models.Transformer(cfg, mesh, quant=None, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0))
    batch = _batch(batch_size=8, seq_len=64, seed=42)

    def run_step(step_val):
      nnx.pop(model, nnx.Intermediate)
      tok = moe.EMO_TRAIN_STEP.set(jnp.asarray(step_val, jnp.int32))
      try:
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)

        def _obj(p):
          m = nnx.merge(graphdef, p, rest, copy=True)
          return pre_train.loss_fn(m, cfg, batch, None, None, is_train=True)

        (loss, aux), grads = jax.value_and_grad(_obj, has_aux=True)(params)
      finally:
        moe.EMO_TRAIN_STEP.reset(tok)
      grad_leaves = jax.tree_util.tree_leaves(grads)
      self.assertTrue(all(np.all(np.isfinite(np.asarray(g))) for g in grad_leaves))
      return float(loss), (None if aux["router_metrics"] is None else np.asarray(aux["router_metrics"]))

    with mesh:
      loss0, rm0 = run_step(0)
      loss1, rm1 = run_step(1)
    return cfg, loss0, rm0, loss1, rm1

  def test_scanned_shared_across_layers_with_cp(self):
    """Under scan_layers=True + CP=2, all 11 MoE layers (layers_0 + scanned_blocks) share one pool per step."""
    cfg, loss0, rm0, loss1, rm1 = self._run_scanned_probe(shared=True, cp=2, lb_weight=0.01)
    self.assertTrue(np.isfinite(loss0) and np.isfinite(loss1))
    # 12 decoder layers - 1 dense layer = 11 MoE layers; width = 4 + (3 choices + 2) = 9.
    self.assertEqual(rm0.shape, (11, 9))
    self.assertEqual(rm1.shape, (11, 9))

    # Every MoE layer on step 0 must have the EXACT same fingerprint and shares.
    fp0 = rm0[:, -1]
    fp1 = rm1[:, -1]
    self.assertEqual(len(set(fp0.tolist())), 1, f"Expected 1 shared fingerprint across 11 layers on step 0, got {fp0}")
    self.assertEqual(len(set(fp1.tolist())), 1, f"Expected 1 shared fingerprint across 11 layers on step 1, got {fp1}")
    self.assertNotEqual(fp0[0], fp1[0], "Step 0 and Step 1 must redraw distinct EMo pool tables")
    np.testing.assert_allclose(rm0[:, 4:7], np.broadcast_to(rm0[0:1, 4:7], (11, 3)), atol=1e-6)
    np.testing.assert_allclose(rm0[:, 4:7].sum(axis=-1), np.ones(11), atol=1e-5)
    np.testing.assert_allclose(rm0[:, -2], np.zeros(11), atol=1e-6)  # kept == pool everywhere
    print(f"  [SHARED=True] 11 MoE layers (layers_0 + scanned_blocks): step0 fp={fp0[0]:.8f}, step1 fp={fp1[0]:.8f}, shares={rm0[0, 4:7]}")

  def test_scanned_unshared_differs_across_layers(self):
    """Control: with emo_resample_shared_across_layers=False, layers draw distinct tables."""
    _, _, rm0, _, _ = self._run_scanned_probe(shared=False, cp=2, lb_weight=0.01)
    fp0 = rm0[:, -1]
    print(f"  [SHARED=False] 11 MoE layers distinct fps ({len(set(fp0.tolist()))}/11): {np.round(fp0, 6)}")
    self.assertEqual(len(set(fp0.tolist())), 11, f"Expected 11 distinct fingerprints when unshared, got {fp0}")

  def test_bridge_zero_lb_weight_with_probe_no_shape_crash(self):
    """Bridge sets load_balance_loss_weight=0.0; emo_pool_probe=True must not crash router_metrics collection."""
    _, loss0, rm0, _, _ = self._run_scanned_probe(shared=True, cp=2, lb_weight=0.0)
    self.assertTrue(np.isfinite(loss0))
    # Bridge only sows router metrics when use_multimodal=True (or has_lb); without lb & non-multimodal rm0 is None.
    # Verify shape or None cleanly.
    self.assertTrue(rm0 is None or rm0.shape == (11, 9))


if __name__ == "__main__":
  unittest.main()
