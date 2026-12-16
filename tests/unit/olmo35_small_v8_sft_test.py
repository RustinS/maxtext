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

"""Unit tests for OLMo 3.5 Small v8 multimodal SFT port.

Run on CPU:
  XLA_FLAGS="--xla_force_host_platform_device_count=8" JAX_PLATFORMS=cpu PYTHONPATH=src \
    pytest tests/unit/olmo35_small_v8_sft_test.py
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
import numpy as np
import yaml

from maxtext.checkpoint_conversion.standalone_scripts import convert_olmo35_multimodal_ckpt as ckpt_conv
from maxtext.common.common_types import MODEL_MODE_TRAIN
from maxtext.configs import pyconfig
from maxtext.input_pipeline import olmo_grain_data_processing as olmo_grain
from maxtext.input_pipeline import olmo_mm_data_processing as omm
from maxtext.input_pipeline.synthetic_data_processing import PlaceHolderDataIterator
from maxtext.kernels.attention import splash_attention_kernel as maxtext_splash_kernel
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask
from maxtext.layers import attention_op, attentions, moe
from maxtext.models import models, olmoe3, olmoe3_vision
from maxtext.optimizers import optimizers
from maxtext.trainers.pre_train import train as pre_train
from maxtext.utils import maxtext_utils, sharding
from maxtext.utils.globals import MAXTEXT_PKG_DIR

_BASE_YML = os.path.join(MAXTEXT_PKG_DIR, "configs", "base.yml")
_V8_SFT_YML = os.path.join(MAXTEXT_PKG_DIR, "configs", "olmo", "olmo35_small_v8_mm_sft_64k.yml")
_V6_SFT_YML = os.path.join(MAXTEXT_PKG_DIR, "configs", "olmo", "olmo35_small_mm_sft_64k.yml")


def _norm(value):
  value = getattr(value, "value", value)
  if isinstance(value, (int, float)) and not isinstance(value, bool):
    return float(value)
  if isinstance(value, (list, tuple)):
    return [_norm(v) for v in value]
  return value


def _tiny_vision_cfg(*extra):
  return pyconfig.initialize([
      "",
      _BASE_YML,
      "run_name=ut_v8_sft_vision",
      "base_output_directory=/tmp/ut_v8_sft_vision",
      "dataset_type=olmo_mm",
      "model_name=olmo35-tiny",
      "override_model_config=True",
      "base_emb_dim=64",
      "dtype=float32",
      "dtype_mm=float32",
      "weight_dtype=float32",
      "matmul_precision=highest",
      "use_multimodal=True",
      "vision_encoder_block=olmo35",
      "image_size_for_vit=28",
      "patch_size_for_vit=14",
      "hidden_size_for_vit=32",
      "intermediate_size_for_vit=64",
      "num_attention_heads_for_vit=4",
      "num_hidden_layers_for_vit=3",
      "olmo_vit_feature_layers=[2,1]",
      "olmo_connector_mlp_hidden_size=96",
      "olmo_connector_pre_norm=True",
      "olmo_splice_before_embedding_norm=True",
      "olmo_vit_remat_blocks=True",
      "olmo_vit_crop_chunk_size=2",
      "olmo_vit_cp_shard_crops=True",
      "olmo_max_crops_per_seq=16",
      "olmo_max_pooled_patches_per_seq=16",
      "max_target_length=64",
      "skip_jax_distributed_system=True",
      *extra,
  ])


def _tiny_emo_cfg(*extra):
  return pyconfig.initialize([
      "",
      _BASE_YML,
      "model_name=olmoe3-30m",
      "override_model_config=True",
      "run_name=ut_v8_sft_emo",
      "base_output_directory=/tmp/ut_v8_sft_emo",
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
      "skip_jax_distributed_system=True",
      *extra,
  ])


class V8SmallSftConfigTest(unittest.TestCase):
  """1. Config parsing & backward compatibility."""

  def test_v8_sft_config_parses_with_all_v8_flags(self):
    with open(_V8_SFT_YML, encoding="utf-8") as f:
      want = yaml.safe_load(f)
    cfg = pyconfig.initialize(
        ["", _V8_SFT_YML, "run_name=v8_sft_cfg_test", "skip_jax_distributed_system=True"]
    )
    shadowed = {
        k: (v, getattr(cfg, k)) for k, v in want.items() if k != "base_config" and _norm(getattr(cfg, k)) != _norm(v)
    }
    self.assertEqual(shadowed, {}, f"Config keys shadowed during resolution: {shadowed}")
    self.assertTrue(cfg.olmo_connector_pre_norm)
    self.assertTrue(cfg.olmo_splice_before_embedding_norm)
    self.assertTrue(cfg.olmo_bidirectional_image_attention)
    self.assertEqual(cfg.olmo_splash_bidir_offset, 6144)
    self.assertFalse(cfg.use_jax_splash)
    self.assertFalse(cfg.use_tokamax_splash)
    self.assertEqual(cfg.olmo_connector_weight_decay, 0.0)
    self.assertTrue(cfg.emo_resample_per_step)
    self.assertTrue(cfg.emo_resample_shared_across_layers)
    self.assertEqual(list(cfg.emo_document_expert_pool_choices), [32, 64, 256])
    self.assertEqual(list(cfg.emo_document_expert_pool_probs), [0.1, 0.4, 0.5])
    self.assertEqual(cfg.olmo_router_loss_divisor, "loss_tokens")

  def test_legacy_v6_sft_config_keeps_v8_flags_off(self):
    cfg = pyconfig.initialize(
        ["", _V6_SFT_YML, "run_name=v6_sft_cfg_test", "skip_jax_distributed_system=True"]
    )
    self.assertFalse(cfg.olmo_connector_pre_norm)
    self.assertFalse(cfg.olmo_splice_before_embedding_norm)
    self.assertFalse(cfg.olmo_bidirectional_image_attention)
    self.assertFalse(cfg.emo_resample_per_step)
    self.assertFalse(cfg.emo_resample_shared_across_layers)
    self.assertEqual(list(cfg.emo_document_expert_pool_probs), [0.125, 0.125, 0.75])


class V8ConnectorAndOptimizerTest(unittest.TestCase):
  """2. Connector pre_norm, gather_once parity, NaN masking, param round-trip, splice order, optimizer."""

  def test_connector_pre_norm_gather_once_parity_and_nan_masking(self):
    n_dev = jax.device_count()
    cp = 4 if n_dev >= 4 else 1
    fsdp = 2 if n_dev >= 8 else 1
    mesh_args = (
        f"custom_mesh_and_rule=olmo35-ep-as-cp",
        "context_parallel_load_balance=False",
        "ici_data_parallelism=1",
        f"ici_fsdp_parallelism={fsdp}",
        f"ici_expert_parallelism={cp}",
        f"per_device_batch_size={2.0 / (fsdp * cp)}",
    )
    ref_cfg = _tiny_vision_cfg(*mesh_args, "olmo_connector_gather_once=False")
    new_cfg = _tiny_vision_cfg(
        *mesh_args,
        "olmo_connector_gather_once=True",
        "olmo_connector_skip_empty_chunks=True",
        "olmo_vit_chunk_remat=False",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(ref_cfg), ref_cfg.mesh_axes)
    rows, n_crops, p, feat_dim = 2, 16, 4, 64
    rng = np.random.default_rng(7)
    feats = rng.standard_normal((rows, n_crops * p, feat_dim)).astype(np.float32)
    # Row 0 has valid pooled patches in first 4 slots, rest -1; row 1 is all -1 (text row).
    idx = np.full((rows, 16, 4), -1, dtype=np.int32)
    idx[0, 0] = [0, 1, 2, 3]
    idx[0, 1] = [4, 5, -1, -1]
    idx[0, 5] = [12, 13, 14, 15]
    # Poison unused patches with NaN to verify clean masking on ~valid / ~row_valid positions.
    feats[0, 20:] = np.nan
    feats[1, :] = np.nan
    feats_j = jnp.asarray(feats)
    idx_j = jnp.asarray(idx)

    def run(cfg):
      con = olmoe3_vision.OLMo35VisionConnector(cfg, mesh, rngs=nnx.Rngs(params=11))
      self.assertIsNotNone(con.input_norm)
      self.assertIsNotNone(con.projector_input_norm)

      def loss(con_m):
        out = con_m(feats_j, idx_j)
        return jnp.sum(jnp.sin(out)), out

      with jax.set_mesh(mesh):
        (l, out), grads = jax.jit(lambda c: nnx.value_and_grad(loss, has_aux=True)(c))(con)
      return float(l), np.asarray(out), [np.asarray(g) for g in jax.tree.leaves(nnx.state(grads))]

    l_ref, o_ref, g_ref = run(ref_cfg)
    l_new, o_new, g_new = run(new_cfg)

    self.assertTrue(np.isfinite(l_ref) and np.isfinite(l_new))
    self.assertTrue(np.all(np.isfinite(o_ref)) and np.all(np.isfinite(o_new)))
    # All-(-1) text row and invalid slots must be exact zeros.
    np.testing.assert_array_equal(o_ref[1], np.zeros_like(o_ref[1]))
    np.testing.assert_array_equal(o_new[1], np.zeros_like(o_new[1]))
    np.testing.assert_array_equal(o_ref[0, 2:5], np.zeros_like(o_ref[0, 2:5]))
    np.testing.assert_allclose(o_new, o_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(l_new, l_ref, rtol=1e-6, atol=1e-6)
    self.assertEqual(len(g_new), len(g_ref))
    for gn, gr in zip(g_new, g_ref):
      self.assertTrue(np.all(np.isfinite(gn)) and np.all(np.isfinite(gr)))
      np.testing.assert_allclose(gn, gr, rtol=1e-4, atol=1e-5)

  def test_vision_param_roundtrip_with_pre_norm_and_converter_shapes(self):
    n_layers = 2
    d_vit, d_mlp, d_cmlp, d_out = 16, 32, 48, 24
    rng = np.random.default_rng(123)
    vision_cfg = {
        "image_num_layers": n_layers,
        "image_num_pos": 9,
        "image_patch_size": 2,
        "image_emb_dim": d_vit,
        "image_num_heads": 4,
        "image_mlp_dim": d_mlp,
    }
    connector_cfg = {
        "num_input_layers": 2,
        "mlp_hidden_size": d_cmlp,
        "output_dim": d_out,
        "pre_norm": True,
    }
    shapes = ckpt_conv.vision_and_connector_shapes(vision_cfg, connector_cfg)
    self.assertEqual(shapes["connector.input_norm.weight"], (2 * d_vit,))
    self.assertEqual(shapes["connector.projector_input_norm.weight"], (d_vit,))
    olmo_state = {k: rng.standard_normal(s).astype(np.float32) for k, s in shapes.items()}

    mt_state = olmoe3_vision.olmo_core_vision_to_maxtext_params(olmo_state, num_layers=n_layers)
    con = "vision_encoder/OLMo35VisionConnector_0"
    self.assertIn(f"{con}/input_norm/scale", mt_state)
    self.assertIn(f"{con}/projector_input_norm/scale", mt_state)
    recovered = olmoe3_vision.maxtext_vision_to_olmo_core_params(mt_state, num_layers=n_layers)
    self.assertEqual(set(recovered.keys()), set(olmo_state.keys()))
    for k in olmo_state:
      np.testing.assert_array_equal(recovered[k], olmo_state[k])

  def test_splice_before_embedding_norm_matches_exact_formula(self):
    n_dev = jax.device_count()
    cfg_v8 = _tiny_vision_cfg(
        "olmo_splice_before_embedding_norm=True",
        "olmo_vit_cp_shard_crops=False",
        "ici_data_parallelism=1",
        f"ici_fsdp_parallelism={n_dev}",
        "ici_expert_parallelism=1",
        "per_device_batch_size=1",
        "base_num_decoder_layers=2",
        "inhomogeneous_layer_cycle_interval=2",
        "first_num_dense_layers=1",
        "base_mlp_dim=64",
        "base_moe_mlp_dim=64",
        "base_shared_expert_mlp_dim=64",
        "moe_expert_input_dim=64",
        "num_experts=4",
        "num_experts_per_tok=2",
        "head_dim=16",
        "num_query_heads=4",
        "num_kv_heads=2",
        "vocab_size=256",
        "olmo_image_patch_token_id=200",
        "olmo_max_crops_per_seq=2",
        "olmo_max_pooled_patches_per_seq=4",
        "max_target_length=8",
        "sparse_matmul=False",
        "megablox=False",
        "emo_enabled=False",
        "attention=dot_product",
        "scan_layers=False",
    )
    cfg_v6 = _tiny_vision_cfg(
        "olmo_splice_before_embedding_norm=False",
        "olmo_vit_cp_shard_crops=False",
        "ici_data_parallelism=1",
        f"ici_fsdp_parallelism={n_dev}",
        "ici_expert_parallelism=1",
        "per_device_batch_size=1",
        "base_num_decoder_layers=2",
        "inhomogeneous_layer_cycle_interval=2",
        "first_num_dense_layers=1",
        "base_mlp_dim=64",
        "base_moe_mlp_dim=64",
        "base_shared_expert_mlp_dim=64",
        "moe_expert_input_dim=64",
        "num_experts=4",
        "num_experts_per_tok=2",
        "head_dim=16",
        "num_query_heads=4",
        "num_kv_heads=2",
        "vocab_size=256",
        "olmo_image_patch_token_id=200",
        "olmo_max_crops_per_seq=2",
        "olmo_max_pooled_patches_per_seq=4",
        "max_target_length=8",
        "sparse_matmul=False",
        "megablox=False",
        "emo_enabled=False",
        "attention=dot_product",
        "scan_layers=False",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg_v8), cfg_v8.mesh_axes)
    from maxtext.common.common_types import MultimodalInput

    with jax.set_mesh(mesh):
      m_v8 = models.Transformer(cfg_v8, mesh, quant=None, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0))
      m_v6 = models.Transformer(cfg_v6, mesh, quant=None, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0))
      # Copy exact embedding & norm weights from v8 to v6.
      nnx.update(m_v6.token_embedder, nnx.state(m_v8.token_embedder))
      nnx.update(m_v6.decoder.embedding_norm, nnx.state(m_v8.decoder.embedding_norm))

      toks = jnp.array([[5, 200, 200, 7, 8, 9, 10, 11]] * n_dev, dtype=jnp.int32)
      pos = jnp.broadcast_to(jnp.arange(8, dtype=jnp.int32)[None, :], (n_dev, 8))
      img_emb = jnp.ones((n_dev, 4, 64), dtype=jnp.float32) * 3.0
      mm_in = MultimodalInput(image_embeddings=img_emb)

      y_v8 = m_v8.decoder._apply_embedding(
          m_v8.token_embedder, toks, pos, deterministic=True, model_mode=MODEL_MODE_TRAIN, multimodal_input=mm_in
      )
      y_v6 = m_v6.decoder._apply_embedding(
          m_v6.token_embedder, toks, pos, deterministic=True, model_mode=MODEL_MODE_TRAIN, multimodal_input=mm_in
      )
      # Text tokens (pos 0, 3..7) are identical; spliced <im_patch> tokens (pos 1, 2) match exact pre-norm splice formula!
      np.testing.assert_allclose(np.asarray(y_v8[:, 0]), np.asarray(y_v6[:, 0]), rtol=1e-5, atol=1e-5)
      raw_tok = m_v8.decoder.embed_tokens(m_v8.token_embedder, toks, MODEL_MODE_TRAIN)
      expected_patch = m_v8.decoder.embedding_norm((raw_tok[:, 1:3] + img_emb[:, :2]) * (64**0.5))
      np.testing.assert_allclose(np.asarray(y_v8[:, 1:3]), np.asarray(expected_patch), rtol=1e-5, atol=1e-5)
      self.assertGreater(float(np.max(np.abs(np.asarray(y_v8[:, 1:3]) - np.asarray(y_v6[:, 1:3])))), 1e-2)

  def test_connector_wd_mask_and_nonfinite_only_skip_with_track_skips(self):
    mask_fn = optimizers._get_olmo35_connector_wd_mask()
    params = {
        "vision_encoder": {
            "OLMo35VisionConnector_0": {
                "input_norm": {"scale": jnp.ones((8,))},
                "projector_input_norm": {"scale": jnp.ones((4,))},
                "pooling": {"wq": {"kernel": jnp.ones((8, 4)), "bias": jnp.zeros((4,))}},
                "projector": {"w1": {"kernel": jnp.ones((4, 8))}},
            },
            "OLMo35VisionEncoder_0": {"patch_embedding": {"kernel": jnp.ones((4, 4))}},
        }
    }
    m = mask_fn(params)
    self.assertFalse(m["vision_encoder"]["OLMo35VisionConnector_0"]["input_norm"]["scale"])
    self.assertFalse(m["vision_encoder"]["OLMo35VisionConnector_0"]["projector_input_norm"]["scale"])
    self.assertTrue(m["vision_encoder"]["OLMo35VisionConnector_0"]["pooling"]["wq"]["kernel"])
    self.assertFalse(m["vision_encoder"]["OLMo35VisionConnector_0"]["pooling"]["wq"]["bias"])
    self.assertTrue(m["vision_encoder"]["OLMo35VisionConnector_0"]["projector"]["w1"]["kernel"])
    self.assertFalse(m["vision_encoder"]["OLMo35VisionEncoder_0"]["patch_embedding"]["kernel"])

    # nonfinite_only=True + track_skips=True: finite huge spike is NOT skipped, NaN IS skipped and tracked.
    import optax

    opt = optimizers.skip_step_on_spikes(
        optax.sgd(1.0), interval=4, scaling_factor=2.0, track_skips=True, nonfinite_only=True
    )
    p = {"w": jnp.array(1.0)}
    st = opt.init(p)
    for _ in range(4):
      _, st = opt.update({"w": jnp.array(0.1)}, st, p, loss=jnp.array(1.0), grad_norm=jnp.array(1.0))
    # Huge finite spike -> applied (not skipped) under nonfinite_only=True.
    upd, st = opt.update({"w": jnp.array(0.5)}, st, p, loss=jnp.array(1e6), grad_norm=jnp.array(1e6))
    self.assertFalse(bool(st["is_skipped"]))
    self.assertEqual(int(st["skips_spike"]), 0)
    self.assertAlmostEqual(float(upd["w"]), -0.5, places=5)
    # Non-finite loss -> skipped and counted in skips_nonfinite & consecutive_skips.
    upd_nan, st = opt.update({"w": jnp.array(0.5)}, st, p, loss=jnp.array(jnp.nan), grad_norm=jnp.array(1.0))
    self.assertTrue(bool(st["is_skipped"]))
    self.assertEqual(int(st["skips_nonfinite"]), 1)
    self.assertEqual(int(st["consecutive_skips"]), 1)
    self.assertEqual(float(upd_nan["w"]), 0.0)


class V8BatchMetadataAndShardingTest(unittest.TestCase):
  """3 & 4. Bidir image-span metadata, <low_res_im_start> split, NPZ, PlaceHolder/shaped/sharding lockstep."""

  def test_batch_conversion_identical_keys_and_span_splitting(self):
    # Text row (no token_type_ids, no images)
    text_raw = {
        "input_ids": np.array([[10, 11, 12, 13, 14, 15]], dtype=np.int32),
        "labels": np.array([[11, 12, -100, 14, 15, -100]], dtype=np.int64),
        "document_ids": np.array([[0, 0, 0, 1, 1, -1]], dtype=np.int64),
        "router_token_mask": np.array([[True, True, True, True, True, False]], dtype=bool),
    }
    # Image row:
    # doc 0: [text(0), <low_res_im_start>=100282(1), patch(2), end(3), <low_res_im_start>=100282(4), patch(5), text(6)]
    # doc 1: [patch(7), patch(8), text(9), pad(10), pad(11)]
    # Tests: text->img transition, adjacent images splitting on 100282, doc boundary split, and span-max ssmax_positions!
    img_raw = {
        "input_ids": np.array([[5, 100282, 100280, 100279, 100282, 100280, 6, 100280, 100280, 7, 100277, 100277]], dtype=np.int32),
        "labels": np.full((1, 12), -100, dtype=np.int64),
        "document_ids": np.array([[0, 0, 0, 0, 0, 0, 0, 1, 1, 1, -1, -1]], dtype=np.int64),
        "token_type_ids": np.array([[0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0]], dtype=np.int64),
        "router_token_mask": np.array([[True] * 10 + [False, False]], dtype=bool),
    }
    common = dict(
        max_target_length=12,
        max_crops_per_seq=2,
        max_pooled_patches_per_seq=4,
        n_patches_per_crop=4,
        patch_dim=8,
        include_bidir_image_attention=True,
    )
    t_mt = omm.olmo_core_batch_to_maxtext_batch(text_raw, **common)
    i_mt = omm.olmo_core_batch_to_maxtext_batch(img_raw, **common)

    # Identical key sets on text and image rows!
    self.assertEqual(set(t_mt.keys()), set(i_mt.keys()))
    self.assertIn("image_span_ids", t_mt)
    self.assertIn("ssmax_positions", t_mt)

    # Text row: image_span_ids all zeros, ssmax_positions == doc_rel_pos
    np.testing.assert_array_equal(t_mt["image_span_ids"][0], np.zeros(12, dtype=np.int32))
    np.testing.assert_array_equal(t_mt["ssmax_positions"][0], np.array([0, 1, 2, 0, 1, 0, 1, 2, 3, 4, 5, 6], dtype=np.int32))

    # Image row:
    # Span 1: idx 1..3 (doc_rel_pos 1,2,3 -> max 3)
    # Span 2: idx 4..5 (split by 100282! doc_rel_pos 4,5 -> max 5)
    # Text:   idx 6 (doc_rel_pos 6)
    # Span 3: idx 7..8 (doc 1! doc_rel_pos 0,1 -> max 1)
    # Text:   idx 9 (doc_rel_pos 2)
    # Pad:    idx 10..11 (doc -1! doc_rel_pos 0,1)
    np.testing.assert_array_equal(
        i_mt["image_span_ids"][0], np.array([0, 1, 1, 1, 2, 2, 0, 3, 3, 0, 0, 0], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        i_mt["ssmax_positions"][0], np.array([0, 3, 3, 3, 5, 5, 6, 1, 1, 2, 0, 1], dtype=np.int32)
    )

    # Doc boundary split even when doc 0 ends with image and doc 1 starts with image without 100282:
    adj_doc = {
        "input_ids": np.array([[100280, 100280, 100280, 100280]], dtype=np.int32),
        "labels": np.full((1, 4), -100, dtype=np.int64),
        "document_ids": np.array([[0, 0, 1, 1]], dtype=np.int64),
        "token_type_ids": np.array([[1, 1, 1, 1]], dtype=np.int64),
    }
    adj_mt = omm.olmo_core_batch_to_maxtext_batch(
        adj_doc, max_target_length=4, max_crops_per_seq=1, max_pooled_patches_per_seq=2, include_v8_masking=True
    )
    np.testing.assert_array_equal(adj_mt["image_span_ids"][0], np.array([1, 1, 2, 2], dtype=np.int32))
    np.testing.assert_array_equal(adj_mt["ssmax_positions"][0], np.array([1, 1, 1, 1], dtype=np.int32))

    # NPZ round-trip preserves image_span_ids and ssmax_positions!
    with tempfile.TemporaryDirectory() as tmp:
      npz_path = os.path.join(tmp, "batch.npz")
      omm.save_maxtext_batch_npz(npz_path, i_mt)
      reloaded = omm.load_maxtext_batch_npz(
          npz_path,
          max_crops_per_seq=2,
          max_pooled_patches_per_seq=4,
          include_bidir_image_attention=True,
      )
      np.testing.assert_array_equal(reloaded["image_span_ids"], i_mt["image_span_ids"])
      np.testing.assert_array_equal(reloaded["ssmax_positions"], i_mt["ssmax_positions"])

  def test_prepacked_mixed_host_loader_text_and_image_rows_identical_keys(self):
    with tempfile.TemporaryDirectory() as tmp:
      # Write a minimal prepacked text step00001.npz with 2 rows of length 12.
      step_path = os.path.join(tmp, "step00001.npz")
      inp = np.arange(1, 25, dtype=np.int32).reshape(2, 12)
      lmask = np.ones((2, 12), dtype=bool)
      lmask[:, 0] = False
      np.savez(step_path, input_ids=inp, label_mask=lmask, doc_lens_flat=np.array([12, 12]), doc_lens_offsets=np.array([0, 1, 2]))
      text = omm.PrepackedTextRows(tmp)
      schedule = omm.ImageSlotSchedule(rows=2, steps=2, image_rows=2)  # 1 text + 1 image row per step
      convert_kwargs = dict(
          max_target_length=12,
          max_crops_per_seq=2,
          max_pooled_patches_per_seq=4,
          n_patches_per_crop=4,
          patch_dim=8,
          pool_size=4,
          dtype_mm=jnp.bfloat16,
          reset_positions_on_segment=True,
          padding_input_token_id=100257,
          use_loss_weights=True,
          include_router_token_mask=True,
          include_bidir_image_attention=True,
      )
      img_raw = {
          "input_ids": np.array([[5, 100282, 100280, 100279, 6, 7, 8, 9, 10, 11, 12, 13]], dtype=np.int32),
          "labels": np.full((1, 12), -100, dtype=np.int64),
          "document_ids": np.zeros((1, 12), dtype=np.int64),
          "token_type_ids": np.array([[0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64),
      }
      img_mt = omm.olmo_core_batch_to_maxtext_batch(img_raw, **convert_kwargs)
      loader = omm._PrepackedMixedHostLoader(
          local_rows=[0, 1],
          cutoff=2,
          text=text,
          schedule=schedule,
          image_loader_for_rank=lambda rank, consumed: iter([img_mt, img_mt]),
          next_step=1,
          convert_kwargs=convert_kwargs,
          host=0,
          hash_steps=0,
      )
      batch = next(loader)
      self.assertIn("image_span_ids", batch)
      self.assertIn("ssmax_positions", batch)
      self.assertEqual(batch["image_span_ids"].shape, (2, 12))
      # One row is text (all zeros), one row is image (span 1 on tokens 1..3).
      has_img = [int(batch["image_span_ids"][r].max()) > 0 for r in range(2)]
      self.assertEqual(sum(has_img), 1)
      img_r = has_img.index(True)
      txt_r = 1 - img_r
      np.testing.assert_array_equal(batch["image_span_ids"][txt_r], np.zeros(12, dtype=np.int32))
      np.testing.assert_array_equal(batch["image_span_ids"][img_r, :5], np.array([0, 1, 1, 1, 0], dtype=np.int32))
      np.testing.assert_array_equal(batch["ssmax_positions"][img_r, :5], np.array([0, 3, 3, 3, 4], dtype=np.int32))

  def test_placeholder_shaped_batch_and_sharding_lockstep(self):
    n_dev = jax.device_count()
    for bidir in (False, True):
      cfg = _tiny_vision_cfg(
          f"olmo_bidirectional_image_attention={bidir}",
          "olmo_use_loss_weights=True",
          "per_device_batch_size=1",
          "ici_data_parallelism=1",
          f"ici_fsdp_parallelism={n_dev}",
          "ici_expert_parallelism=1",
      )
      mesh_full = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      with jax.set_mesh(mesh_full):
        data_sharding = sharding.get_input_data_sharding(cfg, mesh_full)
        shaped = maxtext_utils.get_shaped_batch(cfg, data_sharding)
        placeholder = next(iter(PlaceHolderDataIterator(cfg, mesh_full)))

      self.assertEqual(set(placeholder.keys()), set(shaped.keys()))
      self.assertEqual(set(placeholder.keys()), set(data_sharding.keys()))
      if bidir:
        self.assertIn("image_span_ids", placeholder)
        self.assertIn("ssmax_positions", placeholder)
      else:
        self.assertNotIn("image_span_ids", placeholder)
        self.assertNotIn("ssmax_positions", placeholder)
      for k in shaped:
        self.assertEqual(placeholder[k].shape, shaped[k].shape, f"shape mismatch for {k} (bidir={bidir})")
        self.assertEqual(jnp.dtype(placeholder[k].dtype), jnp.dtype(shaped[k].dtype), f"dtype mismatch for {k}")


class V8BidirectionalAttentionParityTest(unittest.TestCase):
  """5. Bidirectional attention + SSMax parity (dot_product + interpreted Splash + MirrorSwap + SFT guards)."""

  @staticmethod
  def _dense_bidir_ref(q, k, v, seg_ids, img_span_ids, ssmax_pos=None, ssmax_scale=None):
    # q, k, v: [B, S, H, D] (or KV heads GQA)
    if ssmax_pos is not None and ssmax_scale is not None:
      span = jnp.log(jnp.maximum(ssmax_pos.astype(jnp.float32) + 1.0, 1.0))[:, :, None, None]
      q = q.astype(jnp.float32) * span * ssmax_scale[None, None, :, None]
    b, s, h_q, d = q.shape
    h_kv = k.shape[2]
    g = h_q // h_kv
    k_rep = jnp.repeat(k, g, axis=2)
    v_rep = jnp.repeat(v, g, axis=2)
    logits = jnp.einsum("bthd,bshd->bhts", q.astype(jnp.float32), k_rep.astype(jnp.float32))
    idx = jnp.arange(s)
    causal = idx[None, :] <= idx[:, None]
    bidir = (img_span_ids[:, :, None] > 0) & (img_span_ids[:, :, None] == img_span_ids[:, None, :])
    same_seg = seg_ids[:, :, None] == seg_ids[:, None, :]
    allow = same_seg & (causal[None, :, :] | bidir)
    logits = jnp.where(allow[:, None, :, :], logits, -1e30)
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("bhts,bshd->bthd", probs, v_rep.astype(jnp.float32))

  def test_dot_product_attention_and_ssmax_parity(self):
    n_dev = jax.device_count()
    cfg = _tiny_emo_cfg(
        "olmo_bidirectional_image_attention=True",
        "max_target_length=16",
        "per_device_batch_size=1",
        "ici_data_parallelism=1",
        f"ici_fsdp_parallelism={n_dev}",
        "ici_expert_parallelism=1",
        "ici_context_parallelism=1",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    b, s, h_q, h_kv, d = max(2, n_dev), 16, 4, 2, 16
    rng = np.random.default_rng(77)
    q = jnp.asarray(rng.standard_normal((b, s, h_q, d)).astype(np.float32) * 0.2)
    k = jnp.asarray(rng.standard_normal((b, s, h_kv, d)).astype(np.float32) * 0.2)
    v = jnp.asarray(rng.standard_normal((b, s, h_kv, d)).astype(np.float32) * 0.2)
    seg_base = [
        [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
        [1] * 16,
    ]
    img_base = [
        [0, 1, 1, 1, 2, 2, 0, 0, 0, 3, 3, 3, 0, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
    seg = jnp.asarray([seg_base[i % 2] for i in range(b)], dtype=jnp.int32)
    img_span = jnp.asarray([img_base[i % 2] for i in range(b)], dtype=jnp.int32)

    attn_op = attention_op.AttentionOp(
        config=cfg,
        mesh=mesh,
        attention_kernel="dot_product",
        max_target_length=s,
        num_query_heads=h_q,
        num_kv_heads=h_kv,
        float32_qk_product=True,
        float32_logits=True,
        dtype=jnp.float32,
        rngs=nnx.Rngs(params=0),
    )
    with jax.set_mesh(mesh):
      def f_op(q_, k_, v_):
        return attn_op(q_, k_, v_, seg, jnp.broadcast_to(jnp.arange(s, dtype=jnp.int32), (b, s)), MODEL_MODE_TRAIN, image_span_ids=img_span)

      out_op = f_op(q, k, v)
      out_ref = self._dense_bidir_ref(q, k, v, seg, img_span)
      np.testing.assert_allclose(np.asarray(out_op), np.asarray(out_ref), rtol=1e-5, atol=1e-5)

      # Verify gradients match too!
      g_op = jax.grad(lambda q_, k_, v_: jnp.sum(f_op(q_, k_, v_) ** 2), argnums=(0, 1, 2))(q, k, v)
      g_ref = jax.grad(
          lambda q_, k_, v_: jnp.sum(self._dense_bidir_ref(q_, k_, v_, seg, img_span) ** 2), argnums=(0, 1, 2)
      )(q, k, v)
      for a, r in zip(g_op, g_ref):
        np.testing.assert_allclose(np.asarray(a), np.asarray(r), rtol=1e-5, atol=1e-5)

    # Also verify OLMoE3Attention (with ssmax_scale + ssmax_positions + image_span_ids) uses span-max ssmax_positions!
    ssmax_cfg = _tiny_emo_cfg(
        "olmo_bidirectional_image_attention=True",
        "use_scalable_softmax=True",
        "max_target_length=16",
        "per_device_batch_size=1",
        "ici_data_parallelism=1",
        f"ici_fsdp_parallelism={n_dev}",
        "ici_expert_parallelism=1",
        "ici_context_parallelism=1",
        "base_emb_dim=64",
        "head_dim=16",
        "num_query_heads=4",
        "num_kv_heads=2",
    )
    ssmax_mesh = Mesh(maxtext_utils.create_device_mesh(ssmax_cfg), ssmax_cfg.mesh_axes)
    with jax.set_mesh(ssmax_mesh):
      attn_mod = olmoe3.OLMoE3Attention(ssmax_cfg, ssmax_mesh, MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=5))
      x = jnp.asarray(rng.standard_normal((b, s, 64)).astype(np.float32) * 0.2)
      pos_base = [
          [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7],
          list(range(16)),
      ]
      ssmax_base = [
          [0, 3, 3, 3, 5, 5, 6, 7, 0, 3, 3, 3, 4, 5, 6, 7],
          [0, 1, 5, 5, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
      ]
      pos_doc = jnp.asarray([pos_base[i % 2] for i in range(b)], dtype=jnp.int32)
      ssmax_pos = jnp.asarray([ssmax_base[i % 2] for i in range(b)], dtype=jnp.int32)
      out_v8, _ = attn_mod(
          x, seg, pos_doc, deterministic=True, model_mode=MODEL_MODE_TRAIN,
          olmo_v8_meta={"image_span_ids": img_span, "ssmax_positions": ssmax_pos},
      )
      out_causal, _ = attn_mod(
          x, seg, pos_doc, deterministic=True, model_mode=MODEL_MODE_TRAIN, olmo_v8_meta=None
      )
      self.assertTrue(np.all(np.isfinite(np.asarray(out_v8))))
      # Image tokens (span > 0) must see future tokens in the same span and span-max ssmax_positions.
      self.assertGreater(float(np.max(np.abs(np.asarray(out_v8[:, 1:6]) - np.asarray(out_causal[:, 1:6])))), 1e-4)
      # Text tokens before any image span (position 0) must be identical!
      np.testing.assert_allclose(np.asarray(out_v8[:, 0]), np.asarray(out_causal[:, 0]), rtol=1e-5, atol=1e-5)

  def test_splash_v8_mask_ids_interpreted_parity_and_mirror_swap_mask(self):
    # Test in-tree Splash Attention kernel with V8MaskIds directly via interpret=True on CPU!
    s, h, d = 128, 2, 128
    rng = np.random.default_rng(99)
    q = jnp.asarray(rng.standard_normal((h, s, d)).astype(np.float32) * 0.1)
    k = jnp.asarray(rng.standard_normal((h, s, d)).astype(np.float32) * 0.1)
    v = jnp.asarray(rng.standard_normal((h, s, d)).astype(np.float32) * 0.1)
    seg = np.ones((s,), dtype=np.int32)
    seg[64:] = 2
    img = np.zeros((s,), dtype=np.int32)
    img[10:26] = 1
    img[26:40] = 2  # adjacent second image span!
    img[70:90] = 3

    mask = splash_attention_mask.MultiHeadMask(
        masks=(splash_attention_mask.CausalMask(shape=(s, s), offset=64),) * h
    )
    bs = maxtext_splash_kernel.BlockSizes(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        block_q_dq=128,
        block_kv_dq=128,
        use_fused_bwd_kernel=False,
    )
    kernel = maxtext_splash_kernel.make_splash_mha(
        mask=mask, head_shards=1, q_seq_shards=1, block_sizes=bs, interpret=True
    )
    seg_j = jnp.asarray(seg)
    img_j = jnp.asarray(img)
    seg_ids = maxtext_splash_kernel.SegmentIds(seg_j, seg_j)
    extra = maxtext_splash_kernel.V8MaskIds(q_img=img_j, kv_img=img_j, q_sub=None, kv_sub=None)

    out_splash = kernel(q, k, v, segment_ids=seg_ids, extra_mask_ids=extra)
    out_ref = self._dense_bidir_ref(
        q.transpose(1, 0, 2)[None], k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None], seg_j[None], img_j[None]
    )[0].transpose(1, 0, 2)
    np.testing.assert_allclose(np.asarray(out_splash), np.asarray(out_ref), rtol=1e-4, atol=1e-5)

    # Verify MirrorSwapCausalMask swaps second half of each CP shard with its mirror rank!
    ms_mask = attention_op.MirrorSwapCausalMask(shape=(16, 16), offset=4, cp_size=4)
    # 4 shards of 4 tokens, split into halves of 2:
    # rank 0: [0,1] + [14,15], rank 1: [4,5] + [10,11], rank 2: [8,9] + [6,7], rank 3: [12,13] + [2,3]
    expected_q = np.array([0, 1, 14, 15, 4, 5, 10, 11, 8, 9, 6, 7, 12, 13, 2, 3], dtype=np.int32)
    np.testing.assert_array_equal(ms_mask.q_sequence, expected_q)

  def test_tpu_flash_attention_rejects_incompatible_sft_flags_with_v8_mask(self):
    n_dev = jax.device_count()
    if n_dev < 2:
      self.skipTest("needs >= 2 devices for CP=2 guard test")
    from flax.core.spmd import logical_axis_rules

    for flag, expected_msg in (
        ("attention_local_load_balance=True", "attention_local_load_balance=False"),
        ("cp_all_gather_in_shard_map=True", "cp_all_gather_in_shard_map=False"),
    ):
      cfg = _tiny_emo_cfg(
          "attention=flash",
          "use_tokamax_splash=False",
          "use_jax_splash=False",
          "olmo_bidirectional_image_attention=True",
          "ici_data_parallelism=1",
          f"ici_fsdp_parallelism={n_dev // 2}",
          "ici_context_parallelism=2",
          "ici_expert_parallelism=1",
          "per_device_batch_size=1",
          "max_target_length=64",
          flag,
      )
      mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
      op = attention_op.AttentionOp(
          config=cfg,
          mesh=mesh,
          attention_kernel="flash",
          max_target_length=64,
          num_query_heads=2,
          num_kv_heads=2,
          dtype=jnp.float32,
          rngs=nnx.Rngs(params=0),
      )
      bsz = n_dev // 2
      q = jnp.zeros((bsz, 64, 2, 32), jnp.float32)
      seg = jnp.ones((bsz, 64), jnp.int32)
      img = jnp.zeros((bsz, 64), jnp.int32)
      with jax.set_mesh(mesh), logical_axis_rules(cfg.logical_axis_rules):
        with self.assertRaisesRegex(ValueError, expected_msg):
          op.tpu_flash_attention(q, q, q, seg, image_span_ids=img)


class V8EmoFixFTest(unittest.TestCase):
  """6. EMo emofixF scanned shared-across-layers + per-step resampling."""

  def _run_scanned_probe(self, shared: bool):
    n_dev = jax.device_count()
    cp = 2 if n_dev >= 2 else 1
    dp = n_dev // cp
    cfg = _tiny_emo_cfg(
        "scan_layers=True",
        "olmoe3_per_layer_remat=True",
        "remat_policy=full",
        f"ici_data_parallelism={dp}",
        f"ici_context_parallelism={cp}",
        "ici_fsdp_parallelism=1",
        "ici_expert_parallelism=1",
        f"emo_resample_shared_across_layers={shared}",
    )
    mesh = Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    with jax.set_mesh(mesh):
      model = models.Transformer(cfg, mesh, quant=None, model_mode=MODEL_MODE_TRAIN, rngs=nnx.Rngs(params=0))
    rng = np.random.default_rng(42)
    bsz = int(cfg.micro_batch_size_to_train_on)
    seq_len = 64
    tokens = jnp.asarray(rng.integers(1, 250, (bsz, seq_len)), dtype=jnp.int32)
    seg = jnp.broadcast_to(jnp.asarray(np.repeat(np.arange(1, 5, dtype=np.int32), seq_len // 4))[None, :], (bsz, seq_len))
    pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
    batch = {
        "inputs": tokens,
        "inputs_position": pos,
        "inputs_segmentation": seg,
        "targets": tokens,
        "targets_position": pos,
        "targets_segmentation": seg,
    }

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
      self.assertTrue(all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree_util.tree_leaves(grads)))
      return float(loss), np.asarray(aux["router_metrics"])

    with jax.set_mesh(mesh):
      l0, rm0 = run_step(0)
      l1, rm1 = run_step(1)
    return l0, rm0, l1, rm1

  def test_emofixf_shared_across_layers_and_varies_across_steps(self):
    l0, rm0, l1, rm1 = self._run_scanned_probe(shared=True)
    self.assertTrue(np.isfinite(l0) and np.isfinite(l1))
    self.assertEqual(rm0.shape, (11, 9))
    self.assertEqual(rm1.shape, (11, 9))
    # All 11 MoE layers (layers_0 + scanned_blocks) share one fingerprint per step.
    self.assertEqual(len(set(rm0[:, -1].tolist())), 1)
    self.assertEqual(len(set(rm1[:, -1].tolist())), 1)
    # Step 0 vs Step 1 draw distinct EMo pool tables.
    self.assertNotEqual(rm0[0, -1], rm1[0, -1])
    np.testing.assert_allclose(rm0[:, -2], np.zeros(11), atol=1e-6)

  def test_emofixf_unshared_differs_across_layers(self):
    _, rm0, _, _ = self._run_scanned_probe(shared=False)
    self.assertEqual(len(set(rm0[:, -1].tolist())), 11)


class V8ResumeSafetyTest(unittest.TestCase):
  """7. _detect_resumed_step skips uncommitted Orbax checkpoint directories."""

  def test_detect_resumed_step_requires_commit_success(self):
    class _Cfg:
      enable_checkpointing = True
      checkpoint_dir = ""

    with tempfile.TemporaryDirectory() as d:
      cfg = _Cfg()
      cfg.checkpoint_dir = d
      s7000 = os.path.join(d, "7000")
      os.makedirs(os.path.join(s7000, "items"))
      open(os.path.join(s7000, "_CHECKPOINT_METADATA"), "w").close()
      open(os.path.join(s7000, "commit_success.txt"), "w").close()
      self.assertEqual(olmo_grain._detect_resumed_step(cfg), 7001)

      # Uncommitted save at step 7125 must be skipped.
      s7125 = os.path.join(d, "7125")
      os.makedirs(os.path.join(s7125, "items"))
      open(os.path.join(s7125, "_CHECKPOINT_METADATA"), "w").close()
      self.assertEqual(olmo_grain._detect_resumed_step(cfg), 7001)

      # Once commit_success.txt appears, resume advances to 7126.
      open(os.path.join(s7125, "commit_success.txt"), "w").close()
      self.assertEqual(olmo_grain._detect_resumed_step(cfg), 7126)


if __name__ == "__main__":
  unittest.main()
