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

"""OLMo-3.5 Small 73B v8 multimodal parity unit tests (Commits 1-3).

Verifies exact numerical parity against PyTorch / OLMo-core reference semantics for:
- Commit 1 (oe-planning#142): per-layer EMo RNG fold-in (`EMO_LAYER_INDEX`) & ordered `rbg` derivation.
- Commit 2: `OLMo35VisionConnector(pre_norm=True)` fwd+grad + converter round-trip,
  `olmo_splice_before_embedding_norm`, `_get_olmo35_connector_wd_mask`, and
  `skip_step_on_spikes(..., nonfinite_only=True)`.
- Commit 3: `olmo_core_batch_to_maxtext_batch(..., include_v8_masking=True)` + `.npz` seekable/full
  round-trip + `_TrainedRowsHostLoader`, exact Branched Causal/Non-Causal EMo across `CP=1`, `CP=2`,
  `CP=4`, and `EP_GATHERED_AXES`, exact masked `load_balance_loss` / `_router_load_imbalance` /
  router `z_loss` (including 100%-padding CP shards), and `ssmax_positions` scaling.

Run standalone (sets 4 virtual CPU devices before JAX init):
    JAX_PLATFORMS=cpu pytest -v tests/unit/olmo35_v8_parity_test.py
"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import functools  # pylint: disable=wrong-import-position
import tempfile  # pylint: disable=wrong-import-position
import types  # pylint: disable=wrong-import-position
import unittest  # pylint: disable=wrong-import-position

from flax import nnx  # pylint: disable=wrong-import-position
import jax  # pylint: disable=wrong-import-position
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask  # pylint: disable=wrong-import-position
import jax.numpy as jnp  # pylint: disable=wrong-import-position
from jax.sharding import Mesh, PartitionSpec as P  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
import optax  # pylint: disable=wrong-import-position
import torch  # pylint: disable=wrong-import-position
import torch.nn.functional as F  # pylint: disable=wrong-import-position

from maxtext.common.common_types import ShardMode  # pylint: disable=wrong-import-position
from maxtext.input_pipeline import olmo_mm_data_processing as mm  # pylint: disable=wrong-import-position
from maxtext.kernels.attention import splash_attention_kernel as maxtext_splash_kernel  # pylint: disable=wrong-import-position
from maxtext.kernels import kda  # pylint: disable=wrong-import-position
from maxtext.layers import attention_op  # pylint: disable=wrong-import-position
from maxtext.layers import moe  # pylint: disable=wrong-import-position
from maxtext.models import olmoe3  # pylint: disable=wrong-import-position
from maxtext.models import olmoe3_vision  # pylint: disable=wrong-import-position
from maxtext.optimizers import optimizers  # pylint: disable=wrong-import-position


NUM_DEVICES = 4


def _pt_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
  x_f = x.float()
  inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
  return (x_f * inv_rms * weight.float()).to(x.dtype)


def _pt_emo_mask_logits(
    gate_logits: torch.Tensor,
    segment_ids: torch.Tensor,
    branch_prefix_end: torch.Tensor | None,
    token_mask: torch.Tensor | None,
    pool_sizes: torch.Tensor,
    *,
    causal: bool,
) -> torch.Tensor:
  """Pure PyTorch reference matching OLMo-core ``EmoRouterV2._select_experts``."""
  bsz, seq_len, num_experts = gate_logits.shape
  scores = F.softmax(gate_logits.float(), dim=-1)
  if token_mask is not None:
    scores = scores * token_mask.float().unsqueeze(-1)

  # Build contiguous run document scores matching EmoRouterV2 + MaxText contiguous runs.
  doc_scores = torch.zeros_like(scores)
  for b in range(bsz):
    s = 0
    while s < seq_len:
      e = s + 1
      while e < seq_len and segment_ids[b, e] == segment_ids[b, s]:
        e += 1
      if causal:
        doc_scores[b, s:e] = torch.cumsum(scores[b, s:e], dim=0)
      else:
        doc_scores[b, s:e] = scores[b, s:e].sum(dim=0, keepdim=True)
      s = e

  if branch_prefix_end is not None:
    has_parent = branch_prefix_end >= 0
    p_idx = branch_prefix_end.clamp_min(0)
    parent_scores = doc_scores.gather(1, p_idx.unsqueeze(-1).expand_as(doc_scores))
    doc_scores = torch.where(has_parent.unsqueeze(-1), doc_scores + parent_scores, doc_scores)

  # Stable top-`pool` keep mask (ties broken lowest expert index first).
  order = torch.argsort(-doc_scores, dim=-1, stable=True)
  rank = torch.argsort(order, dim=-1)
  keep = rank < pool_sizes.unsqueeze(-1)
  return torch.where(keep, gate_logits, torch.tensor(float("-inf"), dtype=gate_logits.dtype))


def _make_emo_router_stub(
    mesh,
    *,
    causal: bool,
    lean: bool = True,
    bisect: bool = False,
    eval_pool: int = 4,
    choices=(),
    probs=(),
    call_mode: str = "inference",
    num_experts: int = 16,
    top_k: int = 2,
    global_lb: bool = True,
    lb_weight: float = 0.01,
    router_metrics: bool = False,
    scatter_counts: bool = False,
):
  cfg = types.SimpleNamespace(
      emo_causal_pool=causal,
      emo_document_expert_pool_choices=list(choices),
      emo_document_expert_pool_probs=list(probs),
      emo_min_document_expert_pool=2,
      emo_max_document_expert_pool=num_experts,
      emo_eval_document_expert_pool=eval_pool,
      emo_threshold_by_bisection=bisect,
      model_call_mode=call_mode,
      moe_lean_routing=lean,
      moe_global_load_balancing=global_lb,
      load_balance_loss_weight=lb_weight,
      olmoe3_router_metrics=router_metrics,
      olmoe3_router_metrics_scatter_counts=scatter_counts,
      router_metrics_group_seqs=0,
  )
  stub = types.SimpleNamespace(
      config=cfg,
      mesh=mesh,
      num_experts=num_experts,
      num_experts_per_tok=top_k,
      _logical_to_mesh_axes=lambda axes: P("data", "context", None) if "data" in mesh.axis_names else P(None, "context", None),
  )
  stub._router_load_imbalance = types.MethodType(olmoe3.OLMoE3LatentRoutedMoE._router_load_imbalance, stub)
  return stub


class Commit1EmoRngTest(unittest.TestCase):
  """Tests oe-planning#142 fixes: per-layer fold-in and ordered RBG derivation."""

  def test_emo_layer_index_separates_unscanned_layers(self):
    mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
    rngs = nnx.Rngs(params=jax.random.key(1234, impl="unsafe_rbg"))
    step_tok = moe.EMO_TRAIN_STEP.set(jnp.int32(7))
    try:
      tok0 = moe.EMO_LAYER_INDEX.set(0)
      try:
        k0, _ = moe._emo_routing_rng(rngs, mesh, P("data", None, None), None)
      finally:
        moe.EMO_LAYER_INDEX.reset(tok0)

      tok1 = moe.EMO_LAYER_INDEX.set(1)
      try:
        k1, _ = moe._emo_routing_rng(rngs, mesh, P("data", None, None), None)
      finally:
        moe.EMO_LAYER_INDEX.reset(tok1)

      # Key upgraded from unsafe_rbg to rbg, and distinct across layer indices.
      self.assertEqual(k0.dtype, jax.random.key_dtype("rbg"))
      self.assertFalse(np.array_equal(np.asarray(jax.random.key_data(k0)), np.asarray(jax.random.key_data(k1))))
    finally:
      moe.EMO_TRAIN_STEP.reset(step_tok)


class Commit2VisionAndOptTest(unittest.TestCase):
  """Tests Vision connector pre_norm, converter round-trip, connector WD mask, and nonfinite skip."""

  def test_connector_pre_norm_matches_pytorch_fwd_and_grad(self):
    mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
    vit_dim = 16
    num_heads = 4
    emb_dim = 24
    hidden_dim = 32
    cfg = types.SimpleNamespace(
        hidden_size_for_vit=vit_dim,
        num_attention_heads_for_vit=num_heads,
        olmo_vit_feature_layers=(-2, -8),
        olmo_connector_mlp_hidden_size=hidden_dim,
        olmo_connector_pre_norm=True,
        olmo_connector_pool_size=4,
        olmo_max_pooled_patches_per_seq=6,
        olmo_vit_crop_chunk_size=0,
        olmo_vit_remat_blocks=False,
        olmo_vit_cp_shard_crops=False,
        context_sharding="context",
        emb_dim=emb_dim,
        dtype_mm=jnp.float32,
        weight_dtype=jnp.float32,
        matmul_precision="highest",
        shard_mode=ShardMode.AUTO,
        logical_axis_rules=(),
    )
    conn = olmoe3_vision.OLMo35VisionConnector(cfg, mesh, rngs=nnx.Rngs(0))
    # Give non-unit norm weights so pre_norm really affects values and grads!
    rng = np.random.default_rng(123)
    in_scale = rng.uniform(0.5, 1.5, size=(2 * vit_dim,)).astype(np.float32)
    proj_scale = rng.uniform(0.5, 1.5, size=(vit_dim,)).astype(np.float32)
    conn.input_norm.scale[...] = jnp.asarray(in_scale)
    conn.projector_input_norm.scale[...] = jnp.asarray(proj_scale)

    b, n_total, n_pooled = 2, 16, 6
    feats_np = rng.normal(size=(b, n_total, 2 * vit_dim)).astype(np.float32)
    # Include partial groups (with -1) and an all-(-1) padding row!
    idx_np = np.array(
        [
            [[0, 1, 2, 3], [4, 5, -1, -1], [8, 9, 10, 11], [-1, -1, -1, -1], [12, 13, 14, 15], [-1, -1, -1, -1]],
            [[15, 14, 13, 12], [0, -1, -1, -1], [2, 3, 4, 5], [6, 7, 8, 9], [-1, -1, -1, -1], [-1, -1, -1, -1]],
        ],
        dtype=np.int32,
    )
    grad_out_np = rng.normal(size=(b, n_pooled, emb_dim)).astype(np.float32)

    def jax_loss(mod, f):
      out = mod(f, jnp.asarray(idx_np))
      return jnp.sum(out * jnp.asarray(grad_out_np))

    out_jax = np.asarray(conn(jnp.asarray(feats_np), jnp.asarray(idx_np)))
    _, (g_mod_jax, g_f_jax) = nnx.value_and_grad(jax_loss, argnums=(0, 1))(conn, jnp.asarray(feats_np))
    g_in_jax = g_mod_jax["input_norm"]["scale"][...]
    g_pr_jax = g_mod_jax["projector_input_norm"]["scale"][...]

    # PyTorch reference (OLMo-core VisionConnector with pre_norm=True: normalize image_features BEFORE gather).
    f_pt = torch.tensor(feats_np, requires_grad=True)
    in_s_pt = torch.tensor(in_scale, requires_grad=True)
    pr_s_pt = torch.tensor(proj_scale, requires_grad=True)
    idx_pt = torch.tensor(idx_np, dtype=torch.long)

    normed_feats = _pt_rms_norm(f_pt, in_s_pt, eps=1e-6)
    valid_pt = idx_pt >= 0
    safe_pt = idx_pt.clamp_min(0)
    to_pool = normed_feats.gather(
        1, safe_pt.reshape(b, n_pooled * 4, 1).expand(-1, -1, 2 * vit_dim)
    ).reshape(b, n_pooled, 4, 2 * vit_dim)
    to_pool = torch.where(valid_pt.unsqueeze(-1), to_pool, torch.zeros_like(to_pool))
    denom = valid_pt.sum(dim=-1, keepdim=True).clamp_min(1).float()
    query = to_pool.sum(dim=2) / denom

    def pt_lin(x, mod):
      w = torch.tensor(np.asarray(mod.kernel[...]).T)
      b_vec = torch.tensor(np.asarray(mod.bias[...])) if mod.bias is not None else None
      return F.linear(x, w, b_vec)

    q = pt_lin(query, conn.pooling.wq).reshape(b, n_pooled, num_heads, vit_dim // num_heads)
    k = pt_lin(to_pool, conn.pooling.wk).reshape(b, n_pooled, 4, num_heads, vit_dim // num_heads)
    v = pt_lin(to_pool, conn.pooling.wv).reshape(b, n_pooled, 4, num_heads, vit_dim // num_heads)
    attn_scores = (q.unsqueeze(2) * k).sum(dim=-1) * ((vit_dim // num_heads) ** -0.5)
    attn_scores = attn_scores.masked_fill(~valid_pt.unsqueeze(-1), torch.finfo(torch.float32).min)
    probs = F.softmax(attn_scores, dim=2)
    probs = torch.where(valid_pt.unsqueeze(-1), probs, torch.zeros_like(probs))
    pooled = pt_lin((probs.unsqueeze(-1) * v).sum(dim=2).reshape(b, n_pooled, vit_dim), conn.pooling.wo)
    pooled = _pt_rms_norm(pooled, pr_s_pt, eps=1e-6)
    projected = pt_lin(F.silu(pt_lin(pooled, conn.projector.w1)) * pt_lin(pooled, conn.projector.w3), conn.projector.w2)
    out_pt = torch.where(valid_pt.any(dim=-1, keepdim=True), projected, torch.zeros_like(projected))
    (out_pt * torch.tensor(grad_out_np)).sum().backward()

    np.testing.assert_allclose(out_jax, out_pt.detach().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g_f_jax), f_pt.grad.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g_in_jax), in_s_pt.grad.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g_pr_jax), pr_s_pt.grad.numpy(), rtol=1e-5, atol=1e-5)

  def test_vision_converter_pre_norm_roundtrip(self):
    rng = np.random.default_rng(7)
    olmo_state = {
        "vision.patch_embedding.weight": rng.normal(size=(16, 12)).astype(np.float32),
        "vision.patch_embedding.bias": rng.normal(size=(16,)).astype(np.float32),
        "vision.positional_embedding": rng.normal(size=(9, 16)).astype(np.float32),
        "vision.blocks.0.attn_norm.weight": rng.normal(size=(16,)).astype(np.float32),
        "vision.blocks.0.attn_norm.bias": rng.normal(size=(16,)).astype(np.float32),
        "vision.blocks.0.ffn_norm.weight": rng.normal(size=(16,)).astype(np.float32),
        "vision.blocks.0.ffn_norm.bias": rng.normal(size=(16,)).astype(np.float32),
        "vision.blocks.0.attn.wq.weight": rng.normal(size=(16, 16)).astype(np.float32),
        "vision.blocks.0.attn.wq.bias": rng.normal(size=(16,)).astype(np.float32),
        "vision.blocks.0.attn.wk.weight": rng.normal(size=(16, 16)).astype(np.float32),
        "vision.blocks.0.attn.wk.bias": rng.normal(size=(16,)).astype(np.float32),
        "vision.blocks.0.attn.wv.weight": rng.normal(size=(16, 16)).astype(np.float32),
        "vision.blocks.0.attn.wv.bias": rng.normal(size=(16,)).astype(np.float32),
        "vision.blocks.0.attn.wo.weight": rng.normal(size=(16, 16)).astype(np.float32),
        "vision.blocks.0.attn.wo.bias": rng.normal(size=(16,)).astype(np.float32),
        "vision.blocks.0.ffn.w1.weight": rng.normal(size=(32, 16)).astype(np.float32),
        "vision.blocks.0.ffn.w1.bias": rng.normal(size=(32,)).astype(np.float32),
        "vision.blocks.0.ffn.w2.weight": rng.normal(size=(16, 32)).astype(np.float32),
        "vision.blocks.0.ffn.w2.bias": rng.normal(size=(16,)).astype(np.float32),
        "connector.input_norm.weight": rng.normal(size=(32,)).astype(np.float32),
        "connector.pooling.wq.weight": rng.normal(size=(16, 32)).astype(np.float32),
        "connector.pooling.wq.bias": rng.normal(size=(16,)).astype(np.float32),
        "connector.pooling.wk.weight": rng.normal(size=(16, 32)).astype(np.float32),
        "connector.pooling.wk.bias": rng.normal(size=(16,)).astype(np.float32),
        "connector.pooling.wv.weight": rng.normal(size=(16, 32)).astype(np.float32),
        "connector.pooling.wv.bias": rng.normal(size=(16,)).astype(np.float32),
        "connector.pooling.wo.weight": rng.normal(size=(16, 16)).astype(np.float32),
        "connector.pooling.wo.bias": rng.normal(size=(16,)).astype(np.float32),
        "connector.projector_input_norm.weight": rng.normal(size=(16,)).astype(np.float32),
        "connector.projector.w1.weight": rng.normal(size=(32, 16)).astype(np.float32),
        "connector.projector.w2.weight": rng.normal(size=(24, 32)).astype(np.float32),
        "connector.projector.w3.weight": rng.normal(size=(32, 16)).astype(np.float32),
    }
    mt_state = olmoe3_vision.olmo_core_vision_to_maxtext_params(olmo_state, num_layers=1)
    self.assertIn("vision_encoder/OLMo35VisionConnector_0/input_norm/scale", mt_state)
    self.assertIn("vision_encoder/OLMo35VisionConnector_0/projector_input_norm/scale", mt_state)
    back = olmoe3_vision.maxtext_vision_to_olmo_core_params(mt_state, num_layers=1)
    self.assertEqual(set(back.keys()), set(olmo_state.keys()))
    for k, v in olmo_state.items():
      np.testing.assert_array_equal(back[k], v)

  def test_connector_wd_mask_and_nonfinite_only_skip(self):
    params = {
        "vision_encoder": {
            "OLMo35VisionEncoder_0": {"blocks_0": {"attn": {"wq": {"kernel": jnp.ones((4, 4)), "bias": jnp.ones((4,))}}}},
            "OLMo35VisionConnector_0": {
                "input_norm": {"scale": jnp.ones((8,))},
                "pooling": {"wq": {"kernel": jnp.ones((8, 4)), "bias": jnp.ones((4,))}},
                "projector_input_norm": {"scale": jnp.ones((4,))},
                "projector": {"w1": {"kernel": jnp.ones((4, 8))}},
            },
        },
        "decoder": {"layers_0": {"shared_ffn": {"wi_0": {"kernel": jnp.ones((4, 8))}}}},
    }
    mask = optimizers._get_olmo35_connector_wd_mask()(params)  # pylint: disable=protected-access
    self.assertFalse(mask["vision_encoder"]["OLMo35VisionEncoder_0"]["blocks_0"]["attn"]["wq"]["kernel"])
    self.assertFalse(mask["vision_encoder"]["OLMo35VisionConnector_0"]["input_norm"]["scale"])
    self.assertTrue(mask["vision_encoder"]["OLMo35VisionConnector_0"]["pooling"]["wq"]["kernel"])
    self.assertFalse(mask["vision_encoder"]["OLMo35VisionConnector_0"]["pooling"]["wq"]["bias"])
    self.assertFalse(mask["vision_encoder"]["OLMo35VisionConnector_0"]["projector_input_norm"]["scale"])
    self.assertTrue(mask["vision_encoder"]["OLMo35VisionConnector_0"]["projector"]["w1"]["kernel"])
    self.assertFalse(mask["decoder"]["layers_0"]["shared_ffn"]["wi_0"]["kernel"])

    # nonfinite_only=True should NEVER skip huge finite loss/grad spikes, and MUST skip NaN/Inf.
    tx = optimizers.skip_step_on_spikes(
        optax.sgd(1.0), interval=4, scaling_factor=1.0, nonfinite_only=True
    )
    p = {"w": jnp.array([1.0, 2.0], dtype=jnp.float32)}
    st = tx.init(p)
    for _ in range(4):
      _, st = tx.update({"w": jnp.array([1.0, 1.0], dtype=jnp.float32)}, st, p, loss=1.0, grad_norm=1.0)
      self.assertFalse(bool(st["is_skipped"]))

    upd_big, st1 = tx.update(
        {"w": jnp.array([1e6, -1e6], dtype=jnp.float32)}, st, p, loss=1e6, grad_norm=1e6
    )
    np.testing.assert_allclose(np.asarray(upd_big["w"]), np.array([-1e6, 1e6], dtype=np.float32))
    self.assertFalse(bool(st1["is_skipped"]))

    upd_nan, st2 = tx.update(
        {"w": jnp.array([1.0, 1.0], dtype=jnp.float32)}, st1, p, loss=1.0, grad_norm=jnp.nan
    )
    np.testing.assert_array_equal(np.asarray(upd_nan["w"]), np.array([0.0, 0.0], dtype=np.float32))
    self.assertTrue(bool(st2["is_skipped"]))

    upd_inf, st3 = tx.update(
        {"w": jnp.array([1.0, 1.0], dtype=jnp.float32)}, st2, p, loss=jnp.inf, grad_norm=1.0
    )
    np.testing.assert_array_equal(np.asarray(upd_inf["w"]), np.array([0.0, 0.0], dtype=np.float32))
    self.assertTrue(bool(st3["is_skipped"]))

  def test_splice_before_embedding_norm_matches_pytorch(self):
    from maxtext.common.common_types import DecoderBlockType, MODEL_MODE_TRAIN, MultimodalInput  # pylint: disable=import-outside-toplevel
    from maxtext.layers.nnx_decoders import NNXDecoder  # pylint: disable=import-outside-toplevel
    from maxtext.layers.normalizations import RMSNorm  # pylint: disable=import-outside-toplevel

    mesh = Mesh(np.array(jax.devices()[:1]), ("data",))
    rng = np.random.default_rng(321)
    emb_dim = 16
    tokens = np.array([[1, 100280, 2, 100280, 3]], dtype=np.int32)
    text_emb = rng.normal(size=(1, 5, emb_dim)).astype(np.float32)
    img_emb = rng.normal(size=(1, 2, emb_dim)).astype(np.float32)
    norm_scale = rng.uniform(0.5, 1.5, size=(emb_dim,)).astype(np.float32)

    def _run(splice_before: bool):
      cfg = types.SimpleNamespace(
          decoder_block=DecoderBlockType.OLMOE3,
          emb_dim=emb_dim,
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          use_multimodal=True,
          olmo_image_patch_token_id=100280,
          olmo_splice_before_embedding_norm=splice_before,
          context_sharding="context",
          logical_axis_rules=(),
          use_untrainable_positional_embedding=False,
          trainable_position_size=0,
          shard_mode=ShardMode.AUTO,
      )
      stub = types.SimpleNamespace(
          config=cfg,
          mesh=mesh,
          embedding_norm=RMSNorm(
              num_features=emb_dim, epsilon=1e-6, dtype=jnp.float32, weight_dtype=jnp.float32, rngs=nnx.Rngs(0)
          ),
          dropout=lambda x, deterministic=True: x,
          embed_tokens=lambda shared_emb, tok, mode: jnp.asarray(text_emb),
      )
      stub.embedding_norm.scale[...] = jnp.asarray(norm_scale)
      mm_in = MultimodalInput(image_embeddings=jnp.asarray(img_emb))
      return np.asarray(
          NNXDecoder._apply_embedding(  # pylint: disable=protected-access
              stub, None, jnp.asarray(tokens), jnp.arange(5)[None, :], True, MODEL_MODE_TRAIN, multimodal_input=mm_in
          )
      )

    out_v8 = _run(splice_before=True)
    out_legacy = _run(splice_before=False)

    y_pt = torch.tensor(text_emb).clone()
    y_pt[0, 1] += torch.tensor(img_emb[0, 0])
    y_pt[0, 3] += torch.tensor(img_emb[0, 1])
    ref_v8 = _pt_rms_norm(y_pt * (emb_dim**0.5), torch.tensor(norm_scale), eps=1e-6).numpy()

    ref_legacy = _pt_rms_norm(torch.tensor(text_emb) * (emb_dim**0.5), torch.tensor(norm_scale), eps=1e-6).clone()
    ref_legacy[0, 1] += torch.tensor(img_emb[0, 0])
    ref_legacy[0, 3] += torch.tensor(img_emb[0, 1])

    np.testing.assert_allclose(out_v8, ref_v8, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_legacy, ref_legacy.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_v8[0, [0, 2, 4]], out_legacy[0, [0, 2, 4]], rtol=1e-6, atol=1e-6)
    self.assertGreater(float(np.max(np.abs(out_v8[0, [1, 3]] - out_legacy[0, [1, 3]]))), 0.1)


@unittest.skipUnless(jax.device_count() >= NUM_DEVICES, f"needs {NUM_DEVICES} devices; run this file on its own")
class Commit3BranchedEmoAndMaskingTest(unittest.TestCase):
  """Tests v8 metadata builder, .npz round-trip, Branched EMo across CP, and masked LB/z-loss."""

  def setUp(self):
    super().setUp()
    self.devices = np.array(jax.devices()[:NUM_DEVICES])
    self.mesh_cp4 = Mesh(self.devices.reshape(4), ("context",))
    self.mesh_dp2_cp2 = Mesh(self.devices.reshape(2, 2), ("data", "context"))
    self.mesh_cp2_ep2 = Mesh(self.devices.reshape(2, 2), ("context", "expert"))

  def test_v8_metadata_builder_and_npz_roundtrip(self):
    # Row 0: branched ex 0 (prefix [0:4] with image at [1:3], branch 1 [4:6], branch 2 [6:8]),
    #        unbranched ex 1 [8:10] with image at [8], trailing pad [10:12].
    # Row 1: prefixless branched ex 0 (branch 1 [0:3], branch 2 [3:6]),
    #        branched ex 1 (prefix [6:8] with image [7], branch 1 [8:10] with image [8], branch 2 [10:12]).
    batch = {
        "input_ids": np.arange(24, dtype=np.int32).reshape(2, 12),
        "labels": np.arange(1, 25, dtype=np.int64).reshape(2, 12),
        "position_ids": np.array(
            [
                [0, 1, 2, 3, 4, 5, 4, 5, 0, 1, 0, 0],
                [0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 2, 3],
            ],
            dtype=np.int64,
        ),
        "example_ids": np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1],
                [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
            ],
            dtype=np.int64,
        ),
        "subsegment_ids": np.array(
            [
                [10000, 10000, 10000, 10000, 1, 1, 2, 2, 0, 0, 0, 0],
                [1, 1, 1, 2, 2, 2, 10000, 10000, 1, 1, 2, 2],
            ],
            dtype=np.int64,
        ),
        "token_type_ids": np.array(
            [
                [0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
            ],
            dtype=np.int64,
        ),
        "router_token_mask": np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=np.bool_,
        ),
    }
    mt = mm.olmo_core_batch_to_maxtext_batch(
        batch,
        max_target_length=12,
        max_crops_per_seq=1,
        max_pooled_patches_per_seq=2,
        n_patches_per_crop=4,
        patch_dim=4,
        include_v8_masking=True,
    )
    # Preserved overlapping branch position_ids!
    np.testing.assert_array_equal(mt["inputs_position"], batch["position_ids"].astype(np.int32))
    # Image span IDs split across prefix (pos 7) and branch 1 (pos 8) in row 1!
    np.testing.assert_array_equal(
        mt["image_span_ids"],
        np.array([[0, 1, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0]], dtype=np.int32),
    )
    # SSMax positions expand image spans to rightmost position in each span!
    np.testing.assert_array_equal(
        mt["ssmax_positions"],
        np.array([[0, 2, 2, 3, 4, 5, 4, 5, 0, 1, 0, 0], [0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 2, 3]], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        mt["emo_segment_ids"],
        np.array([[0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4], [0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4]], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        mt["emo_branch_prefix_end"],
        np.array(
            [[-1, -1, -1, -1, 3, 3, 3, 3, -1, -1, -1, -1], [-1, -1, -1, -1, -1, -1, -1, -1, 7, 7, 7, 7]],
            dtype=np.int32,
        ),
    )

    # Verify .npz save + seekable slice load round-trip preserves all v8 keys identically.
    with tempfile.TemporaryDirectory() as tmpdir:
      npz_path = os.path.join(tmpdir, "batch_00000.npz")
      mm.save_maxtext_batch_npz(npz_path, mt)
      loaded_all = mm.load_maxtext_batch_npz(
          npz_path, max_crops_per_seq=1, max_pooled_patches_per_seq=2, include_v8_masking=True
      )
      loaded_row1 = mm.load_maxtext_batch_npz(
          npz_path, max_crops_per_seq=1, max_pooled_patches_per_seq=2, row_slice=slice(1, 2), include_v8_masking=True
      )
      for k in mm._V8_MASKING_KEYS:  # pylint: disable=protected-access
        np.testing.assert_array_equal(loaded_all[k], mt[k])
        np.testing.assert_array_equal(loaded_row1[k], mt[k][1:2])

    # Verify _TrainedRowsHostLoader fills dropped rows with -1 for emo_branch_prefix_end.
    tr = mm._TrainedRowsHostLoader(iter([mt]), take=[0, -1])  # pylint: disable=protected-access
    out_tr = next(tr)
    np.testing.assert_array_equal(out_tr["emo_branch_prefix_end"][1], np.full((12,), -1, dtype=np.int32))
    np.testing.assert_array_equal(out_tr["router_token_mask"][1], np.zeros((12,), dtype=np.int32))

  def test_branched_emo_cp1_cp4_and_ep_gathered_match_pytorch(self):
    # Seq=32 across 4 shards of 8 tokens each:
    # Row 0: prefix [0:10] spans shards 0->1, branch 1 [10:19] spans 1->2, branch 2 [19:28] spans 2->3, pad [28:32].
    # Row 1: prefix [0:5] on shard 0, branch 1 [5:11] spans 0->1; ex 1 prefix [11:13] on shard 1,
    #        branch 1 [13:15] (local parent on shard 1!), branch 2 [15:20] (local->cross parent 12 on shard 2!),
    #        unbranched ex 2 [20:32].
    # Row 2: prefixless branches [0:10] and [10:20] + unbranched [20:26] + pad [26:32].
    # Row 3: single unbranched doc [0:32] with masked tokens in the middle.
    emo_seg = np.array(
        [
            [0] * 10 + [1] * 9 + [2] * 9 + [3] * 4,
            [0] * 5 + [1] * 6 + [2] * 2 + [3] * 2 + [4] * 5 + [5] * 12,
            [0] * 10 + [1] * 10 + [2] * 6 + [3] * 6,
            [0] * 32,
        ],
        dtype=np.int32,
    )
    prefix_end = np.array(
        [
            [-1] * 10 + [9] * 9 + [9] * 9 + [-1] * 4,
            [-1] * 5 + [4] * 6 + [-1] * 2 + [12] * 2 + [12] * 5 + [-1] * 12,
            [-1] * 32,
            [-1] * 32,
        ],
        dtype=np.int32,
    )
    rtm = np.ones((4, 32), dtype=np.int32)
    rtm[0, 28:] = 0
    rtm[2, 26:] = 0
    rtm[3, 14:18] = 0
    stacked = jnp.stack([jnp.asarray(emo_seg), jnp.asarray(prefix_end), jnp.asarray(rtm)], axis=-1)
    logits = jax.random.normal(jax.random.PRNGKey(99), (4, 32, 16), dtype=jnp.float32)

    for causal in (True, False):
      ref_pt = _pt_emo_mask_logits(
          torch.tensor(np.asarray(logits)),
          torch.tensor(emo_seg, dtype=torch.long),
          torch.tensor(prefix_end, dtype=torch.long),
          torch.tensor(rtm, dtype=torch.bool),
          torch.full((4, 32), 4, dtype=torch.long),
          causal=causal,
      ).numpy()

      # 1. CP=1 matches PyTorch bit-for-bit!
      router_cp1 = _make_emo_router_stub(self.mesh_cp4, causal=causal, eval_pool=4, call_mode="inference")
      got_cp1 = np.asarray(
          olmoe3.OLMoE3LatentRoutedMoE._emo_mask_logits(router_cp1, logits, stacked, None)  # pylint: disable=protected-access
      )
      np.testing.assert_array_equal(np.isfinite(got_cp1), np.isfinite(ref_pt))
      np.testing.assert_allclose(np.where(np.isfinite(got_cp1), got_cp1, 0.0), np.where(np.isfinite(ref_pt), ref_pt, 0.0))

      # 2. CP=4 sharded-sequence matches PyTorch bit-for-bit (both lean/argsort & check_vma=True)!
      for lean, bisect in ((False, False), (True, True)):
        router_cp4 = _make_emo_router_stub(
            self.mesh_cp4, causal=causal, lean=lean, bisect=bisect, eval_pool=4, call_mode="inference"
        )

        def _body(x, meta, r=router_cp4):
          return olmoe3.OLMoE3LatentRoutedMoE._emo_mask_logits(r, x, meta, None)  # pylint: disable=protected-access

        fn_cp4 = jax.jit(
            jax.shard_map(
                _body,
                mesh=self.mesh_cp4,
                in_specs=(P(None, "context", None), P(None, "context", None)),
                out_specs=P(None, "context", None),
                check_vma=True,
            )
        )
        tok = moe.SEQ_SHARD_AXES.set(("context",))
        try:
          got_cp4 = np.asarray(fn_cp4(logits, stacked))
        finally:
          moe.SEQ_SHARD_AXES.reset(tok)
        np.testing.assert_array_equal(got_cp4, got_cp1)

      # 3. Gradient parity CP=1 vs CP=4 with check_vma=True.
      router_g = _make_emo_router_stub(self.mesh_cp4, causal=causal, lean=True, bisect=True, eval_pool=4)

      def _loss_cp1(x, r=router_g):
        m = olmoe3.OLMoE3LatentRoutedMoE._emo_mask_logits(r, x, stacked, None)  # pylint: disable=protected-access
        return jnp.sum(jax.nn.softmax(m, axis=-1) * jnp.arange(16, dtype=jnp.float32))

      def _loss_cp4(x, r=router_g):
        fn = jax.shard_map(
            lambda xi, mi: olmoe3.OLMoE3LatentRoutedMoE._emo_mask_logits(r, xi, mi, None),  # pylint: disable=protected-access
            mesh=self.mesh_cp4,
            in_specs=(P(None, "context", None), P(None, "context", None)),
            out_specs=P(None, "context", None),
            check_vma=True,
        )
        tok = moe.SEQ_SHARD_AXES.set(("context",))
        try:
          m = fn(x, stacked)
        finally:
          moe.SEQ_SHARD_AXES.reset(tok)
        return jnp.sum(jax.nn.softmax(m, axis=-1) * jnp.arange(16, dtype=jnp.float32))

      v1, g1 = jax.value_and_grad(_loss_cp1)(logits)
      v4, g4 = jax.jit(jax.value_and_grad(_loss_cp4))(logits)
      np.testing.assert_allclose(float(v4), float(v1), rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(np.asarray(g4), np.asarray(g1), rtol=1e-5, atol=1e-6)

    # 4. Training random pools: every sibling branch inherits its shared prefix's EXACT pool size across CP=4!
    router_train = _make_emo_router_stub(
        self.mesh_cp4,
        causal=True,
        lean=True,
        bisect=True,
        choices=(2, 4, 8, 16),
        probs=(0.25, 0.25, 0.25, 0.25),
        call_mode="train",
    )
    fn_train = jax.jit(
        jax.shard_map(
            lambda x, m, k: olmoe3.OLMoE3LatentRoutedMoE._emo_mask_logits(router_train, x, m, k),  # pylint: disable=protected-access
            mesh=self.mesh_cp4,
            in_specs=(P(None, "context", None), P(None, "context", None), P()),
            out_specs=P(None, "context", None),
            check_vma=True,
        )
    )
    tok = moe.SEQ_SHARD_AXES.set(("context",))
    try:
      got_tr = np.asarray(fn_train(logits, stacked, jax.random.PRNGKey(2026)))
    finally:
      moe.SEQ_SHARD_AXES.reset(tok)
    pool_counts = np.sum(np.isfinite(got_tr), axis=-1)
    # Row 0: prefix [0:10] + branch 1 [10:19] + branch 2 [19:28] ALL share one identical pool size!
    self.assertEqual(len(set(pool_counts[0, :28].tolist())), 1)
    # Row 1: ex 0 prefix+branch [0:11] share one pool; ex 1 prefix+both branches [11:20] share one pool!
    self.assertEqual(len(set(pool_counts[1, :11].tolist())), 1)
    self.assertEqual(len(set(pool_counts[1, 11:20].tolist())), 1)

    # 5. EP_GATHERED_AXES unfolding (cp-as-ep) with 3D stacked input_ids matches CP=1!
    router_ep = _make_emo_router_stub(self.mesh_cp2_ep2, causal=True, eval_pool=4, call_mode="inference")

    def _ep_body(x_loc, m_loc):
      x_ag = jax.lax.all_gather(x_loc, ("context", "expert"), axis=0, tiled=True)
      m_ag = jax.lax.all_gather(m_loc, ("context", "expert"), axis=0, tiled=True)
      # Wait: standard roe_ag_and_route gathers with axis_name=("context", "expert"), yielding shape
      # (CP * EP * B_loc, S_loc, ...).
      out_ag = olmoe3.OLMoE3LatentRoutedMoE._emo_mask_logits(router_ep, x_ag, m_ag, None)  # pylint: disable=protected-access
      # Slice back this shard's chunk along axis 0.
      idx = jax.lax.axis_index(("context", "expert"))
      b_loc = x_loc.shape[0]
      return jax.lax.dynamic_slice_in_dim(out_ag, idx * b_loc, b_loc, axis=0)

    fn_ep = jax.jit(
        jax.shard_map(
            _ep_body,
            mesh=self.mesh_cp2_ep2,
            in_specs=(P("expert", "context", None), P("expert", "context", None)),
            out_specs=P("expert", "context", None),
            check_vma=False,
        )
    )
    tok_s = moe.SEQ_SHARD_AXES.set(("context",))
    tok_e = moe.EP_GATHERED_AXES.set(("context", "expert"))
    try:
      got_ep = np.asarray(fn_ep(logits, stacked))
    finally:
      moe.EP_GATHERED_AXES.reset(tok_e)
      moe.SEQ_SHARD_AXES.reset(tok_s)
    router_cp1_c = _make_emo_router_stub(self.mesh_cp4, causal=True, eval_pool=4, call_mode="inference")
    ref_cp1_c = np.asarray(
        olmoe3.OLMoE3LatentRoutedMoE._emo_mask_logits(router_cp1_c, logits, stacked, None)  # pylint: disable=protected-access
    )
    np.testing.assert_array_equal(got_ep, ref_cp1_c)

  def test_masked_load_balance_loss_and_grad_with_all_padding_shard(self):
    # B=4, S=16 sharded on (data=2, context=2) -> local shape [2, 8].
    # Make context shard 1 (tokens 8..15) on data shard 1 (rows 2..3) 100% padding!
    rng = np.random.default_rng(55)
    logits_np = rng.normal(size=(4, 16, 16)).astype(np.float32)
    rtm_np = np.ones((4, 16), dtype=np.int32)
    rtm_np[0, 12:] = 0
    rtm_np[1, 10:] = 0
    rtm_np[2, 6:] = 0  # shard (data=1, context=1) has ZERO valid tokens!
    rtm_np[3, 4:] = 0

    # Reference PyTorch global masked LB loss + gradient w.r.t. logits.
    l_pt = torch.tensor(logits_np, requires_grad=True)
    probs_pt = F.softmax(l_pt, dim=-1)
    top_k_pt = torch.topk(probs_pt.detach(), k=2, dim=-1).indices  # [4, 16, 2]
    mask_pt = torch.tensor(rtm_np, dtype=torch.float32)
    counts_pt = torch.zeros(16, dtype=torch.float32)
    counts_pt.scatter_add_(0, top_k_pt.reshape(-1), mask_pt.unsqueeze(-1).expand_as(top_k_pt).reshape(-1))
    valid_tot = mask_pt.sum().clamp_min(1.0)
    mean_probs_pt = (probs_pt * mask_pt.unsqueeze(-1)).sum(dim=(0, 1)) / valid_tot
    lb_pt = 0.01 * (16 / 2) * (mean_probs_pt * counts_pt).sum() / valid_tot
    lb_pt.backward()
    ref_val = float(lb_pt.detach().item())
    ref_grad = l_pt.grad.numpy()

    top_k_jax = jnp.asarray(top_k_pt.numpy(), dtype=jnp.int32)
    logits_jax = jnp.asarray(logits_np)
    mask_jax = jnp.asarray(rtm_np != 0)

    # Sharded (data=2, context=2) MaxText load_balance_loss with 100%-padding shard!
    router = _make_emo_router_stub(
        self.mesh_dp2_cp2, causal=True, global_lb=True, lb_weight=0.01, router_metrics=True, scatter_counts=True
    )

    def _sharded_lb(l_in):
      def _body(l_loc, idx_loc, m_loc):
        probs_loc = jax.nn.softmax(l_loc.astype(jnp.float32), axis=-1)
        t_lb = moe.LB_REDUCE_AXES.set(("data", "context"))
        t_m = moe.ROUTER_TOKEN_MASK.set(m_loc)
        try:
          res = olmoe3.OLMoE3LatentRoutedMoE.load_balance_loss(router, idx_loc, probs_loc)
        finally:
          moe.ROUTER_TOKEN_MASK.reset(t_m)
          moe.LB_REDUCE_AXES.reset(t_lb)
        return res

      out = jax.shard_map(
          _body,
          mesh=self.mesh_dp2_cp2,
          in_specs=(P("data", "context", None), P("data", "context", None), P("data", "context")),
          out_specs=P(),
          check_vma=False,
      )(l_in, top_k_jax, mask_jax)
      return out[0], out

    (val, metrics), grad = jax.jit(jax.value_and_grad(_sharded_lb, has_aux=True))(logits_jax)
    np.testing.assert_allclose(float(val), ref_val, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(grad), ref_grad, rtol=1e-5, atol=1e-6)
    # Padding tokens MUST receive exact zero gradient!
    np.testing.assert_array_equal(np.asarray(grad)[rtm_np == 0], 0.0)
    # Global load imbalance metric matches masked counts max/mean!
    expected_imb = float(counts_pt.max() / counts_pt.mean().clamp_min(1e-9))
    np.testing.assert_allclose(float(metrics[2]), expected_imb, rtol=1e-5, atol=1e-6)

    # Also verify precomputed density_prob path matches identically!
    def _sharded_lb_density(l_in):
      def _body(l_loc, idx_loc, m_loc):
        probs_loc = jax.nn.softmax(l_loc.astype(jnp.float32), axis=-1)
        dens = jnp.mean(probs_loc * m_loc.astype(jnp.float32)[..., None], axis=1)
        t_lb = moe.LB_REDUCE_AXES.set(("data", "context"))
        t_m = moe.ROUTER_TOKEN_MASK.set(m_loc)
        try:
          res = olmoe3.OLMoE3LatentRoutedMoE.load_balance_loss(router, idx_loc, None, density_prob=dens)
        finally:
          moe.ROUTER_TOKEN_MASK.reset(t_m)
          moe.LB_REDUCE_AXES.reset(t_lb)
        return res[0]

      return jax.shard_map(
          _body,
          mesh=self.mesh_dp2_cp2,
          in_specs=(P("data", "context", None), P("data", "context", None), P("data", "context")),
          out_specs=P(),
          check_vma=False,
      )(l_in, top_k_jax, mask_jax)

    val_d, grad_d = jax.jit(jax.value_and_grad(_sharded_lb_density))(logits_jax)
    np.testing.assert_allclose(float(val_d), ref_val, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(grad_d), ref_grad, rtol=1e-5, atol=1e-6)

  def _make_v8_attention_fixture(self, seq_len: int = 256):
    # Packed 2-row v8 fixture with bidirectional image spans crossing 128-token block boundaries,
    # prefixed & prefixless sibling branches, multiple documents, and trailing padding.
    seg = np.zeros((2, seq_len), dtype=np.int32)
    sub = np.zeros((2, seq_len), dtype=np.int32)
    img = np.zeros((2, seq_len), dtype=np.int32)

    # Row 0: doc 1 [0:220] = prefix [0:100] (img span 1 [20:70]), branch 1 [100:180] (img span 2 [110:155]
    #        crossing the 128 block boundary!), branch 2 [180:220] (img span 3 [190:205]);
    #        doc 2 [220:245] unbranched (img span 4 [225:235]); pad [245:256] (seg=0, sub=0, img=0).
    seg[0, :220] = 1
    seg[0, 220:245] = 2
    sub[0, :100] = 10000
    sub[0, 100:180] = 1
    sub[0, 180:220] = 2
    img[0, 20:70] = 1
    img[0, 110:155] = 2
    img[0, 190:205] = 3
    img[0, 225:235] = 4

    # Row 1: doc 1 [0:140] = prefixless branch 1 [0:64] (img span 1 [10:40]) +
    #        branch 2 [64:140] (img span 2 [120:136] crossing 128!);
    #        doc 2 [140:256] = prefix [140:180] + branch 1 [180:215] + branch 2 [215:256].
    seg[1, :140] = 1
    seg[1, 140:] = 2
    sub[1, :64] = 1
    sub[1, 64:140] = 2
    sub[1, 140:180] = 10000
    sub[1, 180:215] = 1
    sub[1, 215:] = 2
    img[1, 10:40] = 1
    img[1, 120:136] = 2
    img[1, 150:172] = 3
    return seg, sub, img

  def _pytorch_v8_attention_ref(self, q_np, k_np, v_np, do_np, seg_np, sub_np, img_np):
    """Exact PyTorch FlexAttentionBackend._build_mask_mod reference (q/k/v: [B, H, S, D])."""
    q_pt = torch.tensor(q_np, dtype=torch.float32, requires_grad=True)
    k_pt = torch.tensor(k_np, dtype=torch.float32, requires_grad=True)
    v_pt = torch.tensor(v_np, dtype=torch.float32, requires_grad=True)
    do_pt = torch.tensor(do_np, dtype=torch.float32)

    _, h_q, s, _ = q_pt.shape
    h_kv = k_pt.shape[1]
    rep = h_q // h_kv
    k_rep = k_pt.repeat_interleave(rep, dim=1)
    v_rep = v_pt.repeat_interleave(rep, dim=1)

    q_idx = torch.arange(s)[None, :, None]
    kv_idx = torch.arange(s)[None, None, :]
    seg_t = torch.tensor(seg_np, dtype=torch.long)
    sub_t = torch.tensor(sub_np, dtype=torch.long)
    img_t = torch.tensor(img_np, dtype=torch.long)

    # Exact OLMo-core FlexAttentionBackend._build_mask_mod formula:
    allow = kv_idx <= q_idx
    allow = allow | ((img_t[:, :, None] > 0) & (img_t[:, :, None] == img_t[:, None, :]))
    allow = allow & (sub_t[:, :, None] <= sub_t[:, None, :])
    allow = allow & (seg_t[:, :, None] == seg_t[:, None, :])

    scores = torch.matmul(q_pt, k_rep.transpose(-1, -2))
    scores = scores.masked_fill(~allow[:, None, :, :], -1e9)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_rep)
    loss = (out * do_pt).sum()
    loss.backward()
    return out.detach().numpy(), q_pt.grad.numpy(), k_pt.grad.numpy(), v_pt.grad.numpy()

  def test_v8_splash_attention_fwd_and_bwd_match_pytorch_flex_mask(self):
    seq_len = 256
    h_q, h_kv, head_dim = 4, 2, 128
    seg_np, sub_np, img_np = self._make_v8_attention_fixture(seq_len)

    key = jax.random.PRNGKey(2026)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    q_np = np.asarray(jax.random.normal(k1, (2, h_q, seq_len, head_dim), dtype=jnp.float32) * 0.2)
    k_np = np.asarray(jax.random.normal(k2, (2, h_kv, seq_len, head_dim), dtype=jnp.float32) * 0.2)
    v_np = np.asarray(jax.random.normal(k3, (2, h_kv, seq_len, head_dim), dtype=jnp.float32) * 0.2)
    do_np = np.asarray(jax.random.normal(k4, (2, h_q, seq_len, head_dim), dtype=jnp.float32) * 0.2)

    ref_out, ref_dq, ref_dk, ref_dv = self._pytorch_v8_attention_ref(q_np, k_np, v_np, do_np, seg_np, sub_np, img_np)

    q_j = jnp.asarray(q_np)
    k_j = jnp.asarray(k_np)
    v_j = jnp.asarray(v_np)
    do_j = jnp.asarray(do_np)
    seg_j = jnp.asarray(seg_np)
    sub_j = jnp.asarray(sub_np)
    img_j = jnp.asarray(img_np)

    # Test both unfused (separate dq/dkv) and fused backward kernels, at CP=1 and CP=2!
    mask = splash_attention_mask.CausalMask(shape=(seq_len, seq_len), offset=128)
    multi_head_mask = splash_attention_mask.MultiHeadMask(masks=(mask,) * h_q)

    for use_fused in (False, True):
      block_sizes = maxtext_splash_kernel.BlockSizes(
          block_q=128,
          block_kv=128,
          block_kv_compute=128,
          block_q_dkv=128,
          block_kv_dkv=128,
          block_kv_dkv_compute=128,
          block_q_dq=None if use_fused else 128,
          block_kv_dq=None if use_fused else 128,
          use_fused_bwd_kernel=use_fused,
      )

      # 1. CP=1
      kernel_cp1 = maxtext_splash_kernel.make_splash_mha(
          mask=multi_head_mask,
          head_shards=1,
          q_seq_shards=1,
          block_sizes=block_sizes,
          interpret=True,
      )

      def _loss_cp1(q_in, k_in, v_in, kern=kernel_cp1):
        seg_t = maxtext_splash_kernel.SegmentIds(seg_j, seg_j)
        extra = maxtext_splash_kernel.V8MaskIds(img_j, img_j, sub_j, sub_j)
        out = jax.vmap(kern, in_axes=(0, 0, 0, 0, 0))(q_in, k_in, v_in, seg_t, extra)
        return jnp.sum(out * do_j), out

      (_, out_cp1), (dq_cp1, dk_cp1, dv_cp1) = jax.value_and_grad(_loss_cp1, argnums=(0, 1, 2), has_aux=True)(
          q_j, k_j, v_j
      )
      np.testing.assert_allclose(np.asarray(out_cp1), ref_out, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dq_cp1), ref_dq, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dk_cp1), ref_dk, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dv_cp1), ref_dv, rtol=1e-4, atol=1e-4)

      # 2. CP=2 sharded Q (and sharded q_img, q_sub, q_seg) via shard_map on mesh_dp2_cp2!
      kernel_cp2 = maxtext_splash_kernel.make_splash_mha(
          mask=multi_head_mask,
          head_shards=1,
          q_seq_shards=2,
          block_sizes=block_sizes,
          interpret=True,
      )
      kernel_spec = kernel_cp2.manual_sharding_spec(jax.sharding.NamedSharding(self.mesh_dp2_cp2, P(None, "context")))

      def _fwd_cp2(q_in, k_in, v_in, kern=kernel_cp2, k_spec=kernel_spec):
        @functools.partial(
            jax.shard_map,
            mesh=self.mesh_dp2_cp2,
            in_specs=(
                P("data", None, "context", None),
                P("data", None, None, None),
                P("data", None, None, None),
                P("data", "context"),
                P("data", None),
                P("data", "context"),
                P("data", None),
                P("data", "context"),
                P("data", None),
                k_spec,
            ),
            out_specs=P("data", None, "context", None),
            check_vma=False,
        )
        def _body(q_l, k_l, v_l, sq, skv, iq, ikv, subq, subkv, k_lcl):
          seg_t = maxtext_splash_kernel.SegmentIds(sq, skv)
          extra = maxtext_splash_kernel.V8MaskIds(iq, ikv, subq, subkv)
          return jax.vmap(k_lcl, in_axes=(0, 0, 0, 0, 0))(q_l, k_l, v_l, seg_t, extra)

        return _body(q_in, k_in, v_in, seg_j, seg_j, img_j, img_j, sub_j, sub_j, kern)

      def _loss_cp2(q_in, k_in, v_in):
        out = _fwd_cp2(q_in, k_in, v_in)
        return jnp.sum(out * do_j), out

      (_, out_cp2), (dq_cp2, dk_cp2, dv_cp2) = jax.jit(
          jax.value_and_grad(_loss_cp2, argnums=(0, 1, 2), has_aux=True)
      )(q_j, k_j, v_j)
      np.testing.assert_allclose(np.asarray(out_cp2), ref_out, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dq_cp2), ref_dq, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dk_cp2), ref_dk, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(np.asarray(dv_cp2), ref_dv, rtol=1e-4, atol=1e-4)

  def test_attention_op_dot_product_v8_mask_matches_pytorch(self):
    seq_len = 64
    h_q, h_kv, head_dim = 4, 2, 16
    seg_np = np.zeros((2, seq_len), dtype=np.int32)
    sub_np = np.zeros((2, seq_len), dtype=np.int32)
    img_np = np.zeros((2, seq_len), dtype=np.int32)
    seg_np[0, :52] = 1
    seg_np[0, 52:60] = 2
    sub_np[0, :20] = 10000
    sub_np[0, 20:36] = 1
    sub_np[0, 36:52] = 2
    img_np[0, 5:14] = 1
    img_np[0, 24:32] = 2
    img_np[0, 53:58] = 3
    seg_np[1, :30] = 1
    seg_np[1, 30:] = 2
    sub_np[1, :15] = 1
    sub_np[1, 15:30] = 2
    sub_np[1, 30:44] = 10000
    sub_np[1, 44:54] = 1
    sub_np[1, 54:] = 2
    img_np[1, 3:10] = 1
    img_np[1, 32:40] = 2

    key = jax.random.PRNGKey(77)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    q_bshd = np.asarray(jax.random.normal(k1, (2, seq_len, h_q, head_dim), dtype=jnp.float32) * 0.25)
    k_bshd = np.asarray(jax.random.normal(k2, (2, seq_len, h_kv, head_dim), dtype=jnp.float32) * 0.25)
    v_bshd = np.asarray(jax.random.normal(k3, (2, seq_len, h_kv, head_dim), dtype=jnp.float32) * 0.25)
    do_bshd = np.asarray(jax.random.normal(k4, (2, seq_len, h_q, head_dim), dtype=jnp.float32) * 0.25)

    ref_out, ref_dq, ref_dk, ref_dv = self._pytorch_v8_attention_ref(
        np.transpose(q_bshd, (0, 2, 1, 3)),
        np.transpose(k_bshd, (0, 2, 1, 3)),
        np.transpose(v_bshd, (0, 2, 1, 3)),
        np.transpose(do_bshd, (0, 2, 1, 3)),
        seg_np,
        sub_np,
        img_np,
    )

    cfg = types.SimpleNamespace(
        attention_type="global",
        use_mla_absorbed_mqa=False,
        causal_block_size=None,
        context_parallel_strategy="all_gather",
        context_parallel_load_balance=False,
        context_sharding="context",
        ulysses_context_sharding="",
        use_tokamax_splash=False,
        use_jax_splash=False,
        shard_mode=ShardMode.AUTO,
        debug_sharding=False,
        ici_context_autoregressive_parallelism=0,
        matmul_precision="default",
        moba=False,
        olmo_splash_bidir_offset=5120,
    )
    mesh1 = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape((1,)), ("data",))
    op = attention_op.AttentionOp(
        config=cfg,
        mesh=mesh1,
        attention_kernel="dot_product",
        max_target_length=seq_len,
        num_query_heads=h_q,
        num_kv_heads=h_kv,
        float32_qk_product=True,
        float32_logits=True,
        dtype=jnp.float32,
    )

    def _dot_loss(q_in, k_in, v_in):
      out = op(
          query=q_in,
          key=k_in,
          value=v_in,
          decoder_segment_ids=jnp.asarray(seg_np),
          inputs_positions=None,
          model_mode="train",
          image_span_ids=jnp.asarray(img_np),
          subsegment_ids=jnp.asarray(sub_np),
      )
      return jnp.sum(out * jnp.asarray(do_bshd)), out

    (_, out_j), (dq_j, dk_j, dv_j) = jax.value_and_grad(_dot_loss, argnums=(0, 1, 2), has_aux=True)(
        jnp.asarray(q_bshd), jnp.asarray(k_bshd), jnp.asarray(v_bshd)
    )
    np.testing.assert_allclose(np.asarray(out_j), np.transpose(ref_out, (0, 2, 1, 3)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dq_j), np.transpose(ref_dq, (0, 2, 1, 3)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dk_j), np.transpose(ref_dk, (0, 2, 1, 3)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(dv_j), np.transpose(ref_dv, (0, 2, 1, 3)), rtol=1e-5, atol=1e-5)


class Commit5BranchedKdaTest(unittest.TestCase):
  """Tests exact branched conv1d, branched chunk_kda (fwd+bwd), and OLMoE3KimiDeltaAttention CP=1/2/4."""

  def _make_branched_kda_fixture(self, seq_len: int = 256):
    # Packed 2-row sequence covering mid-chunk prefix starts, multi-chunk prefixes, multi-chunk branches,
    # multiple prefixed branched docs in the same row (testing s_saved/r_saved overwrite/reset),
    # tiny prefix (< conv_size), prefixless branches, unbranched docs, and trailing padding.
    doc = np.zeros((2, seq_len), dtype=np.int32)
    sub = np.zeros((2, seq_len), dtype=np.int32)

    # Row 0:
    # - doc 1 [0:30]: unbranched (ends mid-chunk for C=64)
    # - doc 2 [30:175]: prefix [30:55] + branch 1 [55:130] (len 75 > 64!) + branch 2 [130:155] + branch 3 [155:175]
    # - doc 3 [175:235]: prefixless branch 1 [175:205] + branch 2 [205:235]
    # - doc 4 [235:256]: trailing padding run
    doc[0, 0:30] = 1
    doc[0, 30:175] = 2
    sub[0, 30:55] = 10000
    sub[0, 55:130] = 1
    sub[0, 130:155] = 2
    sub[0, 155:175] = 3
    doc[0, 175:235] = 3
    sub[0, 175:205] = 1
    sub[0, 205:235] = 2
    doc[0, 235:256] = 4

    # Row 1:
    # - doc 1 [0:165]: multi-chunk prefix [0:85] (len 85 > 64!) + branch 1 [85:125] + branch 2 [125:165]
    # - doc 2 [165:225]: second prefixed branched doc in same row, tiny prefix [165:167] (len 2 < conv_size-1!)
    #                    + branch 1 [167:195] + branch 2 [195:225]
    # - doc 3 [225:256]: unbranched doc
    doc[1, 0:165] = 1
    sub[1, 0:85] = 10000
    sub[1, 85:125] = 1
    sub[1, 125:165] = 2
    doc[1, 165:225] = 2
    sub[1, 165:167] = 10000
    sub[1, 167:195] = 1
    sub[1, 195:225] = 2
    doc[1, 225:256] = 3
    return doc, sub

  @staticmethod
  def _tree_delta_rule_ref(q, k, v, log_decay, beta, doc_np, sub_np):
    """Exact differentiable step-by-step independent-branch KDA recurrence reference in fp32."""
    bsz, seq_len, heads, dv = v.shape
    dk = q.shape[-1]
    out_rows = []
    for b in range(bsz):
      row_slices = [None] * seq_len

      def _run_seg(s_init, start, end):
        q_s = q[b, start:end]
        k_s = k[b, start:end]
        v_s = v[b, start:end]
        ld_s = log_decay[b, start:end]
        bt_s = beta[b, start:end]

        def step(state, inp):
          qt, kt, vt, ldt, btt = inp
          state = state * jnp.exp(ldt)[..., None]
          pred = jnp.einsum("hdv,hd->hv", state, kt)
          state = state + jnp.einsum("hd,hv->hdv", kt * btt[:, None], vt - pred)
          ot = jnp.einsum("hdv,hd->hv", state, qt)
          return state, ot

        return jax.lax.scan(step, s_init, (q_s, k_s, v_s, ld_s, bt_s))

      zero_s = jnp.zeros((heads, dk, dv), dtype=jnp.float32)
      pieces = []
      for _, r_start, r_end, branches in mm._iter_validated_examples_np(  # pylint: disable=protected-access
          sub_np[b : b + 1], doc_np[b : b + 1]
      ):
        if branches is None:
          if r_end > r_start:
            _, o_r = _run_seg(zero_s, r_start, r_end)
            pieces.append((r_start, r_end, o_r))
        elif r_end == r_start:
          for b_s, b_e in branches:
            _, o_b = _run_seg(zero_s, b_s, b_e)
            pieces.append((b_s, b_e, o_b))
        else:
          s_pref, o_p = _run_seg(zero_s, r_start, r_end)
          pieces.append((r_start, r_end, o_p))
          for b_s, b_e in branches:
            _, o_b = _run_seg(s_pref, b_s, b_e)
            pieces.append((b_s, b_e, o_b))
      pieces.sort(key=lambda t: t[0])
      out_rows.append(jnp.concatenate([p[2] for p in pieces], axis=0))
    return jnp.stack(out_rows, axis=0)

  def test_branched_causal_depthwise_conv_fwd_and_grad_match_independent_branches(self):
    seq_len, width, conv_k = 256, 32, 4
    doc_np, sub_np = self._make_branched_kda_fixture(seq_len)
    plan = mm.build_kda_branch_plan_np(doc_np, sub_np, chunk_size=64, pad_tokens=384, conv_size=conv_k)

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(501), 3)
    x_j = jax.random.normal(k1, (2, seq_len, width), dtype=jnp.float32) * 0.5
    w_j = jax.random.normal(k2, (width, conv_k), dtype=jnp.float32) * 0.5
    do_j = jax.random.normal(k3, (2, seq_len, width), dtype=jnp.float32) * 0.5

    def _ref_conv(x_in, w_in):
      rows = []
      for b in range(2):
        pieces = []
        for _, r_s, r_e, branches in mm._iter_validated_examples_np(  # pylint: disable=protected-access
            sub_np[b : b + 1], doc_np[b : b + 1]
        ):
          if branches is None:
            o = olmoe3.causal_depthwise_conv(x_in[b : b + 1, r_s:r_e], w_in, None)[0]
            pieces.append((r_s, r_e, o))
          elif r_e == r_s:
            for b_s, b_e in branches:
              o = olmoe3.causal_depthwise_conv(x_in[b : b + 1, b_s:b_e], w_in, None)[0]
              pieces.append((b_s, b_e, o))
          else:
            o_p = olmoe3.causal_depthwise_conv(x_in[b : b + 1, r_s:r_e], w_in, None)[0]
            pieces.append((r_s, r_e, o_p))
            p_len = r_e - r_s
            for b_s, b_e in branches:
              comb = jnp.concatenate([x_in[b : b + 1, r_s:r_e], x_in[b : b + 1, b_s:b_e]], axis=1)
              o_b = olmoe3.causal_depthwise_conv(comb, w_in, None)[0, p_len:]
              pieces.append((b_s, b_e, o_b))
        pieces.sort(key=lambda t: t[0])
        rows.append(jnp.concatenate([p[2] for p in pieces], axis=0))
      out = jnp.stack(rows, axis=0)
      return jnp.sum(out * do_j), out

    def _got_conv(x_in, w_in):
      out = olmoe3.branched_causal_depthwise_conv(x_in, w_in, jnp.asarray(plan["kda_conv_prev_idx"]))
      return jnp.sum(out * do_j), out

    (_, ref_out), (ref_dx, ref_dw) = jax.value_and_grad(_ref_conv, argnums=(0, 1), has_aux=True)(x_j, w_j)
    (_, got_out), (got_dx, got_dw) = jax.value_and_grad(_got_conv, argnums=(0, 1), has_aux=True)(x_j, w_j)
    np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(got_dx), np.asarray(ref_dx), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(got_dw), np.asarray(ref_dw), rtol=1e-5, atol=1e-5)

  def test_branched_chunk_kda_fwd_and_bwd_match_independent_tree_recurrence(self):
    seq_len, chunk_size, pad_tokens = 256, 64, 384
    heads, dk, dv = 2, 16, 16
    doc_np, sub_np = self._make_branched_kda_fixture(seq_len)
    plan = mm.build_kda_branch_plan_np(doc_np, sub_np, chunk_size=chunk_size, pad_tokens=pad_tokens, conv_size=4)

    keys = jax.random.split(jax.random.PRNGKey(502), 6)
    q_raw = jax.random.normal(keys[0], (2, seq_len, heads, dk), dtype=jnp.float32)
    k_raw = jax.random.normal(keys[1], (2, seq_len, heads, dk), dtype=jnp.float32)
    q_j = olmoe3._l2_normalize(q_raw) * (dk**-0.5)  # pylint: disable=protected-access
    k_j = olmoe3._l2_normalize(k_raw)  # pylint: disable=protected-access
    v_j = jax.random.normal(keys[2], (2, seq_len, heads, dv), dtype=jnp.float32) * 0.4
    ld_j = -jax.nn.softplus(jax.random.normal(keys[3], (2, seq_len, heads, dk), dtype=jnp.float32) - 1.5) * 0.25
    beta_j = 1.5 * jax.nn.sigmoid(jax.random.normal(keys[4], (2, seq_len, heads), dtype=jnp.float32))
    do_j = jax.random.normal(keys[5], (2, seq_len, heads, dv), dtype=jnp.float32) * 0.4

    def _ref_loss(q_in, k_in, v_in, ld_in, bt_in):
      out = self._tree_delta_rule_ref(q_in, k_in, v_in, ld_in, bt_in, doc_np, sub_np)
      return jnp.sum(out * do_j), out

    (_, ref_out), ref_grads = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
        q_j, k_j, v_j, ld_j, beta_j
    )

    gather_j = jnp.asarray(plan["kda_gather_idx"])
    scatter_j = jnp.asarray(plan["kda_scatter_idx"])
    resets_j = jnp.asarray(plan["kda_resets"]).astype(bool)
    branch_ops_j = jnp.asarray(plan["kda_branch_ops"])

    for layout, state_stride, save_res in (
        ("token_major", 0, False),
        ("token_major", 1, False),
        ("token_major", 0, "wy"),
        ("chunk_major", 0, False),
        ("chunk_major", 1, False),
    ):

      def _got_loss(q_in, k_in, v_in, ld_in, bt_in, lay=layout, st=state_stride, sr=save_res):
        q_k, k_k, v_k, ld_k, bt_k = olmoe3._pad_and_gather_kda_inputs(  # pylint: disable=protected-access
            q_in, k_in, v_in, ld_in, bt_in, gather_j
        )
        out_kda = kda.chunk_kda(
            q_k,
            k_k,
            v_k,
            ld_k,
            bt_k,
            resets=resets_j,
            branch_ops=branch_ops_j,
            chunk_size=chunk_size,
            state_dtype=jnp.float32,
            layout=lay,
            outer_block=16,
            inverse_precision=jax.lax.Precision.HIGHEST,
            output_dtype=jnp.float32,
            save_residuals=sr,
            state_stride=st,
            interpret=True,
        )
        out = out_kda[jnp.arange(2)[:, None], scatter_j]
        return jnp.sum(out * do_j), out

      (_, got_out), got_grads = jax.jit(jax.value_and_grad(_got_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
          q_j, k_j, v_j, ld_j, beta_j
      )
      # Pallas KDA rounds matmul operands to bf16 internally even in state_f32 mode, matching TPU precision.
      np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=2e-2, atol=2e-2)
      for g_got, g_ref in zip(got_grads, ref_grads):
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=3e-2, atol=3e-2)

  def test_olmoe3_kda_layer_branched_cp1_cp2_and_2d_ulysses_cp4_parity(self):
    seq_len, chunk_size, pad_tokens = 128, 64, 256
    emb_dim, heads, dk, dv = 64, 2, 128, 256
    doc_np = np.zeros((2, seq_len), dtype=np.int32)
    sub_np = np.zeros((2, seq_len), dtype=np.int32)
    # Row 0: prefix [0:35] + branch 1 [35:75] + branch 2 [75:110] + unbranched [110:128]
    doc_np[0, :110] = 1
    sub_np[0, :35] = 10000
    sub_np[0, 35:75] = 1
    sub_np[0, 75:110] = 2
    doc_np[0, 110:] = 2
    # Row 1: unbranched [0:20] + prefix [20:50] + branch 1 [50:90] + branch 2 [90:128]
    doc_np[1, :20] = 1
    doc_np[1, 20:] = 2
    sub_np[1, 20:50] = 10000
    sub_np[1, 50:90] = 1
    sub_np[1, 90:] = 2

    plan = mm.build_kda_branch_plan_np(doc_np, sub_np, chunk_size=chunk_size, pad_tokens=pad_tokens, conv_size=4)
    meta_j = {k: jnp.asarray(v) for k, v in plan.items()}
    seg_j = jnp.asarray(doc_np)

    k1, k2 = jax.random.split(jax.random.PRNGKey(503), 2)
    x_j = jax.random.normal(k1, (2, seq_len, emb_dim), dtype=jnp.float32) * 0.3
    do_j = jax.random.normal(k2, (2, seq_len, emb_dim), dtype=jnp.float32) * 0.3

    def _make_cfg(cp_axis_name):
      return types.SimpleNamespace(
          emb_dim=emb_dim,
          gdn_num_value_heads=heads,
          gdn_key_head_dim=dk,
          gdn_value_head_dim=dv,
          gdn_conv_kernel_dim=4,
          gdn_chunk_size=chunk_size,
          gdn_state_dtype="float32",
          dtype=jnp.float32,
          weight_dtype=jnp.float32,
          shard_mode=ShardMode.AUTO,
          debug_sharding=False,
          cast_params_to_compute_dtype=False,
          matmul_precision="default",
          normalization_layer_epsilon=1e-6,
          olmo_init_method="default",
          olmo_norm_scale_init="ones",
          kda_fused_input_proj=True,
          kda_fused_proj_reduce_scatter=False,
          kda_conv_in_compute_dtype=False,
          kda_allow_neg_eigval=True,
          kda_flat_head_layout=True,
          use_tokamax_kda=False,
          kda_chunked_impl="subblock",
          kda_pallas_fused=True,
          kda_fused_token_major=True,
          kda_outer_block=16,
          kda_inverse_precision="highest",
          kda_fused_state_stride=0,
          kda_fused_residuals="all",
          remat_policy="full",
          kda_fused="remat",
          context_sharding=cp_axis_name,
          logical_axis_rules=(("activation_batch", "data"), ("activation_length", cp_axis_name)),
      )

    devs = jax.devices()
    mesh_cp1 = Mesh(np.array(devs[:1]).reshape((1, 1)), ("data", "context"))
    mesh_cp2 = Mesh(np.array(devs[:4]).reshape((2, 2)), ("data", "context"))
    mesh_cp4 = Mesh(np.array(devs[:4]).reshape((1, 4)), ("data", "context"))

    layer_cp1 = olmoe3.OLMoE3KimiDeltaAttention(_make_cfg("context"), mesh_cp1, rngs=nnx.Rngs(params=42))
    state_cp1 = nnx.state(layer_cp1)

    def _run_layer(layer, x_in):
      def _loss(m, x_arg):
        y = m(x_arg, seg_j, olmo_v8_meta=meta_j)
        return jnp.sum(y * do_j), y

      (_, out), (g_state, g_x) = nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(layer, x_in)
      return np.asarray(out), np.asarray(g_x), np.asarray(g_state["q_conv"].value)

    out_cp1, gx_cp1, gconv_cp1 = _run_layer(layer_cp1, x_j)

    # CP=2 (1D head Ulysses: h_loc=1, dv_loc=256) and CP=4 (2D head x value Ulysses: h_loc=1, dv_loc=128, v_splits=2)
    for name, mesh in (("cp2_1d", mesh_cp2), ("cp4_2d_ulysses", mesh_cp4)):
      layer_cp = olmoe3.OLMoE3KimiDeltaAttention(_make_cfg("context"), mesh, rngs=nnx.Rngs(params=42))
      nnx.update(layer_cp, state_cp1)
      out_cp, gx_cp, gconv_cp = _run_layer(layer_cp, x_j)
      np.testing.assert_allclose(out_cp, out_cp1, rtol=1e-4, atol=1e-4, err_msg=f"fwd mismatch for {name}")
      np.testing.assert_allclose(gx_cp, gx_cp1, rtol=1e-4, atol=1e-4, err_msg=f"dx mismatch for {name}")
      np.testing.assert_allclose(gconv_cp, gconv_cp1, rtol=1e-4, atol=1e-4, err_msg=f"dconv mismatch for {name}")

  def test_kda_branch_plan_loader_npz_and_trained_rows_roundtrip(self):
    seq_len, chunk_size, pad_tokens = 128, 64, 256
    doc_np = np.zeros((2, seq_len), dtype=np.int64)
    sub_np = np.zeros((2, seq_len), dtype=np.int64)
    doc_np[0, :100] = 0
    sub_np[0, :30] = 10000
    sub_np[0, 30:65] = 1
    sub_np[0, 65:100] = 2
    doc_np[0, 100:] = -1
    doc_np[1, :] = 0
    batch = {
        "input_ids": np.arange(2 * seq_len, dtype=np.int64).reshape(2, seq_len) % 1000,
        "labels": np.arange(2 * seq_len, dtype=np.int64).reshape(2, seq_len) % 1000,
        "example_ids": doc_np,
        "subsegment_ids": sub_np,
        "router_token_mask": (doc_np >= 0),
    }
    mt = mm.olmo_core_batch_to_maxtext_batch(
        batch,
        max_target_length=seq_len,
        max_crops_per_seq=1,
        max_pooled_patches_per_seq=2,
        n_patches_per_crop=4,
        patch_dim=4,
        include_v8_masking=True,
        kda_chunk_size=chunk_size,
        kda_branch_pad_tokens=pad_tokens,
        kda_conv_size=4,
    )
    for k in mm._KDA_BRANCH_KEYS:  # pylint: disable=protected-access
      self.assertIn(k, mt)
    with tempfile.TemporaryDirectory() as tmpdir:
      npz_path = os.path.join(tmpdir, "batch_00000.npz")
      mm.save_maxtext_batch_npz(npz_path, mt)
      loaded = mm.load_maxtext_batch_npz(
          npz_path,
          max_crops_per_seq=1,
          max_pooled_patches_per_seq=2,
          include_v8_masking=True,
          kda_chunk_size=chunk_size,
          kda_branch_pad_tokens=pad_tokens,
          kda_conv_size=4,
      )
      for k in mm._KDA_BRANCH_KEYS:  # pylint: disable=protected-access
        np.testing.assert_array_equal(loaded[k], mt[k])
    tr = mm._TrainedRowsHostLoader(iter([mt]), take=[0, -1])  # pylint: disable=protected-access
    out_tr = next(tr)
    np.testing.assert_array_equal(out_tr["kda_conv_prev_idx"][1], np.full((seq_len, 3), seq_len, dtype=np.int32))
    np.testing.assert_array_equal(out_tr["kda_gather_idx"][1], np.full((seq_len + pad_tokens,), seq_len, dtype=np.int32))
    np.testing.assert_array_equal(out_tr["kda_branch_ops"][1], np.zeros(((seq_len + pad_tokens) // chunk_size,), dtype=np.int32))

  def test_v8_midtrain_256k_yaml_parses_with_exact_defaults(self):
    from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel

    cfg_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "src", "maxtext", "configs", "olmo", "olmo35_small_v8_midtrain_256k.yml"
    )
    cfg = pyconfig.initialize(
        [
            "",
            cfg_path,
            "run_name=v8_cfg_check",
            "hardware=cpu",
            "skip_jax_distributed_system=true",
            "ici_data_parallelism=1",
            "ici_context_parallelism=1",
            "ici_expert_parallelism=4",
            "ici_fsdp_parallelism=1",
            "per_device_batch_size=1.0",
            "dataset_type=synthetic",
        ]
    )
    self.assertTrue(cfg.olmo_connector_pre_norm)
    self.assertTrue(cfg.olmo_splice_before_embedding_norm)
    self.assertTrue(cfg.olmo_v8_multimodal_masking)
    self.assertTrue(cfg.olmo_skip_nonfinite_only)
    self.assertTrue(cfg.emo_resample_per_step)
    self.assertTrue(cfg.emo_causal_pool)
    self.assertEqual(cfg.olmo_splash_bidir_offset, 6144)
    self.assertEqual(cfg.olmo_kda_branch_pad_tokens, 65536)
    self.assertAlmostEqual(cfg.learning_rate, 1.3e-4, places=9)
    self.assertAlmostEqual(cfg.olmo_vision_lr_scale, 4.4e-5 / 1.3e-4, places=6)
    self.assertAlmostEqual(cfg.olmo_connector_lr_scale, 1.0, places=6)
    self.assertAlmostEqual(cfg.olmo_connector_weight_decay, 0.01, places=6)
    self.assertFalse(cfg.use_tokamax_splash)
    self.assertFalse(cfg.use_jax_splash)

  def test_placeholder_iterator_matches_v8_shaped_batch(self):
    from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
    from maxtext.input_pipeline.synthetic_data_processing import PlaceHolderDataIterator  # pylint: disable=import-outside-toplevel
    from maxtext.utils import maxtext_utils, sharding  # pylint: disable=import-outside-toplevel

    cfg_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "src", "maxtext", "configs", "olmo", "olmo35_small_v8_midtrain_256k.yml"
    )
    cfg = pyconfig.initialize(
        [
            "",
            cfg_path,
            "run_name=v8_placeholder_check",
            "hardware=cpu",
            "skip_jax_distributed_system=true",
            "ici_data_parallelism=1",
            "ici_context_parallelism=1",
            "ici_expert_parallelism=4",
            "ici_fsdp_parallelism=1",
            "per_device_batch_size=1.0",
            "max_target_length=256",
            "olmo_max_crops_per_seq=4",
            "olmo_max_pooled_patches_per_seq=64",
            "olmo_kda_branch_pad_tokens=128",
            "dataset_type=olmo_mm",
        ]
    )
    mesh = jax.sharding.Mesh(maxtext_utils.create_device_mesh(cfg), cfg.mesh_axes)
    data_sharding = sharding.get_input_data_sharding(cfg, mesh)
    shaped = maxtext_utils.get_shaped_batch(cfg, data_sharding)
    ph = next(PlaceHolderDataIterator.get_place_holder_synthetic_data(cfg))
    self.assertEqual(set(ph.keys()), set(shaped.keys()))
    self.assertEqual(set(ph.keys()), set(data_sharding.keys()))
    for k, spec in shaped.items():
      self.assertEqual(tuple(ph[k].shape), tuple(spec.shape), f"shape mismatch for {k}")
      self.assertEqual(jnp.dtype(ph[k].dtype), jnp.dtype(spec.dtype), f"dtype mismatch for {k}")

  def test_cp_ring_gather_exact_fwd_and_bwd_parity(self):
    rng = np.random.default_rng(2026)
    for mesh_shape, mesh_axes, batch_axes in [
        ((4,), ("context",), None),
        ((2, 2), ("data", "context"), "data"),
    ]:
      mesh = Mesh(np.array(jax.devices()[:4]).reshape(mesh_shape), mesh_axes)
      bsz, n_total, n_pooled, pool_size, dim = 2, 32, 16, 4, 12
      feats_np = rng.normal(size=(bsz, n_total, dim)).astype(np.float32)
      # Arbitrary cross-rank indices, deliberate duplicates across ranks, partial -1 groups, and all-(-1) rows.
      idx_np = rng.integers(-6, n_total, size=(bsz, n_pooled, pool_size), dtype=np.int32)
      idx_np[idx_np < 0] = -1
      idx_np[:, 0, :] = [0, n_total - 1, 0, n_total // 2]  # cross-rank + duplicate index 0
      idx_np[:, -1, :] = -1  # all-(-1) padding row
      grad_out_np = rng.normal(size=(bsz, n_pooled, pool_size, dim)).astype(np.float32)

      def ref_loss(f):
        valid = jnp.asarray(idx_np) >= 0
        safe = jnp.clip(jnp.asarray(idx_np), 0, n_total - 1)
        tp = jnp.take_along_axis(f, safe.reshape(bsz, -1, 1), axis=1).reshape(bsz, n_pooled, pool_size, dim)
        tp = jnp.where(valid[..., None], tp, 0.0)
        return jnp.sum(tp * jnp.asarray(grad_out_np))

      def ring_loss(f, idx):
        tp = olmoe3_vision._cp_ring_gather(  # pylint: disable=protected-access
            f, idx, mesh=mesh, cp_axis="context", batch_axes=batch_axes
        )
        return jnp.sum(tp * jnp.asarray(grad_out_np))

      f_sharded = jax.device_put(
          jnp.asarray(feats_np), jax.sharding.NamedSharding(mesh, P(batch_axes, "context", None))
      )
      idx_sharded = jax.device_put(
          jnp.asarray(idx_np), jax.sharding.NamedSharding(mesh, P(batch_axes, "context", None))
      )

      @jax.jit
      def run_ring(f, idx):
        tp = olmoe3_vision._cp_ring_gather(  # pylint: disable=protected-access
            f, idx, mesh=mesh, cp_axis="context", batch_axes=batch_axes
        )
        loss, g_f = jax.value_and_grad(ring_loss, argnums=0)(f, idx)
        return tp, loss, g_f

      valid_np = idx_np >= 0
      safe_np = np.clip(idx_np, 0, n_total - 1)
      ref_tp = np.take_along_axis(
          feats_np, safe_np.reshape(bsz, -1, 1), axis=1
      ).reshape(bsz, n_pooled, pool_size, dim)
      ref_tp = np.where(valid_np[..., None], ref_tp, 0.0)
      ref_l, ref_gf = jax.value_and_grad(ref_loss)(jnp.asarray(feats_np))

      ring_tp, ring_l, ring_gf = run_ring(f_sharded, idx_sharded)
      np.testing.assert_allclose(np.asarray(ring_tp), ref_tp, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(np.asarray(ring_l), np.asarray(ref_l), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.asarray(ring_gf), np.asarray(ref_gf), rtol=1e-5, atol=1e-5)

  def test_vision_encoder_cp_ring_gather_matches_allgather_with_remat(self):
    from maxtext.common.common_types import VisionEncoderBlockType  # pylint: disable=import-outside-toplevel
    from maxtext.layers import encoders  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(77)
    for mesh_shape, mesh_axes, logical_rules in [
        ((4,), ("context",), (("activation_batch", None),)),
        ((2, 2), ("data", "context"), (("activation_batch", "data"),)),
    ]:
      mesh = Mesh(np.array(jax.devices()[:4]).reshape(mesh_shape), mesh_axes)
      bsz, n_crops, patch_size, img_size, vit_dim, emb_dim = 2, 8, 2, 4, 16, 20
      n_patches = (img_size // patch_size) ** 2  # 4 patches per crop -> 32 total patches
      patch_dim = 3 * patch_size * patch_size  # 12
      n_pooled = 16

      def _make_cfg(ring_gather: bool):
        return types.SimpleNamespace(
            vision_encoder_block=VisionEncoderBlockType.OLMO35,
            vision_projector_type="default",
            freeze_vision_encoder_params=False,
            patch_size_for_vit=patch_size,
            image_size_for_vit=img_size,
            hidden_size_for_vit=vit_dim,
            intermediate_size_for_vit=24,
            num_attention_heads_for_vit=4,
            num_hidden_layers_for_vit=2,
            normalization_layer_epsilon=1e-6,
            olmo_vit_feature_layers=(1, 0),
            olmo_vit_remat_blocks=True,
            olmo_vit_crop_chunk_size=1,
            olmo_vit_cp_shard_crops=True,
            olmo_vit_cp_ring_gather=ring_gather,
            olmo_connector_mlp_hidden_size=24,
            olmo_connector_pool_size=4,
            olmo_connector_pre_norm=True,
            olmo_max_pooled_patches_per_seq=n_pooled,
            context_sharding="context",
            emb_dim=emb_dim,
            dtype_mm=jnp.float32,
            weight_dtype=jnp.float32,
            matmul_precision="highest",
            shard_mode=ShardMode.AUTO,
            logical_axis_rules=logical_rules,
        )

      ve_ref = encoders.VisionEncoder(_make_cfg(False), mesh, rngs=nnx.Rngs(99))
      ve_ring = encoders.VisionEncoder(_make_cfg(True), mesh, rngs=nnx.Rngs(99))
      # Give non-unit pre-norm scales to verify their gradients too.
      for ve in (ve_ref, ve_ring):
        conn = getattr(ve, ve.projector_name)
        conn.input_norm.scale[...] = jnp.linspace(0.7, 1.3, 2 * vit_dim, dtype=jnp.float32)
        conn.projector_input_norm.scale[...] = jnp.linspace(0.6, 1.4, vit_dim, dtype=jnp.float32)

      imgs_np = rng.normal(size=(bsz, n_crops, n_patches, patch_dim)).astype(np.float32)
      idx_np = rng.integers(-4, n_crops * n_patches, size=(bsz, n_pooled, 4), dtype=np.int32)
      idx_np[idx_np < 0] = -1
      idx_np[:, -2:, :] = -1
      grad_out_np = rng.normal(size=(bsz, n_pooled, emb_dim)).astype(np.float32)

      def _run(ve):
        gd, params, rest = nnx.split(ve, nnx.Param, ...)

        @jax.jit
        def _step(p, r, imgs, masks):
          def _loss_fn(p_in, x):
            mod = nnx.merge(gd, p_in, r)
            out, _ = mod(x, input_masks=masks, deterministic=True)
            return jnp.sum(out * jnp.asarray(grad_out_np)), out

          (loss, out), (g_p, g_x) = jax.value_and_grad(_loss_fn, argnums=(0, 1), has_aux=True)(p, imgs)
          return out, loss, g_p, g_x

        return _step(params, rest, jnp.asarray(imgs_np), jnp.asarray(idx_np))

      out_ref, loss_ref, gs_ref, gx_ref = _run(ve_ref)
      out_ring, loss_ring, gs_ring, gx_ring = _run(ve_ring)

      np.testing.assert_allclose(np.asarray(out_ring), np.asarray(out_ref), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.asarray(loss_ring), np.asarray(loss_ref), rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(np.asarray(gx_ring), np.asarray(gx_ref), rtol=1e-5, atol=1e-5)
      ref_leaves = jax.tree.leaves(gs_ref)
      ring_leaves = jax.tree.leaves(gs_ring)
      self.assertEqual(len(ring_leaves), len(ref_leaves))
      for a, b in zip(ring_leaves, ref_leaves):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
  unittest.main()
