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

"""Unit parity tests for OLMo-3.5 v8 TPU performance kernels & FA-local CP load balance."""

import functools
import unittest

import jax
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sam
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask_info as sami
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.input_pipeline import olmo_mm_data_processing as mm
from maxtext.kernels.attention import splash_attention_kernel as msk
from maxtext.kernels.kda import branch_gather as bg
from maxtext.layers.attention_op import MirrorSwapCausalMask, _mirror_swap_second_half
from maxtext.models import olmoe3


class Olmo35V8PerfParityTest(unittest.TestCase):

  def _make_branched_plan(self, seq_len=2048, pad_tokens=1024, chunk_size=128):
    doc = np.ones((2, seq_len), dtype=np.int32)
    doc[0, 1700:] = 2
    doc[1, :100] = 1
    doc[1, 100:] = 2
    sub = np.zeros((2, seq_len), dtype=np.int32)
    sub[0, :300] = 10000
    sub[0, 300:950] = 1
    sub[0, 950:1700] = 2
    sub[1, 100:500] = 10000
    sub[1, 500:1200] = 1
    sub[1, 1200:] = 2
    return mm.build_kda_branch_plan_np(doc, sub, chunk_size=chunk_size, pad_tokens=pad_tokens, conv_size=4)

  def test_sparse_branched_conv_exact_fwd_and_bwd_parity(self):
    plan = self._make_branched_plan(seq_len=512, pad_tokens=256, chunk_size=128)
    rng = np.random.default_rng(11)
    x = jnp.asarray(rng.normal(size=(2, 512, 64)).astype(np.float32) * 0.3)
    w = jnp.asarray(rng.normal(size=(64, 4)).astype(np.float32) * 0.3)
    do = jnp.asarray(rng.normal(size=(2, 512, 64)).astype(np.float32) * 0.3)

    def ref_loss(x_in, w_in):
      y = olmoe3.branched_causal_depthwise_conv(x_in, w_in, jnp.asarray(plan["kda_conv_prev_idx"]))
      return jnp.sum(y * do), y

    def fast_loss(x_in, w_in):
      y = olmoe3.sparse_branched_causal_depthwise_conv(
          x_in,
          w_in,
          jnp.asarray(plan["kda_conv_linear_mask"]),
          jnp.asarray(plan["kda_conv_jump_dst"]),
          jnp.asarray(plan["kda_conv_jump_src"]),
          jnp.asarray(plan["kda_conv_jump_tap"]),
      )
      return jnp.sum(y * do), y

    (_, y_ref), (dx_ref, dw_ref) = jax.value_and_grad(ref_loss, argnums=(0, 1), has_aux=True)(x, w)
    (_, y_fast), (dx_fast, dw_fast) = jax.value_and_grad(fast_loss, argnums=(0, 1), has_aux=True)(x, w)
    np.testing.assert_allclose(np.asarray(y_fast), np.asarray(y_ref), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(dx_fast), np.asarray(dx_ref), atol=2e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(dw_fast), np.asarray(dw_ref), atol=2e-5, rtol=1e-5)

  def test_kda_pallas_gather4_scatter_and_1d_beta_zero_diff(self):
    t_len, pad = 2048, 1024
    t_kda = t_len + pad
    plan = self._make_branched_plan(seq_len=t_len, pad_tokens=pad, chunk_size=128)
    ss = jnp.asarray(plan["kda_chunk_src_start"])
    vl = jnp.asarray(plan["kda_chunk_valid_len"])
    gi = jnp.asarray(plan["kda_gather_idx"])
    si = jnp.asarray(plan["kda_scatter_idx"])

    rng = np.random.default_rng(19)
    q = jnp.asarray(rng.normal(size=(2, t_len, 256)).astype(np.float32))
    k = jnp.asarray(rng.normal(size=(2, t_len, 256)).astype(np.float32))
    v = jnp.asarray(rng.normal(size=(2, t_len, 128)).astype(np.float32))
    ld = jnp.asarray(rng.normal(size=(2, t_len, 256)).astype(np.float32))
    beta = jnp.asarray(rng.normal(size=(2, t_len, 1)).astype(np.float32))
    out_k = jnp.asarray(rng.normal(size=(2, t_kda, 128)).astype(np.float32)).astype(jnp.bfloat16)

    wq = jnp.asarray(rng.normal(size=(2, t_kda, 256)).astype(np.float32))
    wk = jnp.asarray(rng.normal(size=(2, t_kda, 256)).astype(np.float32))
    wv = jnp.asarray(rng.normal(size=(2, t_kda, 128)).astype(np.float32))
    wld = jnp.asarray(rng.normal(size=(2, t_kda, 256)).astype(np.float32))
    wb = jnp.asarray(rng.normal(size=(2, t_kda, 1)).astype(np.float32))
    wo = jnp.asarray(rng.normal(size=(2, t_len, 128)).astype(np.float32)).astype(jnp.bfloat16)

    def loss4(q_, k_, v_, ld_, interpret):
      qk, kk, vk, ldk = bg.kda_branch_gather_4(q_, k_, v_, ld_, ss, vl, gi, si, interpret=interpret)
      return jnp.sum(qk * wq) + jnp.sum(kk * wk) + jnp.sum(vk * wv) + jnp.sum(ldk * wld), (qk, kk, vk, ldk)

    (_, o_p), g_p = jax.value_and_grad(loss4, argnums=(0, 1, 2, 3), has_aux=True)(q, k, v, ld, True)
    (_, o_r), g_r = jax.value_and_grad(loss4, argnums=(0, 1, 2, 3), has_aux=True)(q, k, v, ld, False)
    for a, b in zip(o_p, o_r):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for a, b in zip(g_p, g_r):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def loss_s(y_, interpret):
      o = bg.kda_branch_scatter(y_, ss, vl, gi, si, t_len, interpret=interpret)
      return jnp.sum(o.astype(jnp.float32) * wo.astype(jnp.float32)), o

    (_, os_p), gs_p = jax.value_and_grad(loss_s, argnums=0, has_aux=True)(out_k, True)
    (_, os_r), gs_r = jax.value_and_grad(loss_s, argnums=0, has_aux=True)(out_k, False)
    np.testing.assert_array_equal(np.asarray(os_p), np.asarray(os_r))
    np.testing.assert_array_equal(np.asarray(gs_p), np.asarray(gs_r))

    def loss_1d(b_, interpret):
      bk = bg.kda_branch_gather_1d(b_, ss, vl, gi, si, interpret=interpret)
      return jnp.sum(bk * wb), bk

    (_, ob_p), gb_p = jax.value_and_grad(loss_1d, argnums=0, has_aux=True)(beta, True)
    (_, ob_r), gb_r = jax.value_and_grad(loss_1d, argnums=0, has_aux=True)(beta, False)
    np.testing.assert_array_equal(np.asarray(ob_p), np.asarray(ob_r))
    np.testing.assert_array_equal(np.asarray(gb_p), np.asarray(gb_r))

  def test_mirror_swap_v8_splash_cp4_exact_parity_and_balance(self):
    if len(jax.devices()) < 4:
      self.skipTest("Requires >= 4 JAX devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    t_len, cp, heads, dim, bq, bkv, offset = 1024, 4, 2, 128, 128, 128, 192
    mesh = Mesh(np.array(jax.devices()[:cp]), ("context",))
    rng = np.random.default_rng(42)

    seg = np.ones((1, t_len), dtype=np.int32)
    seg[0, 600:] = 2
    img = np.zeros((1, t_len), dtype=np.int32)
    img[0, 200:340] = 1
    img[0, 480:590] = 2
    img[0, 700:860] = 3
    sub = np.zeros((1, t_len), dtype=np.int32)
    sub[0, :400] = 10000
    sub[0, 400:500] = 1
    sub[0, 500:600] = 2

    q_np = rng.normal(size=(1, heads, t_len, dim)).astype(np.float32) * 0.2
    k_np = rng.normal(size=(1, heads, t_len, dim)).astype(np.float32) * 0.2
    v_np = rng.normal(size=(1, heads, t_len, dim)).astype(np.float32) * 0.2
    do_np = rng.normal(size=(1, heads, t_len, dim)).astype(np.float32) * 0.2

    m_orig = sam.MultiHeadMask((sam.CausalMask((t_len, t_len), offset=offset),) * heads)
    m_swap = sam.MultiHeadMask((MirrorSwapCausalMask((t_len, t_len), offset=offset, cp_size=cp),) * heads)
    mi_orig, _ = sami.process_mask(m_orig, (bq, bkv), q_seq_shards=cp)
    mi_swap, _ = sami.process_mask(m_swap, (bq, bkv), q_seq_shards=cp)
    nz_orig = (mi_orig.block_mask != 0).reshape(cp, -1).sum(axis=-1)
    nz_swap = (mi_swap.block_mask != 0).reshape(cp, -1).sum(axis=-1)
    self.assertLess(float(nz_swap.max() / nz_swap.mean()), float(nz_orig.max() / nz_orig.mean()))
    self.assertLessEqual(float(nz_swap.max() / nz_swap.mean()), 1.10)

    bs = msk.BlockSizes(
        block_q=bq,
        block_kv=bkv,
        block_kv_compute=bkv,
        block_q_dkv=bq,
        block_kv_dkv=bkv,
        block_kv_dkv_compute=bkv,
        block_q_dq=bq,
        block_kv_dq=bkv,
    )
    k_orig = msk.make_splash_mha(m_orig, head_shards=1, q_seq_shards=cp, block_sizes=bs, interpret=True)
    k_swap = msk.make_splash_mha(m_swap, head_shards=1, q_seq_shards=cp, block_sizes=bs, interpret=True)
    ns_k = NamedSharding(mesh, P(None, "context"))
    spec_orig = k_orig.manual_sharding_spec(ns_k)
    spec_swap = k_swap.manual_sharding_spec(ns_k)

    def _run(kernel, kspec, do_swap):
      @functools.partial(
          jax.shard_map,
          mesh=mesh,
          in_specs=(
              P(None, None, "context", None),
              P(),
              P(),
              P(None, "context"),
              P(),
              P(None, "context"),
              P(),
              P(None, "context"),
              P(),
              kspec,
          ),
          out_specs=P(None, None, "context", None),
          check_vma=False,
      )
      def _fn(q, k, v, sq, skv, iq, ikv, bq_, bkv_, kern):
        if do_swap:
          q = _mirror_swap_second_half(q, 2, cp, "context")
          sq = _mirror_swap_second_half(sq, 1, cp, "context")
          iq = _mirror_swap_second_half(iq, 1, cp, "context")
          bq_ = _mirror_swap_second_half(bq_, 1, cp, "context")
        out = jax.vmap(kern, in_axes=(0, 0, 0, 0, 0))(q, k, v, msk.SegmentIds(sq, skv), msk.V8MaskIds(iq, ikv, bq_, bkv_))
        if do_swap:
          out = _mirror_swap_second_half(out, 2, cp, "context")
        return out

      q_j = jax.device_put(q_np, NamedSharding(mesh, P(None, None, "context", None)))
      k_j = jax.device_put(k_np, NamedSharding(mesh, P()))
      v_j = jax.device_put(v_np, NamedSharding(mesh, P()))
      sq_j = jax.device_put(seg, NamedSharding(mesh, P(None, "context")))
      skv_j = jax.device_put(seg, NamedSharding(mesh, P()))
      iq_j = jax.device_put(img, NamedSharding(mesh, P(None, "context")))
      ikv_j = jax.device_put(img, NamedSharding(mesh, P()))
      bq_j = jax.device_put(sub, NamedSharding(mesh, P(None, "context")))
      bkv_j = jax.device_put(sub, NamedSharding(mesh, P()))
      do_j = jax.device_put(do_np, NamedSharding(mesh, P(None, None, "context", None)))

      def _loss(q, k, v):
        o = _fn(q, k, v, sq_j, skv_j, iq_j, ikv_j, bq_j, bkv_j, kernel)
        return jnp.sum(o * do_j), o

      (_, out), (dq, dk, dv) = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(q_j, k_j, v_j)
      return np.asarray(out), np.asarray(dq), np.asarray(dk), np.asarray(dv)

    o1, dq1, dk1, dv1 = _run(k_orig, spec_orig, False)
    o2, dq2, dk2, dv2 = _run(k_swap, spec_swap, True)
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(dq1, dq2)
    np.testing.assert_allclose(dk1, dk2, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(dv1, dv2, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
  unittest.main()
