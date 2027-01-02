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

"""Unit tests for 2-core TPU v4 MegaCore Splash Attention backward kernels (dq & dkv)."""

import base64
import functools
import json
import re
import unittest

import jax
from jax import export
from jax._src.interpreters import mlir as jmlir
from jax._src.lib.mlir import ir
from jax.experimental.mosaic.dialects import tpu as tpu_dialect
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as jax_splash_kernel
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sam
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask_info as sami
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh, Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from maxtext.kernels.attention import splash_attention_kernel as msk
from maxtext.layers.attention_op import MirrorSwapCausalMask, _mirror_swap_second_half


def _extract_mosaic_kernels(mlir_str: str) -> dict[str, dict]:
  """Decodes all Mosaic tpu_custom_call modules embedded in an exported TPU StableHLO module."""
  ctx = jmlir.make_ir_context()
  tpu_dialect.register_dialect(ctx)
  ctx.allow_unregistered_dialects = True

  bpe = {"bf16": 2, "f32": 4, "i32": 4, "i16": 2, "i8": 1}
  kernels = {}
  for m in re.finditer(r'backend_config = "([^"]+)"', mlir_str):
    raw = re.sub(r"\\([0-9A-Fa-f]{2})", lambda x: chr(int(x.group(1), 16)), m.group(1))
    cfg = json.loads(raw)
    body = base64.b64decode(cfg["custom_call_config"]["body"])
    mod = ir.Module.parse(body, context=ctx)
    s = str(mod)
    for line in s.splitlines():
      if "dimension_semantics" not in line:
        continue
      sym = re.search(r'sym_name = "([^"]+)"', line).group(1)
      ds_raw = re.search(r"dimension_semantics = \[([^\]]+)\]", line).group(1)
      ib_raw = re.search(r"iteration_bounds = array<i64: ([^>]+)>", line).group(1)
      sc = int(re.search(r"scratch_operands = (\d+)", line).group(1))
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
      wp = re.search(r"window_params = \[([^\]]+)\]", line)
      sync_count = wp.group(1).count("synchronous") if wp else -1

      phase = None
      for cand in ("_fwd_", "_dkv_", "_dq_"):
        if cand in sym:
          phase = cand.strip("_")
          break
      assert phase is not None, f"Unexpected splash kernel symbol: {sym}"
      kernels[phase] = {
          "sym_name": sym,
          "dimension_semantics": [x.split("<")[1].rstrip(">") for x in ds_raw.split(",")],
          "iteration_bounds": tuple(int(x.strip()) for x in ib_raw.split(",")),
          "scratch_operands": sc,
          "io_bytes_1x": io_bytes,
          "scratch_bytes_1x": scratch_bytes,
          "vmem_db_plus_scratch_kib": (2 * io_bytes + scratch_bytes) / 1024.0,
          "synchronous_window_count": sync_count,
      }
  return kernels


def _dense_v8_attention_ref(q, k, v, do, seg, img, sub, mask_value=msk.DEFAULT_MASK_VALUE):
  """Exact float32 dense reference for OLMo-3.5 v8 masked GQA/MHA attention (fwd + bwd)."""
  # q: [B, Hq, T, D], k/v: [B, Hkv, T, D], seg/img/sub: [B, T]
  bsz, hq, t_len, d = q.shape
  hkv = k.shape[1]
  group = hq // hkv

  def _loss(q_, k_, v_):
    q_f = q_.astype(jnp.float32)
    k_f = jnp.repeat(k_.astype(jnp.float32), group, axis=1)
    v_f = jnp.repeat(v_.astype(jnp.float32), group, axis=1)
    logits = jnp.einsum("bhqd,bhkd->bhqk", q_f, k_f)
    q_idx = jnp.arange(t_len)[None, :, None]
    k_idx = jnp.arange(t_len)[None, None, :]
    allow = k_idx <= q_idx
    if img is not None:
      allow = jnp.logical_or(allow, jnp.logical_and(img[:, :, None] > 0, img[:, :, None] == img[:, None, :]))
    if sub is not None:
      allow = jnp.logical_and(allow, sub[:, :, None] <= sub[:, None, :])
    if seg is not None:
      allow = jnp.logical_and(allow, seg[:, :, None] == seg[:, None, :])
    logits = jnp.where(allow[:, None, :, :], logits, mask_value)
    m = jnp.max(logits, axis=-1, keepdims=True)
    p = jnp.exp(logits - m)
    p = p / jnp.sum(p, axis=-1, keepdims=True)
    out = jnp.einsum("bhqk,bhkd->bhqd", p, v_f)
    return jnp.sum(out * do.astype(jnp.float32)), out

  (_, out), (dq, dk, dv) = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(q, k, v)
  return np.asarray(out), np.asarray(dq), np.asarray(dk), np.asarray(dv)


def _slice_mask_info(mi, cp):
  if mi is None:
    return None
  return mi._replace(
      data_next=mi.data_next[:, : mi.data_next.shape[1] // cp, :] if mi.data_next is not None else None,
      mask_next=mi.mask_next[:, : mi.mask_next.shape[1] // cp, :] if mi.mask_next is not None else None,
      block_mask=mi.block_mask[:, : mi.block_mask.shape[1] // cp, :] if mi.block_mask is not None else None,
      q_sequence=mi.q_sequence[: mi.q_sequence.shape[0] // cp] if mi.q_sequence is not None else None,
  )


class SplashBwdMegaCoreTest(unittest.TestCase):

  def test_tpu_v4_mosaic_mlir_olmo_v8_256k_cp32_and_vmem_budget(self):
    """Exact OLMo-3.5 Small v8 256K CP=32 TPU v4 lowering: 2-core parallel fwd/dq/dkv, private VMEM scratch."""
    t_q, t_kv = 8192, 262144
    bq, bkv = 512, 512
    qb, kvb = t_q // bq, t_kv // bkv
    hq, hkv, d = 8, 4, 128

    fwd_mi = sami.MaskInfo(
        data_next=jnp.broadcast_to(jnp.arange(kvb, dtype=jnp.int16)[None, None, :], (1, qb, kvb)),
        mask_next=None,
        block_mask=jnp.full((1, qb, kvb), 2, dtype=jnp.int8),
        partial_mask_blocks=None,
        q_sequence=jnp.arange(t_kv - t_q, t_kv, dtype=jnp.int32),
    )
    dkv_mi = sami.MaskInfo(
        data_next=jnp.broadcast_to(jnp.arange(qb, dtype=jnp.int8)[None, :, None], (1, qb, kvb)),
        mask_next=None,
        block_mask=jnp.full((1, qb, kvb), 2, dtype=jnp.int8),
        partial_mask_blocks=None,
        q_sequence=jnp.arange(t_kv - t_q, t_kv, dtype=jnp.int32),
    )
    bs = msk.BlockSizes(
        block_q=bq,
        block_kv=bkv,
        block_kv_compute=bkv,
        block_q_dkv=bq,
        block_kv_dkv=bkv,
        block_kv_dkv_compute=bkv,
        block_q_dq=bq,
        block_kv_dq=bkv,
        use_fused_bwd_kernel=False,
    )
    mask_fn = sam.CausalMask((t_kv, t_kv), offset=6144).mask_function
    kern = msk.SplashAttentionKernel(
        fwd_mi,
        fwd_mi,
        dkv_mi,
        block_sizes=bs,
        is_mqa=False,
        save_residuals=False,
        mask_value=msk.DEFAULT_MASK_VALUE,
        attn_logits_soft_cap=None,
        residual_checkpoint_name="context",
        mask_function=mask_fn,
        interpret=False,
    )

    def _fn(q, k, v, sq, skv, iq, ikv, subq, subkv, do):
      def _one(q_, k_, v_, sq_, skv_, iq_, ikv_, subq_, subkv_):
        return kern(q_, k_, v_, msk.SegmentIds(sq_, skv_), msk.V8MaskIds(iq_, ikv_, subq_, subkv_))

      def _loss(q_, k_, v_):
        o = jax.vmap(_one)(q_, k_, v_, sq, skv, iq, ikv, subq, subkv)
        return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)), o

      (_, o), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(q, k, v)
      return o, grads

    mesh = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU v4", 2, "tpu"))
    sh = NamedSharding(mesh, P())
    shapes = [
        jax.ShapeDtypeStruct((1, hq, t_q, d), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((1, hkv, t_kv, d), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((1, hkv, t_kv, d), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((1, t_q), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((1, t_kv), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((1, t_q), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((1, t_kv), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((1, t_q), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((1, t_kv), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((1, hq, t_q, d), jnp.bfloat16, sharding=sh),
    ]
    with jax.sharding.use_abstract_mesh(mesh):
      exp = export.export(jax.jit(_fn), platforms=("tpu",))(*shapes)
    kernels = _extract_mosaic_kernels(exp.mlir_module())

    self.assertEqual(set(kernels.keys()), {"fwd", "dq", "dkv"})
    self.assertEqual(kernels["fwd"]["dimension_semantics"], ["parallel", "arbitrary", "arbitrary"])
    self.assertEqual(kernels["fwd"]["iteration_bounds"], (8, 16, 512))
    self.assertEqual(kernels["fwd"]["scratch_operands"], 3)
    self.assertEqual(kernels["fwd"]["synchronous_window_count"], 0)

    self.assertEqual(kernels["dq"]["dimension_semantics"], ["parallel", "arbitrary", "arbitrary"])
    self.assertEqual(kernels["dq"]["iteration_bounds"], (8, 16, 512))
    self.assertEqual(kernels["dq"]["scratch_operands"], 1)
    self.assertEqual(kernels["dq"]["synchronous_window_count"], 0)

    self.assertEqual(kernels["dkv"]["dimension_semantics"], ["parallel", "arbitrary", "arbitrary", "arbitrary"])
    self.assertEqual(kernels["dkv"]["iteration_bounds"], (4, 512, 2, 16))
    self.assertEqual(kernels["dkv"]["scratch_operands"], 2)
    self.assertEqual(kernels["dkv"]["synchronous_window_count"], 0)

    # All three kernels must stay comfortably under the 16,384 KiB TPU v4 scoped VMEM budget.
    for phase, info in kernels.items():
      self.assertLess(info["vmem_db_plus_scratch_kib"], 8192.0, f"{phase} VMEM too high: {info}")

  def test_tpu_v4_mosaic_mlir_variants_mqa_gqa_mha_fused_and_per_head(self):
    """Verifies TPU v4 Mosaic lowering across MQA, GQA (Hkv=1/3/4), MHA, fused bwd, per-head masks, and SEQ_MINOR."""
    mesh = AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU v4", 2, "tpu"))
    sh = NamedSharding(mesh, P())

    cases = [
        # (name, hq, hkv, is_mqa, use_fused, bkv_comp, per_head_mask, seq_minor, soft_cap, b_vmap, exp_dkv_sem0, exp_dkv_sc)
        ("gqa_fused_split", 8, 4, False, True, 256, False, False, None, 1, "parallel", 3),
        ("gqa_fused_same", 8, 4, False, True, 512, False, False, None, 1, "parallel", 2),
        ("mha_unfused", 4, 4, False, False, 256, False, False, None, 1, "parallel", 2),
        ("mqa_unfused", 8, 1, True, False, 256, False, False, None, 1, "arbitrary", 2),
        ("gqa_hkv1", 4, 1, False, False, 256, False, False, None, 1, "arbitrary", 2),
        ("gqa_odd_hkv3", 6, 3, False, False, 256, False, False, None, 1, "parallel", 2),
        ("gqa_b2_vmap", 8, 4, False, False, 256, False, False, None, 2, "parallel", 2),
        ("per_head_partial", 8, 4, False, False, 128, True, False, None, 1, "parallel", 2),
        ("seq_minor_softcap", 8, 4, False, False, 256, False, True, 30.0, 1, "parallel", 2),
    ]
    for (
        name,
        hq,
        hkv,
        is_mqa,
        use_fused,
        bkv_comp,
        per_head_mask,
        seq_minor,
        soft_cap,
        b_vmap,
        exp_dkv_sem0,
        exp_dkv_sc,
    ) in cases:
      with self.subTest(name=name):
        t_kv = 1024 if bkv_comp <= 256 else 2048
        cp = 1 if per_head_mask else 2
        t_q = t_kv // cp
        bq = bkv = 128 if per_head_mask else (512 if bkv_comp == 512 or use_fused else 256)
        layout = msk.QKVLayout.SEQ_MINOR if seq_minor else msk.QKVLayout.HEAD_DIM_MINOR
        bs = msk.BlockSizes(
            block_q=bq,
            block_kv=bkv,
            block_kv_compute=bkv_comp,
            block_q_dkv=bq,
            block_kv_dkv=bkv,
            block_kv_dkv_compute=bkv_comp,
            block_q_dq=None if use_fused else bq,
            block_kv_dq=None if use_fused else bkv,
            use_fused_bwd_kernel=use_fused,
            q_layout=layout,
            k_layout=layout,
            v_layout=layout,
        )
        if per_head_mask:
          mask = sam.MultiHeadMask(
              tuple(sam.LocalMask((t_kv, t_kv), window_size=(128 * (h + 1), 0), offset=0) for h in range(hq))
          )
        else:
          mask = sam.MultiHeadMask((sam.CausalMask((t_kv, t_kv), offset=min(256, t_kv - 2)),) * hq)
        maker = msk.make_splash_mqa if is_mqa else msk.make_splash_mha
        kern = maker(mask, head_shards=1, q_seq_shards=cp, block_sizes=bs, attn_logits_soft_cap=soft_cap)
        kern_local = msk.SplashAttentionKernel(
            _slice_mask_info(kern.fwd_mask_info, cp),
            _slice_mask_info(kern.dq_mask_info, cp),
            _slice_mask_info(kern.dkv_mask_info, cp),
            **kern.kwargs,
        )

        def _fn(q, k, v, sq, skv, do, k_lcl=kern_local):
          def _one(q_, k_, v_, sq_, skv_):
            return k_lcl(q_, k_, v_, msk.SegmentIds(sq_, skv_))

          def _loss(q_, k_, v_):
            o = jax.vmap(_one)(q_, k_, v_, sq, skv)
            return jnp.sum(o.astype(jnp.float32) * do.astype(jnp.float32)), o

          (_, o), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(q, k, v)
          return o, grads

        d = 128
        kv_shape = (b_vmap, t_kv, d) if is_mqa else (b_vmap, hkv, t_kv, d)
        shapes = [
            jax.ShapeDtypeStruct((b_vmap, hq, t_q, d), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct(kv_shape, jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct(kv_shape, jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((b_vmap, t_q), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((b_vmap, t_kv), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((b_vmap, hq, t_q, d), jnp.bfloat16, sharding=sh),
        ]
        with jax.sharding.use_abstract_mesh(mesh):
          exp = export.export(jax.jit(_fn), platforms=("tpu",))(*shapes)
        kernels = _extract_mosaic_kernels(exp.mlir_module())

        vmap_prefix = ["parallel"] if b_vmap > 1 else []
        self.assertEqual(kernels["fwd"]["dimension_semantics"], vmap_prefix + ["parallel", "arbitrary", "arbitrary"])
        self.assertEqual(kernels["fwd"]["scratch_operands"], 3)
        self.assertEqual(
            kernels["dkv"]["dimension_semantics"],
            vmap_prefix + [exp_dkv_sem0, "arbitrary", "arbitrary", "arbitrary"],
        )
        self.assertEqual(kernels["dkv"]["scratch_operands"], exp_dkv_sc)
        self.assertEqual(kernels["dkv"]["synchronous_window_count"], 0)
        if not use_fused:
          self.assertEqual(kernels["dq"]["dimension_semantics"], vmap_prefix + ["parallel", "arbitrary", "arbitrary"])
          self.assertEqual(kernels["dq"]["scratch_operands"], 1)
          self.assertEqual(kernels["dq"]["synchronous_window_count"], 0)

  def test_parity_vs_reference_and_unmodified_jax_splash_mqa_gqa_mha(self):
    """Fwd + bwd (dq, dk, dv) parity vs exact reference AND unmodified JAX splash across MQA, GQA, MHA, fused/unfused."""
    t_len, d = 256, 128
    rng = np.random.default_rng(123)

    seg_np = np.ones((t_len,), dtype=np.int32)
    seg_np[150:] = 2
    seg_j = jnp.asarray(seg_np)

    configs = [
        # (name, hq, hkv, is_mqa, use_fused, bkv, bkv_comp)
        ("mqa_unfused", 4, 1, True, False, 128, 128),
        ("mqa_fused_split", 4, 1, True, True, 256, 128),
        ("gqa_8_4_unfused", 8, 4, False, False, 128, 128),
        ("gqa_8_4_fused_split", 8, 4, False, True, 256, 128),
        ("gqa_8_4_fused_same", 8, 4, False, True, 128, 128),
        ("gqa_4_1_unfused", 4, 1, False, False, 128, 128),
        ("gqa_6_3_unfused", 6, 3, False, False, 128, 128),
        ("mha_4_4_unfused", 4, 4, False, False, 128, 128),
        ("mha_4_4_fused", 4, 4, False, True, 128, 128),
    ]
    for name, hq, hkv, is_mqa, use_fused, bkv, bkv_comp in configs:
      with self.subTest(name=name):
        q_j = jnp.asarray(rng.normal(size=(hq, t_len, d)).astype(np.float32) * 0.15)
        kv_shape = (t_len, d) if is_mqa else (hkv, t_len, d)
        k_j = jnp.asarray(rng.normal(size=kv_shape).astype(np.float32) * 0.15)
        v_j = jnp.asarray(rng.normal(size=kv_shape).astype(np.float32) * 0.15)
        do_j = jnp.asarray(rng.normal(size=(hq, t_len, d)).astype(np.float32) * 0.15)

        mask = sam.MultiHeadMask((sam.CausalMask((t_len, t_len)),) * hq)

        bs_new = msk.BlockSizes(
            block_q=128,
            block_kv=bkv,
            block_kv_compute=bkv_comp,
            block_q_dkv=128,
            block_kv_dkv=bkv,
            block_kv_dkv_compute=bkv_comp,
            block_q_dq=None if use_fused else 128,
            block_kv_dq=None if use_fused else bkv,
            use_fused_bwd_kernel=use_fused,
        )
        bs_jax = jax_splash_kernel.BlockSizes(
            block_q=128,
            block_kv=bkv,
            block_kv_compute=bkv_comp,
            block_q_dkv=128,
            block_kv_dkv=bkv,
            block_kv_dkv_compute=bkv_comp,
            block_q_dq=None if use_fused else 128,
            block_kv_dq=None if use_fused else bkv,
            use_fused_bwd_kernel=use_fused,
        )

        maker_new = msk.make_splash_mqa if is_mqa else msk.make_splash_mha
        maker_jax = jax_splash_kernel.make_splash_mqa if is_mqa else jax_splash_kernel.make_splash_mha
        k_new = maker_new(mask, head_shards=1, q_seq_shards=1, block_sizes=bs_new, interpret=True)
        k_jax = maker_jax(mask, head_shards=1, q_seq_shards=1, block_sizes=bs_jax, interpret=True)
        ref_fn = msk.make_attention_reference(mask, is_mqa=is_mqa)

        def _eval(fn, seg_obj):
          def _loss(q_, k_, v_):
            o = fn(q_, k_, v_, seg_obj)
            return jnp.sum(o * do_j), o

          (_, o), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(q_j, k_j, v_j)
          return np.asarray(o), tuple(np.asarray(g) for g in grads)

        o_new, g_new = _eval(k_new, msk.SegmentIds(seg_j, seg_j))
        o_jax, g_jax = _eval(k_jax, jax_splash_kernel.SegmentIds(seg_j, seg_j))
        o_ref, g_ref = _eval(ref_fn, msk.SegmentIds(seg_j, seg_j))

        # Exact parity against unmodified JAX splash kernel!
        np.testing.assert_allclose(o_new, o_jax, rtol=1e-6, atol=1e-6)
        for gn, gj, gname in zip(g_new, g_jax, ("dq", "dk", "dv")):
          np.testing.assert_allclose(gn, gj, rtol=1e-6, atol=1e-6, err_msg=f"{name} vs jax {gname}")

        # Parity against exact dense reference attention!
        np.testing.assert_allclose(o_new, o_ref, rtol=1e-4, atol=1e-4)
        for gn, gr, gname in zip(g_new, g_ref, ("dq", "dk", "dv")):
          np.testing.assert_allclose(gn, gr, rtol=1e-4, atol=1e-4, err_msg=f"{name} vs ref {gname}")

  def test_parity_per_head_masks_dynamic_mask_layouts_soft_cap_and_manual_bwd(self):
    """Verifies heterogeneous per-head masks, dynamic masks, SEQ_MINOR layouts, soft cap, manual_fwd/bwd, save_residuals=False."""
    t_len, hq, hkv, d = 256, 8, 4, 128
    rng = np.random.default_rng(456)
    q_j = jnp.asarray(rng.normal(size=(hq, t_len, d)).astype(np.float32) * 0.15)
    k_j = jnp.asarray(rng.normal(size=(hkv, t_len, d)).astype(np.float32) * 0.15)
    v_j = jnp.asarray(rng.normal(size=(hkv, t_len, d)).astype(np.float32) * 0.15)
    do_j = jnp.asarray(rng.normal(size=(hq, t_len, d)).astype(np.float32) * 0.15)

    # 1. Per-head different masks (exercises data_next.shape[0] == num_q_heads & partial_mask_blocks!)
    per_head_mask = sam.MultiHeadMask(
        tuple(sam.LocalMask((t_len, t_len), window_size=(32 * (h + 1), 0), offset=0) for h in range(hq))
    )
    bs_seq_minor = msk.BlockSizes(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        block_q_dq=128,
        block_kv_dq=128,
        q_layout=msk.QKVLayout.SEQ_MINOR,
        k_layout=msk.QKVLayout.SEQ_MINOR,
        v_layout=msk.QKVLayout.SEQ_MINOR,
    )
    bs_jax_sm = jax_splash_kernel.BlockSizes(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        block_q_dq=128,
        block_kv_dq=128,
        q_layout=jax_splash_kernel.QKVLayout.SEQ_MINOR,
        k_layout=jax_splash_kernel.QKVLayout.SEQ_MINOR,
        v_layout=jax_splash_kernel.QKVLayout.SEQ_MINOR,
    )
    k_new = msk.make_splash_mha(
        per_head_mask, head_shards=1, q_seq_shards=1, block_sizes=bs_seq_minor, attn_logits_soft_cap=25.0, interpret=True
    )
    k_jax = jax_splash_kernel.make_splash_mha(
        per_head_mask, head_shards=1, q_seq_shards=1, block_sizes=bs_jax_sm, attn_logits_soft_cap=25.0, interpret=True
    )
    ref_fn = msk.make_attention_reference(per_head_mask, is_mqa=False)

    def _run_loss(fn):
      def _loss(q_, k_, v_):
        o = fn(q_, k_, v_)
        return jnp.sum(o * do_j), o

      (_, o), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(q_j, k_j, v_j)
      return np.asarray(o), tuple(np.asarray(g) for g in grads)

    o_new, g_new = _run_loss(k_new)
    o_jax, g_jax = _run_loss(k_jax)
    o_ref, g_ref = _run_loss(lambda q_, k_, v_: ref_fn(q_, k_, v_, attn_logits_soft_cap=25.0))

    np.testing.assert_allclose(o_new, o_jax, rtol=1e-6, atol=1e-6)
    for gn, gj in zip(g_new, g_jax):
      np.testing.assert_allclose(gn, gj, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(o_new, o_ref, rtol=1e-4, atol=1e-4)
    for gn, gr in zip(g_new, g_ref):
      np.testing.assert_allclose(gn, gr, rtol=1e-4, atol=1e-4)

    # 2. manual_fwd + manual_bwd parity
    k_man = msk.make_splash_mha(
        per_head_mask,
        head_shards=1,
        q_seq_shards=1,
        block_sizes=bs_seq_minor,
        attn_logits_soft_cap=25.0,
        save_residuals=True,
        interpret=True,
    )
    o_man, lse_man = k_man.manual_fwd(q_j, k_j, v_j)
    dq_man, dk_man, dv_man = k_man.manual_bwd(q_j, k_j, v_j, o_man, lse_man, do_j)
    np.testing.assert_allclose(np.asarray(o_man), o_new, rtol=1e-6, atol=1e-6)
    for gm, gn in zip((dq_man, dk_man, dv_man), g_new):
      np.testing.assert_allclose(np.asarray(gm), gn, rtol=1e-6, atol=1e-6)

    # 3. Forward-only (save_residuals=False) parity
    o_fwd_only = k_new(q_j, k_j, v_j)
    np.testing.assert_allclose(np.asarray(o_fwd_only), o_new, rtol=1e-6, atol=1e-6)

    # 4. Dynamic 3D bool mask parity across GQA (8, 4)
    dyn_mask = jnp.asarray(per_head_mask[:, :, :], dtype=jnp.bool_)
    bs_def = msk.BlockSizes.get_default()
    k_dyn = msk.make_splash_mha(dyn_mask, head_shards=1, q_seq_shards=1, block_sizes=bs_def, interpret=True)
    o_dyn, g_dyn = _run_loss(k_dyn)
    o_ref_nocap, g_ref_nocap = _run_loss(ref_fn)
    np.testing.assert_allclose(o_dyn, o_ref_nocap, rtol=1e-4, atol=1e-4)
    for gd, gr in zip(g_dyn, g_ref_nocap):
      np.testing.assert_allclose(gd, gr, rtol=1e-4, atol=1e-4)

  def _make_v8_gqa_fixture(self, t_len=1024, hq=8, hkv=4, d=128):
    rng = np.random.default_rng(789)
    seg_np = np.ones((1, t_len), dtype=np.int32)
    seg_np[0, 580:] = 2
    img_np = np.zeros((1, t_len), dtype=np.int32)
    img_np[0, 140:280] = 1
    img_np[0, 420:540] = 2
    img_np[0, 640:800] = 3
    sub_np = np.zeros((1, t_len), dtype=np.int32)
    sub_np[0, :360] = 10000
    sub_np[0, 360:470] = 1
    sub_np[0, 470:580] = 2
    sub_np[0, 580:720] = 10000
    sub_np[0, 720:870] = 1
    sub_np[0, 870:] = 2

    q_np = rng.normal(size=(1, hq, t_len, d)).astype(np.float32) * 0.15
    k_np = rng.normal(size=(1, hkv, t_len, d)).astype(np.float32) * 0.15
    v_np = rng.normal(size=(1, hkv, t_len, d)).astype(np.float32) * 0.15
    do_np = rng.normal(size=(1, hq, t_len, d)).astype(np.float32) * 0.15
    return q_np, k_np, v_np, do_np, seg_np, img_np, sub_np

  def test_v8_bidir_and_subsegment_gqa_head_dim_128_cp1(self):
    """Exact GQA (Hq=8, Hkv=4, D=128) CP=1 parity with v8 bidir offset, subsegments, and segment_ids."""
    t_len, hq, hkv, d, bq, bkv, bidir_offset = 1024, 8, 4, 128, 128, 128, 192
    q_np, k_np, v_np, do_np, seg_np, img_np, sub_np = self._make_v8_gqa_fixture(t_len, hq, hkv, d)
    q_j, k_j, v_j, do_j = map(jnp.asarray, (q_np, k_np, v_np, do_np))
    seg_j, img_j, sub_j = map(jnp.asarray, (seg_np, img_np, sub_np))

    ref_out, ref_dq, ref_dk, ref_dv = _dense_v8_attention_ref(q_j, k_j, v_j, do_j, seg_j, img_j, sub_j)
    m_orig = sam.MultiHeadMask((sam.CausalMask((t_len, t_len), offset=bidir_offset),) * hq)

    for use_fused in (False, True):
      bs = msk.BlockSizes(
          block_q=bq,
          block_kv=bkv,
          block_kv_compute=bkv,
          block_q_dkv=bq,
          block_kv_dkv=bkv,
          block_kv_dkv_compute=bkv,
          block_q_dq=None if use_fused else bq,
          block_kv_dq=None if use_fused else bkv,
          use_fused_bwd_kernel=use_fused,
      )
      k_cp1 = msk.make_splash_mha(m_orig, head_shards=1, q_seq_shards=1, block_sizes=bs, interpret=True)

      def _loss_cp1(q_, k_, v_, kern=k_cp1):
        out = jax.vmap(kern, in_axes=(0, 0, 0, 0, 0))(
            q_, k_, v_, msk.SegmentIds(seg_j, seg_j), msk.V8MaskIds(img_j, img_j, sub_j, sub_j)
        )
        return jnp.sum(out * do_j), out

      (_, out_cp1), (dq_cp1, dk_cp1, dv_cp1) = jax.value_and_grad(_loss_cp1, argnums=(0, 1, 2), has_aux=True)(
          q_j, k_j, v_j
      )
      np.testing.assert_allclose(np.asarray(out_cp1), ref_out, rtol=1e-4, atol=1e-4, err_msg=f"fused={use_fused} out")
      np.testing.assert_allclose(np.asarray(dq_cp1), ref_dq, rtol=1e-4, atol=1e-4, err_msg=f"fused={use_fused} dq")
      np.testing.assert_allclose(np.asarray(dk_cp1), ref_dk, rtol=1e-4, atol=1e-4, err_msg=f"fused={use_fused} dk")
      np.testing.assert_allclose(np.asarray(dv_cp1), ref_dv, rtol=1e-4, atol=1e-4, err_msg=f"fused={use_fused} dv")

  def test_v8_olmo_fa_local_cp_load_balance_gqa_head_dim_128_cp4(self):
    """Exact GQA (Hq=8, Hkv=4, D=128) CP=4 MirrorSwapCausalMask parity vs non-swapped CP=4 and dense reference."""
    cp = 4
    if len(jax.devices()) < cp:
      self.skipTest("Requires >= 4 JAX devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    t_len, hq, hkv, d, bq, bkv, bidir_offset = 1024, 8, 4, 128, 128, 128, 192
    q_np, k_np, v_np, do_np, seg_np, img_np, sub_np = self._make_v8_gqa_fixture(t_len, hq, hkv, d)
    q_j, k_j, v_j, do_j = map(jnp.asarray, (q_np, k_np, v_np, do_np))
    seg_j, img_j, sub_j = map(jnp.asarray, (seg_np, img_np, sub_np))
    ref_out, ref_dq, ref_dk, ref_dv = _dense_v8_attention_ref(q_j, k_j, v_j, do_j, seg_j, img_j, sub_j)

    mesh = Mesh(np.array(jax.devices()[:cp]), ("context",))
    bs_unfused = msk.BlockSizes(
        block_q=bq,
        block_kv=bkv,
        block_kv_compute=bkv,
        block_q_dkv=bq,
        block_kv_dkv=bkv,
        block_kv_dkv_compute=bkv,
        block_q_dq=bq,
        block_kv_dq=bkv,
        use_fused_bwd_kernel=False,
    )
    m_orig = sam.MultiHeadMask((sam.CausalMask((t_len, t_len), offset=bidir_offset),) * hq)
    m_swap = sam.MultiHeadMask((MirrorSwapCausalMask((t_len, t_len), offset=bidir_offset, cp_size=cp),) * hq)
    k_orig = msk.make_splash_mha(m_orig, head_shards=1, q_seq_shards=cp, block_sizes=bs_unfused, interpret=True)
    k_swap = msk.make_splash_mha(m_swap, head_shards=1, q_seq_shards=cp, block_sizes=bs_unfused, interpret=True)
    ns_k = NamedSharding(mesh, P(None, "context"))

    def _run_cp(kernel, do_swap):
      kspec = kernel.manual_sharding_spec(ns_k)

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
      def _fn(q_, k_, v_, sq, skv, iq, ikv, subq, subkv, kern):
        if do_swap:
          q_ = _mirror_swap_second_half(q_, 2, cp, "context")
          sq = _mirror_swap_second_half(sq, 1, cp, "context")
          iq = _mirror_swap_second_half(iq, 1, cp, "context")
          subq = _mirror_swap_second_half(subq, 1, cp, "context")
        out = jax.vmap(kern, in_axes=(0, 0, 0, 0, 0))(
            q_, k_, v_, msk.SegmentIds(sq, skv), msk.V8MaskIds(iq, ikv, subq, subkv)
        )
        if do_swap:
          out = _mirror_swap_second_half(out, 2, cp, "context")
        return out

      q_s = jax.device_put(q_np, NamedSharding(mesh, P(None, None, "context", None)))
      k_s = jax.device_put(k_np, NamedSharding(mesh, P()))
      v_s = jax.device_put(v_np, NamedSharding(mesh, P()))
      sq_s = jax.device_put(seg_np, NamedSharding(mesh, P(None, "context")))
      skv_s = jax.device_put(seg_np, NamedSharding(mesh, P()))
      iq_s = jax.device_put(img_np, NamedSharding(mesh, P(None, "context")))
      ikv_s = jax.device_put(img_np, NamedSharding(mesh, P()))
      subq_s = jax.device_put(sub_np, NamedSharding(mesh, P(None, "context")))
      subkv_s = jax.device_put(sub_np, NamedSharding(mesh, P()))
      do_s = jax.device_put(do_np, NamedSharding(mesh, P(None, None, "context", None)))

      def _loss(q_, k_, v_):
        o = _fn(q_, k_, v_, sq_s, skv_s, iq_s, ikv_s, subq_s, subkv_s, kernel)
        return jnp.sum(o * do_s), o

      (_, out), (dq, dk, dv) = jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True)(q_s, k_s, v_s)
      return np.asarray(out), np.asarray(dq), np.asarray(dk), np.asarray(dv)

    o1, dq1, dk1, dv1 = _run_cp(k_orig, False)
    o2, dq2, dk2, dv2 = _run_cp(k_swap, True)
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(dq1, dq2)
    np.testing.assert_allclose(dk1, dk2, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(dv1, dv2, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(o2, ref_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dq2, ref_dq, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dk2, ref_dk, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dv2, ref_dv, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
  unittest.main()
