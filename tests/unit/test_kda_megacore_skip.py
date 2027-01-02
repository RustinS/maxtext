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

"""Unit tests for KDA Pallas MegaCore split (bh==1 / B==1), empty-chunk skip (SKIP_EMPTY=4), and branch plan S0/S4."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from maxtext.input_pipeline import olmo_mm_data_processing as mm
from maxtext.kernels.kda import api as kda_api
from maxtext.kernels.kda import branch_gather as bg
from maxtext.kernels.kda import fused as kda_fused
from maxtext.kernels.kda import reference as kda_ref
from maxtext.models import olmoe3


def _tree_kda_reference(q, k, v, log_decay, beta, doc_np, sub_np):
  """Exact per-token tree recurrence matching prefixed/unprefixed sibling branches."""
  bsz = q.shape[0]
  rows = []
  for b in range(bsz):
    pieces = []
    for _, r_s, r_e, branches in mm._iter_validated_examples_np(  # pylint: disable=protected-access
        sub_np[b : b + 1], doc_np[b : b + 1]
    ):
      if branches is None:
        o = kda_ref.kda_recurrent_reference(
            q[b : b + 1, r_s:r_e],
            k[b : b + 1, r_s:r_e],
            v[b : b + 1, r_s:r_e],
            log_decay[b : b + 1, r_s:r_e],
            beta[b : b + 1, r_s:r_e],
        )[0]
        pieces.append((r_s, r_e, o))
      elif r_e == r_s:
        for b_s, b_e in branches:
          o = kda_ref.kda_recurrent_reference(
              q[b : b + 1, b_s:b_e],
              k[b : b + 1, b_s:b_e],
              v[b : b + 1, b_s:b_e],
              log_decay[b : b + 1, b_s:b_e],
              beta[b : b + 1, b_s:b_e],
          )[0]
          pieces.append((b_s, b_e, o))
      else:
        o_p = kda_ref.kda_recurrent_reference(
            q[b : b + 1, r_s:r_e],
            k[b : b + 1, r_s:r_e],
            v[b : b + 1, r_s:r_e],
            log_decay[b : b + 1, r_s:r_e],
            beta[b : b + 1, r_s:r_e],
        )[0]
        pieces.append((r_s, r_e, o_p))
        p_len = r_e - r_s
        for b_s, b_e in branches:
          cat = lambda t: jnp.concatenate([t[b : b + 1, r_s:r_e], t[b : b + 1, b_s:b_e]], axis=1)
          o_b = kda_ref.kda_recurrent_reference(cat(q), cat(k), cat(v), cat(log_decay), cat(beta))[0, p_len:]
          pieces.append((b_s, b_e, o_b))
    pieces.sort(key=lambda t: t[0])
    rows.append(jnp.concatenate([p[2] for p in pieces], axis=0))
  return jnp.stack(rows, axis=0)


def _make_dense_consecutive_branch_fixture(seq_len=512):
  """Constructs a packed batch exercising branch_ops == 3, wedged docs, unprefixed branches, and trailing empty chunks."""
  doc = np.zeros((2, seq_len), dtype=np.int32)
  sub = np.zeros((2, seq_len), dtype=np.int32)

  # Row 0:
  #   Ex 1 (prefixed): prefix [0:20], b1 [20:45], b2 (last) [45:65] -> b2 starts at chunk boundary, ends at +20 in chunk
  #   Ex 2 (prefixed, immediately contiguous -> lands in same chunk as Ex 1's b2 -> branch_ops == 3!):
  #     prefix [65:85] (+20..+40 in same chunk!), b1 [85:115], b2 [115:140]
  #   Ex 3 (tiny unbranched docs wedged between Ex 2's b2 and Ex 4's prefix, all fitting in one chunk -> branch_ops == 3!):
  #     doc 3 [140:150], doc 4 [150:158]
  #   Ex 5 (prefixed): prefix [158:170], b1 [170:260] (multi-chunk), b2 [260:330]
  #   Ex 6 (unprefixed multi-branch): b1 [330:360], b2 [360:400]
  #   Ex 7 (unbranched tail): [400:seq_len]
  doc[0, 0:65] = 1
  sub[0, 0:20] = 10000
  sub[0, 20:45] = 1
  sub[0, 45:65] = 2

  doc[0, 65:140] = 2
  sub[0, 65:85] = 10000
  sub[0, 85:115] = 1
  sub[0, 115:140] = 2

  doc[0, 140:150] = 3
  doc[0, 150:158] = 4

  doc[0, 158:330] = 5
  sub[0, 158:170] = 10000
  sub[0, 170:260] = 1
  sub[0, 260:330] = 2

  doc[0, 330:400] = 6
  sub[0, 330:360] = 1
  sub[0, 360:400] = 2

  doc[0, 400:] = 7

  # Row 1: ends right on a last non-empty sibling branch (mid-chunk, no following example!)
  doc[1, 0:40] = 1
  doc[1, 40:200] = 2
  sub[1, 40:100] = 10000
  sub[1, 100:150] = 1
  sub[1, 150:200] = 2
  doc[1, 200:] = 3
  sub[1, 200:250] = 10000
  sub[1, 250:380] = 1
  sub[1, 380:] = 2  # ends at seq_len (mid-chunk tail)
  return doc, sub


class KdaMegacoreSkipTest(unittest.TestCase):

  def test_s0_conv_jump_limit_4096(self):
    self.assertEqual(mm._KDA_MAX_CONV_JUMPS, 4096)  # pylint: disable=protected-access
    # Create > 2048 conv jumps (800 prefixed sibling branches * 3 taps = 2400 jumps > old 2048 limit).
    n_examples = 400
    ex_len = 24  # prefix 8, b1 8, b2 8 -> 2 branches * 3 taps = 6 jumps per example -> 2400 jumps total
    seq_len = n_examples * ex_len
    doc = np.repeat(np.arange(1, n_examples + 1, dtype=np.int32), ex_len)[None, :]
    sub_ex = np.array([10000] * 8 + [1] * 8 + [2] * 8, dtype=np.int32)
    sub = np.tile(sub_ex, n_examples)[None, :]
    pad_tokens = ((n_examples * 2 * 64 + 63) // 64) * 64
    plan = mm.build_kda_branch_plan_np(doc, sub, chunk_size=64, pad_tokens=pad_tokens, conv_size=4)
    used_jumps = int(np.sum(plan["kda_conv_jump_dst"][0] < seq_len))
    self.assertGreater(used_jumps, 2048)
    self.assertLessEqual(used_jumps, 4096)
    self.assertEqual(plan["kda_conv_jump_dst"].shape, (1, 4096))

  def test_s4a_drop_last_branch_pad_skip_empty_and_invariants(self):
    seq_len, chunk_size, pad_tokens = 512, 64, 512
    doc, sub = _make_dense_consecutive_branch_fixture(seq_len)
    plan = mm.build_kda_branch_plan_np(doc, sub, chunk_size=chunk_size, pad_tokens=pad_tokens, conv_size=4)
    t_kda = seq_len + pad_tokens
    n_kda = t_kda // chunk_size
    gi = plan["kda_gather_idx"]
    si = plan["kda_scatter_idx"]
    ss = plan["kda_chunk_src_start"]
    vl = plan["kda_chunk_valid_len"]
    bops = plan["kda_branch_ops"]

    # 1. Consecutive prefixed examples must produce branch_ops == 3 (both load_saved and save_after on same chunk).
    self.assertTrue(np.any(bops[0] == 3), f"Expected branch_ops==3 in row 0, got {bops[0]}")

    # 2. Trailing empty chunks must be tagged with SKIP_EMPTY = 4 and NEVER collide with bits 0/1.
    for b in range(2):
      self.assertTrue(np.any(bops[b] == 4), f"Expected SKIP_EMPTY=4 in row {b}, got {bops[b]}")
      last_valid_pos = int(np.max(si[b]))
      first_empty_chunk = (last_valid_pos + 1 + chunk_size - 1) // chunk_size
      self.assertTrue(np.all((bops[b, :first_empty_chunk] & 4) == 0))
      self.assertTrue(np.all(bops[b, first_empty_chunk:] == 4))
      self.assertTrue(np.all(vl[b, first_empty_chunk:] == 0))
      # Dropping last-branch pad reduces active chunks strictly below the old padded count.
      self.assertLess(first_empty_chunk, n_kda)

    # 3. Verify branch_gather contiguous-chunk invariant and exact bijection across every chunk.
    for b in range(2):
      self.assertTrue(np.all(gi[b, si[b]] == np.arange(seq_len, dtype=np.int32)))
      prev_src = -1
      g_chunks = gi[b].reshape(n_kda, chunk_size)
      for c in range(n_kda):
        vlen = int(vl[b, c])
        s0 = int(ss[b, c])
        if vlen == 0:
          self.assertTrue(np.all(g_chunks[c] == seq_len))
          self.assertEqual(s0, 0)
        else:
          self.assertGreater(s0, prev_src)
          prev_src = s0
          expected = np.arange(s0, s0 + vlen, dtype=np.int32)
          np.testing.assert_array_equal(g_chunks[c, :vlen], expected)
          self.assertTrue(np.all(g_chunks[c, vlen:] == seq_len))

    # 4. Verify sparse branched conv parity in original-seq coordinates.
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.normal(size=(2, seq_len, 32)).astype(np.float32) * 0.3)
    w = jnp.asarray(rng.normal(size=(32, 4)).astype(np.float32) * 0.3)
    y_ref = olmoe3.branched_causal_depthwise_conv(x, w, jnp.asarray(plan["kda_conv_prev_idx"]))
    y_fast = olmoe3.sparse_branched_causal_depthwise_conv(
        x,
        w,
        jnp.asarray(plan["kda_conv_linear_mask"]),
        jnp.asarray(plan["kda_conv_jump_dst"]),
        jnp.asarray(plan["kda_conv_jump_src"]),
        jnp.asarray(plan["kda_conv_jump_tap"]),
    )
    np.testing.assert_allclose(np.asarray(y_fast), np.asarray(y_ref), atol=1e-6, rtol=1e-6)

  def test_s4a_s4b_tree_kda_exact_parity_bh1_and_bh2_with_branch_ops_3_and_4(self):
    seq_len, chunk_size, pad_tokens = 512, 64, 512
    doc_np, sub_np = _make_dense_consecutive_branch_fixture(seq_len)
    plan = mm.build_kda_branch_plan_np(doc_np, sub_np, chunk_size=chunk_size, pad_tokens=pad_tokens, conv_size=4)

    for bsz, heads, dk, dv in ((1, 1, 16, 16), (2, 2, 16, 16)):
      doc_b = doc_np[:bsz]
      sub_b = sub_np[:bsz]
      gi = jnp.asarray(plan["kda_gather_idx"][:bsz])
      si = jnp.asarray(plan["kda_scatter_idx"][:bsz])
      resets = jnp.asarray(plan["kda_resets"][:bsz]).astype(bool)
      bops = jnp.asarray(plan["kda_branch_ops"][:bsz])

      keys = jax.random.split(jax.random.PRNGKey(100 + bsz * 10 + heads), 6)
      q = olmoe3._l2_normalize(jax.random.normal(keys[0], (bsz, seq_len, heads, dk))) * (dk**-0.5)  # pylint: disable=protected-access
      k = olmoe3._l2_normalize(jax.random.normal(keys[1], (bsz, seq_len, heads, dk)))  # pylint: disable=protected-access
      v = jax.random.normal(keys[2], (bsz, seq_len, heads, dv)) * 0.4
      ld = -jax.nn.softplus(jax.random.normal(keys[3], (bsz, seq_len, heads, dk)) - 1.5) * 0.25
      beta = 1.5 * jax.nn.sigmoid(jax.random.normal(keys[4], (bsz, seq_len, heads)))
      do = jax.random.normal(keys[5], (bsz, seq_len, heads, dv)) * 0.4

      def _ref_loss(q_, k_, v_, ld_, bt_):
        o = _tree_kda_reference(q_, k_, v_, ld_, bt_, doc_b, sub_b)
        return jnp.sum(o * do), o

      (_, ref_out), ref_grads = jax.jit(jax.value_and_grad(_ref_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
          q, k, v, ld, beta
      )

      for layout, state_stride, save_res, use_remat in (
          ("token_major", 0, False, False),
          ("token_major", 1, False, False),
          ("token_major", 0, False, True),
          ("token_major", 1, "all", False),
          ("token_major", 0, "wy", False),
          ("chunk_major", 0, False, False),
          ("chunk_major", 1, False, False),
      ):

        def _core(q_, k_, v_, ld_, bt_, lay=layout, st=state_stride, sr=save_res):
          q_k, k_k, v_k, ld_k, bt_k = olmoe3._pad_and_gather_kda_inputs(  # pylint: disable=protected-access
              q_, k_, v_, ld_, bt_, gi
          )
          out_kda = kda_api.chunk_kda(
              q_k,
              k_k,
              v_k,
              ld_k,
              bt_k,
              resets=resets,
              branch_ops=bops,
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
          return out_kda[jnp.arange(bsz)[:, None], si]

        fn = jax.remat(_core) if use_remat else _core

        def _got_loss(q_, k_, v_, ld_, bt_, f=fn):
          o = f(q_, k_, v_, ld_, bt_)
          return jnp.sum(o * do), o

        (_, got_out), got_grads = jax.jit(jax.value_and_grad(_got_loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
            q, k, v, ld, beta
        )
        msg = f"bh={bsz * heads}, layout={layout}, stride={state_stride}, save_res={save_res}, remat={use_remat}"
        self.assertTrue(np.all(np.isfinite(np.asarray(got_out))), msg)
        for g in got_grads:
          self.assertTrue(np.all(np.isfinite(np.asarray(g))), msg)
        np.testing.assert_allclose(np.asarray(got_out), np.asarray(ref_out), rtol=2e-2, atol=2e-2, err_msg=msg)
        for g_got, g_ref in zip(got_grads, ref_grads):
          np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=3e-2, atol=3e-2, err_msg=msg)

  def test_s4b_bh1_split_vs_unsplit_bitexact_fwd_and_bwd(self):
    """Direct kernel comparison: bh==1 MegaCore split vs unsplit monolithic kernel must be bit-for-bit identical."""
    c, n, dk, dv = 64, 10, 16, 16
    t_pad = n * c
    keys = jax.random.split(jax.random.PRNGKey(2026), 7)
    q = olmoe3._l2_normalize(jax.random.normal(keys[0], (1, t_pad, 1, dk))) * (dk**-0.5)  # pylint: disable=protected-access
    k = olmoe3._l2_normalize(jax.random.normal(keys[1], (1, t_pad, 1, dk)))  # pylint: disable=protected-access
    v = jax.random.normal(keys[2], (1, t_pad, 1, dv)) * 0.4
    ld = -jax.nn.softplus(jax.random.normal(keys[3], (1, t_pad, 1, dk)) - 1.2) * 0.25
    beta = 1.5 * jax.nn.sigmoid(jax.random.normal(keys[4], (1, t_pad, 1)))
    do = jax.random.normal(keys[5], (1, t_pad, 1, dv)) * 0.4

    resets_np = np.zeros((1, t_pad), dtype=np.bool_)
    resets_np[0, [0, 30, 160, 320, 448]] = True
    resets = jnp.asarray(resets_np)
    # Include all op codes: 0, 1 (load), 2 (save), 3 (load+save), 4 (skip trailing empty chunks 7, 8, 9).
    bops_branched = jnp.asarray([[2, 1, 3, 1, 0, 2, 1, 4, 4, 4]], dtype=jnp.int32)

    seg = jnp.cumsum(resets.reshape(1, n, c).astype(jnp.int32), axis=-1)
    seg_col = seg[..., None]
    seg_row = seg[:, :, None, :]
    beta_c = beta.reshape(1, n, c, 1).transpose(0, 3, 1, 2).astype(jnp.float32)[..., None].reshape(1, n, c, 1)

    for token_major in (True, False):
      for state_f32 in (True, False):
        compute_dtype = jnp.float32 if state_f32 else jnp.bfloat16
        q_c, k_c, v_c = (t.astype(compute_dtype) for t in (q, k, v))
        if token_major:
          q_in, k_in, v_in, g_in = (
              q_c.reshape(1, t_pad, dk),
              k_c.reshape(1, t_pad, dk),
              v_c.reshape(1, t_pad, dv),
              ld.reshape(1, t_pad, dk),
          )
          do_in = do.reshape(1, t_pad, dv)
          g_last = ld.reshape(1, n, c, dk).sum(axis=2)
        else:
          q_in, k_in, v_in = (
              q_c.reshape(1, n, c, dk),
              k_c.reshape(1, n, c, dk),
              v_c.reshape(1, n, c, dv),
          )
          do_in = do.reshape(1, n, c, dv)
          tri = jnp.tril(jnp.ones((c, c), jnp.float32))
          g_in = jnp.einsum("ij,...jd->...id", tri, ld.reshape(1, n, c, dk), precision=jax.lax.Precision.HIGHEST)
          g_last = g_in[..., -1, :]
        any_reset = seg[..., -1] > 0
        dl = jnp.where(any_reset[:, :, None], 0.0, jnp.exp(g_last))[..., None]

        configs = [
            (None, 0, 16),
            (None, 1, 16),
            (None, 2, 16),
            (None, 1, None),
            (bops_branched, 0, 16),
            (bops_branched, 1, 16),
            (bops_branched, 1, None),
        ]
        for bops, state_stride, outer in configs:
          msg = f"tm={token_major}, f32={state_f32}, bops={bops is not None}, stride={state_stride}, outer={outer}"
          outs_split = kda_fused._fwd_call(  # pylint: disable=protected-access
              q_in, k_in, v_in, g_in, beta_c, seg_col, seg_row, dl, 1, jax.lax.Precision.HIGHEST, True,
              save=True, state_f32=state_f32, token_major=token_major, outer=outer, state_stride=state_stride,
              branch_ops=bops, split_bh1=True,
          )
          outs_mono = kda_fused._fwd_call(  # pylint: disable=protected-access
              q_in, k_in, v_in, g_in, beta_c, seg_col, seg_row, dl, 1, jax.lax.Precision.HIGHEST, True,
              save=True, state_f32=state_f32, token_major=token_major, outer=outer, state_stride=state_stride,
              branch_ops=bops, split_bh1=False,
          )
          self.assertEqual(len(outs_split), len(outs_mono), msg)
          out_names = ["out"] + (["states"] if state_stride else []) + ["delta", "x_kk", "scores"]
          for name, a, b in zip(out_names, outs_split, outs_mono):
            if name in ("out", "x_kk", "scores"):
              np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=f"fwd {name} mismatch: {msg}")
            else:
              np.testing.assert_allclose(
                  np.asarray(a, dtype=np.float32),
                  np.asarray(b, dtype=np.float32),
                  atol=1e-7,
                  rtol=1e-6,
                  err_msg=f"fwd {name} mismatch: {msg}",
              )

          rest = list(outs_split[1:])
          states = rest.pop(0) if state_stride else None
          delta, x_kk, scores = rest
          eff_stride = state_stride
          if eff_stride == 0:
            states = kda_fused._states_call(  # pylint: disable=protected-access
                k_in, g_in, seg_col, dl, delta, 1, True,
                state_f32=state_f32, token_major=token_major, branch_ops=bops,
            )
            eff_stride = 1

          grads_split = kda_fused._bwd_call(  # pylint: disable=protected-access
              q_in, k_in, v_in, g_in, beta_c, seg_col, seg_row, dl, states, delta, x_kk, scores, do_in, 1,
              jax.lax.Precision.HIGHEST, True, token_major=token_major, outer=outer, state_stride=eff_stride,
              state_f32=state_f32, branch_ops=bops, split_bh1=True,
          )
          grads_mono = kda_fused._bwd_call(  # pylint: disable=protected-access
              q_in, k_in, v_in, g_in, beta_c, seg_col, seg_row, dl, states, delta, x_kk, scores, do_in, 1,
              jax.lax.Precision.HIGHEST, True, token_major=token_major, outer=outer, state_stride=eff_stride,
              state_f32=state_f32, branch_ops=bops, split_bh1=False,
          )
          for name, a, b in zip(("dq", "dk", "dv", "dg", "dbeta", "ddl"), grads_split, grads_mono):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=f"bwd {name} mismatch: {msg}")

  def test_s4b_skip_empty_nan_poison_and_zero_init_safety(self):
    """P0 fixes #1 & #2: NaN-poisoned trailing SKIP_EMPTY=4 chunks (and all-empty rows) must yield exact 0.0, no NaNs."""
    c, n, dk, dv = 64, 6, 16, 16
    t_pad = n * c
    for bsz, heads in ((1, 1), (2, 1), (1, 2)):
      keys = jax.random.split(jax.random.PRNGKey(300 + bsz * 7 + heads), 6)
      q = olmoe3._l2_normalize(jax.random.normal(keys[0], (bsz, t_pad, heads, dk))) * (dk**-0.5)  # pylint: disable=protected-access
      k = olmoe3._l2_normalize(jax.random.normal(keys[1], (bsz, t_pad, heads, dk)))  # pylint: disable=protected-access
      v = jax.random.normal(keys[2], (bsz, t_pad, heads, dv)) * 0.4
      ld = -jax.nn.softplus(jax.random.normal(keys[3], (bsz, t_pad, heads, dk)) - 1.0) * 0.25
      beta = 1.5 * jax.nn.sigmoid(jax.random.normal(keys[4], (bsz, t_pad, heads)))
      do = jax.random.normal(keys[5], (bsz, t_pad, heads, dv)) * 0.4

      # Row 0: active chunks 0..3 with save/load ops, trailing empty chunks 4..5 tagged with SKIP_EMPTY=4.
      # Row 1 (when bsz==2): ALL chunks 0..5 tagged with SKIP_EMPTY=4 (tests pid(1)==0 init before skip!).
      bops_skip_np = np.zeros((bsz, n), dtype=np.int32)
      bops_skip_np[0] = [2, 1, 1, 0, 4, 4]
      if bsz > 1:
        bops_skip_np[1] = [4, 4, 4, 4, 4, 4]
      bops_skip = jnp.asarray(bops_skip_np)

      # Reference without skip bit (zero tokens on trailing empty chunks, reset at boundary).
      bops_noskip = jnp.where(bops_skip == 4, 0, bops_skip)
      resets_np = np.zeros((bsz, t_pad), dtype=np.bool_)
      resets_np[0, 0] = True
      # Note: leave NO reset on chunk 5 so any_reset is False on chunk 5 -> tests ddl NaN protection!
      resets_np[0, 4 * c] = True
      if bsz > 1:
        resets_np[1, 0] = True
      resets = jnp.asarray(resets_np)

      # Clean zero-padded trailing inputs for reference.
      active_tok_mask = np.repeat(bops_skip_np != 4, c, axis=1)
      m4 = jnp.asarray(active_tok_mask[:, :, None, None])
      m3 = jnp.asarray(active_tok_mask[:, :, None])
      q_clean = jnp.where(m4, q, 0.0)
      k_clean = jnp.where(m4, k, 0.0)
      v_clean = jnp.where(m4, v, 0.0)
      ld_clean = jnp.where(m4, ld, 0.0)
      beta_clean = jnp.where(m3, beta, 0.0)
      do_clean = jnp.where(m4, do, 0.0)

      # Poisoned inputs: put NaN on all SKIP_EMPTY chunks!
      nan4 = jnp.full_like(q, jnp.nan)
      nan3 = jnp.full_like(beta, jnp.nan)
      q_bad = jnp.where(m4, q, nan4)
      k_bad = jnp.where(m4, k, nan4)
      v_bad = jnp.where(m4, v, nan4)
      ld_bad = jnp.where(m4, ld, nan4)
      beta_bad = jnp.where(m3, beta, nan3)
      do_bad = jnp.where(m4, do, nan4)

      for layout, state_stride, save_res in (
          ("token_major", 0, False),
          ("token_major", 1, False),
          ("token_major", 0, "wy"),
          ("chunk_major", 1, False),
      ):
        msg = f"bsz={bsz}, heads={heads}, layout={layout}, stride={state_stride}, save_res={save_res}"

        def _loss(q_, k_, v_, ld_, bt_, bops_, do_, lay=layout, st=state_stride, sr=save_res):
          o = kda_api.chunk_kda(
              q_, k_, v_, ld_, bt_,
              resets=resets, branch_ops=bops_, chunk_size=c, state_dtype=jnp.float32,
              layout=lay, outer_block=16, save_residuals=sr, state_stride=st, interpret=True,
          )
          # Mask out NaN cotangents via clean do_ only on active positions for scalar loss,
          # while testing direct VJP with poisoned do_bad below!
          return jnp.sum(o * do_clean), o

        (_, out_ref), grads_ref = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)(
            q_clean, k_clean, v_clean, ld_clean, beta_clean, bops_noskip, do_clean
        )

        # Direct jax.vjp with NaN-poisoned inputs AND NaN-poisoned d_out on skipped chunks!
        def _fwd_fn(q_, k_, v_, ld_, bt_, lay=layout, st=state_stride, sr=save_res):
          return kda_api.chunk_kda(
              q_, k_, v_, ld_, bt_,
              resets=resets, branch_ops=bops_skip, chunk_size=c, state_dtype=jnp.float32,
              layout=lay, outer_block=16, save_residuals=sr, state_stride=st, interpret=True,
          )

        out_skip, vjp_fn = jax.vjp(_fwd_fn, q_bad, k_bad, v_bad, ld_bad, beta_bad)
        grads_skip = vjp_fn(do_bad)

        # 1. Zero NaNs / Infs everywhere!
        self.assertTrue(np.all(np.isfinite(np.asarray(out_skip))), f"Non-finite out: {msg}")
        for gname, g in zip(("dq", "dk", "dv", "dld", "dbeta"), grads_skip):
          self.assertTrue(np.all(np.isfinite(np.asarray(g))), f"Non-finite {gname}: {msg}")

        # 2. Skipped chunks must be strictly 0.0 in output and every gradient!
        skip_mask4 = ~active_tok_mask[:, :, None, None]
        skip_mask3 = ~active_tok_mask[:, :, None]
        self.assertTrue(np.all(np.asarray(out_skip)[np.broadcast_to(skip_mask4, out_skip.shape)] == 0.0), msg)
        for gname, g in zip(("dq", "dk", "dv", "dld"), grads_skip[:4]):
          self.assertTrue(np.all(np.asarray(g)[np.broadcast_to(skip_mask4, g.shape)] == 0.0), f"{gname}: {msg}")
        self.assertTrue(np.all(np.asarray(grads_skip[4])[np.broadcast_to(skip_mask3, grads_skip[4].shape)] == 0.0), msg)

        # 3. Active chunks must match non-skipped reference bit-for-bit!
        act4 = np.broadcast_to(active_tok_mask[:, :, None, None], out_skip.shape)
        act3 = np.broadcast_to(active_tok_mask[:, :, None], grads_skip[4].shape)
        np.testing.assert_array_equal(np.asarray(out_skip)[act4], np.asarray(out_ref)[act4], err_msg=f"out: {msg}")
        for gname, g_s, g_r in zip(("dq", "dk", "dv", "dld"), grads_skip[:4], grads_ref[:4]):
          np.testing.assert_array_equal(np.asarray(g_s)[act4], np.asarray(g_r)[act4], err_msg=f"{gname}: {msg}")
        np.testing.assert_array_equal(
            np.asarray(grads_skip[4])[act3], np.asarray(grads_ref[4])[act3], err_msg=f"dbeta: {msg}"
        )

    # Also verify mode="wy" strips v/dl (works even with NaN v/dl!) and zeroes skipped chunks.
    q_w = q_bad[:1, :, :1, :].reshape(1, t_pad, dk)
    k_w = k_bad[:1, :, :1, :].reshape(1, t_pad, dk)
    v_nan = jnp.full((1, t_pad, dv), jnp.nan)
    ld_w = ld_bad[:1, :, :1, :].reshape(1, t_pad, dk)
    beta_w = beta_bad[:1, :, :1].reshape(1, n, c, 1)
    seg_w = jnp.cumsum(resets[:1].reshape(1, n, c).astype(jnp.int32), axis=-1)
    dl_nan = jnp.full((1, n, dk, 1), jnp.nan)
    xk_w, sc_w = kda_fused._fwd_call(  # pylint: disable=protected-access
        q_w, k_w, v_nan, ld_w, beta_w, seg_w[..., None], seg_w[:, :, None, :], dl_nan,
        1, jax.lax.Precision.HIGHEST, True, state_f32=True, token_major=True, outer=16,
        mode="wy", branch_ops=bops_skip[:1],
    )
    self.assertTrue(np.all(np.isfinite(np.asarray(xk_w))))
    self.assertTrue(np.all(np.isfinite(np.asarray(sc_w))))
    self.assertTrue(np.all(np.asarray(xk_w)[:, 4:, :, :] == 0.0))
    self.assertTrue(np.all(np.asarray(sc_w)[:, 4:, :, :] == 0.0))

  def test_s4c_branch_gather_empty_skip_and_2core_scatter_bitwise_parity(self):
    """Verify 0.0 bitwise parity for gather/gather_4/scatter/scatter_4 across B==1 MegaCore splits and empty chunks."""
    t_len, pad = 1024, 1024
    t_kda = t_len + pad
    doc, sub = _make_dense_consecutive_branch_fixture(t_len)
    plan = mm.build_kda_branch_plan_np(doc, sub, chunk_size=128, pad_tokens=pad, conv_size=4)

    rng = np.random.default_rng(77)

    # Test all B==1 MegaCore split paths (dq=256/dv=128, dq=256/dv=256, dq=128/dv=128, dq=128/dv=256) and B==2.
    for bsz, dq, dv, q_dt, v_dt in (
        (1, 256, 128, jnp.float32, jnp.bfloat16),
        (1, 256, 128, jnp.float32, jnp.float32),
        (1, 256, 256, jnp.float32, jnp.bfloat16),
        (1, 128, 128, jnp.float32, jnp.bfloat16),
        (1, 128, 256, jnp.float32, jnp.float32),
        (2, 256, 128, jnp.float32, jnp.bfloat16),
    ):
      msg = f"bsz={bsz}, dq={dq}, dv={dv}, q_dt={q_dt}, v_dt={v_dt}"
      ss = jnp.asarray(plan["kda_chunk_src_start"][:bsz])
      vl = jnp.asarray(plan["kda_chunk_valid_len"][:bsz])
      gi = jnp.asarray(plan["kda_gather_idx"][:bsz])
      si = jnp.asarray(plan["kda_scatter_idx"][:bsz])

      # Ensure there really are trailing empty chunks (vlen == 0) tested!
      self.assertTrue(np.any(np.asarray(vl) == 0), msg)

      q = jnp.asarray(rng.normal(size=(bsz, t_len, dq)).astype(np.float32)).astype(q_dt)
      k = jnp.asarray(rng.normal(size=(bsz, t_len, dq)).astype(np.float32)).astype(q_dt)
      v = jnp.asarray(rng.normal(size=(bsz, t_len, dv)).astype(np.float32)).astype(v_dt)
      ld = jnp.asarray(rng.normal(size=(bsz, t_len, dq)).astype(np.float32))

      wq = jnp.asarray(rng.normal(size=(bsz, t_kda, dq)).astype(np.float32)).astype(q_dt)
      wk = jnp.asarray(rng.normal(size=(bsz, t_kda, dq)).astype(np.float32)).astype(q_dt)
      wv = jnp.asarray(rng.normal(size=(bsz, t_kda, dv)).astype(np.float32)).astype(v_dt)
      wld = jnp.asarray(rng.normal(size=(bsz, t_kda, dq)).astype(np.float32))

      def _loss4(q_, k_, v_, ld_, interpret):
        qk, kk, vk, ldk = bg.kda_branch_gather_4(q_, k_, v_, ld_, ss, vl, gi, si, interpret=interpret)
        loss = (
            jnp.sum(qk.astype(jnp.float32) * wq.astype(jnp.float32))
            + jnp.sum(kk.astype(jnp.float32) * wk.astype(jnp.float32))
            + jnp.sum(vk.astype(jnp.float32) * wv.astype(jnp.float32))
            + jnp.sum(ldk * wld)
        )
        return loss, (qk, kk, vk, ldk)

      (_, o_p), g_p = jax.value_and_grad(_loss4, argnums=(0, 1, 2, 3), has_aux=True)(q, k, v, ld, True)
      (_, o_r), g_r = jax.value_and_grad(_loss4, argnums=(0, 1, 2, 3), has_aux=True)(q, k, v, ld, False)
      for a, b in zip(o_p, o_r):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=f"gather_4 fwd: {msg}")
      for a, b in zip(g_p, g_r):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=f"scatter_4 bwd: {msg}")

    # Test single-stream scatter/gather for B==1 across col_tile splits (128, 256, 384, 512).
    ss1 = jnp.asarray(plan["kda_chunk_src_start"][:1])
    vl1 = jnp.asarray(plan["kda_chunk_valid_len"][:1])
    gi1 = jnp.asarray(plan["kda_gather_idx"][:1])
    si1 = jnp.asarray(plan["kda_scatter_idx"][:1])
    for dim, dt in ((128, jnp.bfloat16), (256, jnp.bfloat16), (384, jnp.float32), (512, jnp.bfloat16)):
      y = jnp.asarray(rng.normal(size=(1, t_kda, dim)).astype(np.float32)).astype(dt)
      wo = jnp.asarray(rng.normal(size=(1, t_len, dim)).astype(np.float32)).astype(dt)

      def _loss_s(y_, interpret):
        o = bg.kda_branch_scatter(y_, ss1, vl1, gi1, si1, t_len, interpret=interpret)
        return jnp.sum(o.astype(jnp.float32) * wo.astype(jnp.float32)), o

      (_, os_p), gs_p = jax.value_and_grad(_loss_s, argnums=0, has_aux=True)(y, True)
      (_, os_r), gs_r = jax.value_and_grad(_loss_s, argnums=0, has_aux=True)(y, False)
      np.testing.assert_array_equal(np.asarray(os_p), np.asarray(os_r), err_msg=f"scatter fwd dim={dim}")
      np.testing.assert_array_equal(np.asarray(gs_p), np.asarray(gs_r), err_msg=f"gather bwd dim={dim}")

    # All-empty row (vlen == 0 everywhere): gather_4 + scatter_4 must produce exact zeros with no NaNs.
    n_kda = t_kda // 128
    ss_empty = jnp.zeros((1, n_kda), dtype=jnp.int32)
    vl_empty = jnp.zeros((1, n_kda), dtype=jnp.int32)
    gi_empty = jnp.full((1, t_kda), t_len, dtype=jnp.int32)
    si_empty = jnp.zeros((1, t_len), dtype=jnp.int32)
    q_e = jnp.full((1, t_len, 256), jnp.nan, dtype=jnp.float32)
    k_e = jnp.full((1, t_len, 256), jnp.nan, dtype=jnp.float32)
    v_e = jnp.full((1, t_len, 128), jnp.nan, dtype=jnp.bfloat16)
    ld_e = jnp.full((1, t_len, 256), jnp.nan, dtype=jnp.float32)
    o_e = bg.kda_branch_gather_4(q_e, k_e, v_e, ld_e, ss_empty, vl_empty, gi_empty, si_empty, interpret=True)
    for arr in o_e:
      self.assertTrue(np.all(np.asarray(arr) == 0.0))
    dy_e = (
        jnp.full((1, t_kda, 256), jnp.nan, dtype=jnp.float32),
        jnp.full((1, t_kda, 256), jnp.nan, dtype=jnp.float32),
        jnp.full((1, t_kda, 128), jnp.nan, dtype=jnp.bfloat16),
        jnp.full((1, t_kda, 256), jnp.nan, dtype=jnp.float32),
    )
    dx_e = bg._scatter_4_pallas_impl(  # pylint: disable=protected-access
        *dy_e, ss_empty, vl_empty, seq_len=t_len, interpret=True
    )
    for arr in dx_e:
      self.assertTrue(np.all(np.asarray(arr) == 0.0))


if __name__ == "__main__":
  unittest.main()
