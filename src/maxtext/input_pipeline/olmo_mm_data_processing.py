# Copyright 2023–2026 Google LLC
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

"""MaxText input pipeline adapter for OLMo-core multimodal mid-training mixes (``dataset_type=olmo_mm``).

Supports two interoperable execution modes with identical batch tensor semantics:

1. **Live ``OLMo-core`` ``MixtureDataLoader`` mode (``olmo_mm_config_path``)**:
   Deserializes an uploaded ``OLMo-core`` experiment ``config.json`` (e.g. ``bridge_8k_config.json``,
   ``joint_8k_config.json``, or ``mt_lc_256k_config.json``), remaps storage prefixes
   (``olmo_path_remap_from`` -> ``olmo_path_remap_to``), registers the ``merged_mt_lc`` composable
   text-replay source classes when needed, and yields per-host sharded batches directly in MaxText's
   ``data`` dictionary format.

2. **Pre-exported ``.npz`` batch mode (``olmo_mm_batches_dir``)**:
   Reads pre-baked global batches (``batch_00000.npz``, ...) from local disk or GCS (``gs://...``)
   and deterministically slices each data-loading host's shard, enabling TPU pod validation without
   requiring ``OLMo-core`` or raw media mounts on every worker.
"""

from __future__ import annotations

import builtins
from dataclasses import dataclass
import functools as ft
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import types
from typing import Any, List, Optional, Tuple
import zipfile

from etils import epath
import jax
import jax.numpy as jnp
import numpy as np
from numpy.lib import format as np_format

from maxtext.input_pipeline import multihost_dataloading
from maxtext.input_pipeline.olmo_grain_data_processing import _detect_resumed_step
from maxtext.utils import max_logging


def remap_paths_in_obj(obj: Any, remap_from: str, remap_to: str) -> Any:
  """Recursively rewrite string prefixes ``remap_from`` -> ``remap_to`` inside nested config dicts/lists."""
  if not remap_from or not remap_to:
    return obj
  if isinstance(obj, str):
    if obj.startswith(remap_from):
      return remap_to + obj[len(remap_from) :]
    return obj
  if isinstance(obj, list):
    return [remap_paths_in_obj(v, remap_from, remap_to) for v in obj]
  if isinstance(obj, tuple):
    return tuple(remap_paths_in_obj(v, remap_from, remap_to) for v in obj)
  if isinstance(obj, dict):
    return {k: remap_paths_in_obj(v, remap_from, remap_to) for k, v in obj.items()}
  return obj


_ACTIVE_PATH_REMAPS: list[tuple[str, str]] = []
_PATH_REMAP_HOOKS_INSTALLED: bool = False


def _translate_remapped_path(p: Any) -> Any:
  if not _ACTIVE_PATH_REMAPS:
    return p
  if isinstance(p, str):
    for src_prefix, dst_prefix in _ACTIVE_PATH_REMAPS:
      if p.startswith(src_prefix):
        return dst_prefix + p[len(src_prefix) :]
    return p
  if isinstance(p, os.PathLike):
    s = os.fspath(p)
    if isinstance(s, str):
      for src_prefix, dst_prefix in _ACTIVE_PATH_REMAPS:
        if s.startswith(src_prefix):
          translated = dst_prefix + s[len(src_prefix) :]
          return type(p)(translated) if isinstance(p, Path) else translated
  return p


def install_path_remap_prefix(remap_from: str, remap_to: str) -> None:
  """Install an idempotent runtime prefix translator for ``OLMo-core`` dataset path lookups.

  ``OLMo-core`` multimodal datasets reference ``/weka/...`` both via module-level constants in
  ``olmo_core.data.multimodal.paths`` and via literal string file paths stored inside Arrow rows.
  When ``remap_from != remap_to`` (for instance ``/weka`` -> a local ``gcsfuse`` virtual root),
  this helper updates environment defaults, updates ``olmo_core.data.multimodal.paths`` if loaded,
  and wraps file-open/stat helpers so inner row paths resolve identically without mutating data.
  """
  global _PATH_REMAP_HOOKS_INSTALLED
  src = remap_from.rstrip("/")
  dst = remap_to.rstrip("/")
  if not src or not dst or src == dst:
    return

  for idx, (existing_src, _) in enumerate(_ACTIVE_PATH_REMAPS):
    if existing_src == src:
      _ACTIVE_PATH_REMAPS[idx] = (src, dst)
      break
  else:
    _ACTIVE_PATH_REMAPS.append((src, dst))

  default_env_paths = {
      "MOLMO_DATA_DIR": "/weka/oe-training-default/mm-olmo",
      "OE_ENCODER_DATA_DIR": "/weka/oe-training-default/oe-encoder",
      "TEXT_RICH_CAPTION_DIR": "/weka/oe-training-default/mm-olmo/molmo3_datasets/text_rich_caption",
      "PIXMO_POINTS_V2_DIR": "/weka/oe-training-default/chrisc/pixmo-points-with-masks-v17",
      "NVIDIA_SYNTH_OCR_DIR": "/weka/oe-training-default/jasonr/dataset/ocr/nvidia-ocr-synthetic-multilingual-v1",
      "SYNTH_RECEIPTS_OCR_DIR": "/weka/oe-training-default/jasonr/dataset/ocr/synthetic-receipts-ocr",
      "NEMOTRON_IMAGE_DIR": "/weka/oe-training-default/jasonr/dataset/nemotron-image",
  }
  for env_key, default_val in default_env_paths.items():
    cur_val = os.environ.get(env_key, default_val)
    if cur_val.startswith(src):
      os.environ[env_key] = dst + cur_val[len(src) :]

  for mod_name, mod in list(sys.modules.items()):
    if mod is None or not mod_name.startswith("olmo_core.data.multimodal"):
      continue
    for attr in dir(mod):
      val = getattr(mod, attr, None)
      if isinstance(val, str) and val.startswith(src):
        try:
          setattr(mod, attr, dst + val[len(src) :])
        except Exception:
          pass

  if _PATH_REMAP_HOOKS_INSTALLED:
    return

  orig_builtins_open = builtins.open

  @ft.wraps(orig_builtins_open)
  def _wrapped_open(file, *args, **kwargs):
    return orig_builtins_open(_translate_remapped_path(file), *args, **kwargs)

  builtins.open = _wrapped_open  # type: ignore[assignment]

  orig_io_open = io.open

  @ft.wraps(orig_io_open)
  def _wrapped_io_open(file, *args, **kwargs):
    return orig_io_open(_translate_remapped_path(file), *args, **kwargs)

  io.open = _wrapped_io_open  # type: ignore[assignment]

  for fn_name in ("exists", "isfile", "isdir", "islink", "realpath", "abspath"):
    orig_fn = getattr(os.path, fn_name)

    @ft.wraps(orig_fn)
    def _wrapped_path_fn(p, *args, _orig=orig_fn, **kwargs):
      return _orig(_translate_remapped_path(p), *args, **kwargs)

    setattr(os.path, fn_name, _wrapped_path_fn)

  for fn_name in ("stat", "lstat", "listdir", "scandir", "open"):
    orig_os_fn = getattr(os, fn_name)

    @ft.wraps(orig_os_fn)
    def _wrapped_os_fn(p, *args, _orig=orig_os_fn, **kwargs):
      return _orig(_translate_remapped_path(p), *args, **kwargs)

    setattr(os, fn_name, _wrapped_os_fn)

  orig_glob = glob.glob

  @ft.wraps(orig_glob)
  def _wrapped_glob(pathname, *args, **kwargs):
    return orig_glob(_translate_remapped_path(pathname), *args, **kwargs)

  glob.glob = _wrapped_glob  # type: ignore[assignment]

  try:
    from PIL import Image  # pylint: disable=import-outside-toplevel

    orig_img_open = Image.open

    @ft.wraps(orig_img_open)
    def _wrapped_img_open(fp, *args, **kwargs):
      return orig_img_open(_translate_remapped_path(fp), *args, **kwargs)

    Image.open = _wrapped_img_open  # type: ignore[assignment]
  except ImportError:
    pass

  _PATH_REMAP_HOOKS_INSTALLED = True


def _set_work_dirs_recursive(obj: Any, work_dir: str) -> Any:
  """Rewrite ``work_dir`` entries inside nested OLMo-core dataset config dicts to ``work_dir``."""
  if isinstance(obj, list):
    return [_set_work_dirs_recursive(v, work_dir) for v in obj]
  if isinstance(obj, dict):
    out = {}
    for k, v in obj.items():
      if k == "work_dir" and isinstance(v, str):
        out[k] = work_dir
      else:
        out[k] = _set_work_dirs_recursive(v, work_dir)
    return out
  return obj


def register_merged_mt_lc_shim() -> None:
  """Register ``merged_mt_lc`` classes in ``sys.modules`` if not already importable.

  Ai2's Stage 3 (``mt_lc_256k_config.json``) serializes two recipe-local ``InstanceSourceConfig``
  subclasses (``merged_mt_lc.LegacyDataStreamInstanceSourceConfig`` and
  ``merged_mt_lc.ProportionalInterleavedInstanceSourceConfig``) inside
  ``dataset.sources['text_midtraining'].source``. Registering compatible implementations allows
  ``MixtureDataLoaderConfig.from_dict(...)`` and ``ComposableTextReplayConfig.build(...)`` to
  instantiate the exact interleaved 8K-chunked Dolmino + 256K Longmino stream out of the box.
  """
  if "merged_mt_lc" in sys.modules:
    return
  try:
    __import__("merged_mt_lc")
    return
  except ImportError:
    pass

  from olmo_core.aliases import PathOrStr  # pylint: disable=import-outside-toplevel
  from olmo_core.data.composable.instance_source import (  # pylint: disable=import-outside-toplevel
      Instance,
      InstanceSource,
      InstanceSourceConfig,
  )
  from olmo_core.data.data_loader import NumpyDataLoaderConfig  # pylint: disable=import-outside-toplevel
  from olmo_core.data.numpy_dataset import NumpyDatasetConfig  # pylint: disable=import-outside-toplevel

  mod = types.ModuleType("merged_mt_lc")

  class LegacyDataStreamInstanceSource(InstanceSource):
    """Wraps a legacy shuffled ``NumpyDatasetConfig`` stream as a fixed-length ``InstanceSource``."""

    def __init__(
        self,
        *,
        dataset_cfg: NumpyDatasetConfig,
        data_loader_seed: int,
        legacy_global_batch_size: int,
        output_sequence_length: int,
        work_dir: PathOrStr,
        label: Optional[str] = None,
    ):
      super().__init__(
          work_dir=work_dir,
          sequence_length=int(output_sequence_length),
          max_sequence_length=int(output_sequence_length),
          label=label,
      )
      ds_cfg = dataset_cfg.copy()
      ds_cfg.work_dir = str(work_dir)
      self._dataset = ds_cfg.build()
      self._dataset.prepare()
      self._data_loader_seed = int(data_loader_seed)
      self._legacy_global_batch_size = int(legacy_global_batch_size)
      loader = NumpyDataLoaderConfig(
          global_batch_size=self._legacy_global_batch_size,
          seed=self._data_loader_seed,
          work_dir=str(work_dir),
      ).build(self._dataset)
      loader.reshuffle(epoch=1, in_memory=False)
      self._global_indices = loader.get_global_indices()
      in_seq = int(self._dataset.sequence_length)
      out_seq = int(output_sequence_length)
      if out_seq % in_seq != 0:
        raise ValueError(f"output_sequence_length={out_seq} must be a multiple of dataset.sequence_length={in_seq}")
      self._chunks_per_instance = out_seq // in_seq
      self._length = len(self._global_indices) // self._chunks_per_instance

    @ft.cached_property
    def fingerprint(self) -> str:
      h = hashlib.sha256()
      h.update(
          json.dumps(
              [
                  "LegacyDataStreamInstanceSource",
                  self._dataset.fingerprint,
                  self._data_loader_seed,
                  self._legacy_global_batch_size,
                  self.sequence_length,
              ],
              sort_keys=True,
          ).encode("utf-8")
      )
      return h.hexdigest()

    def __len__(self) -> int:
      return self._length

    def __getitem__(self, idx: int) -> Instance:
      idx = self.validate_index(idx)
      k = self._chunks_per_instance
      if k == 1:
        item = self._dataset[int(self._global_indices[idx])]
        out: dict[str, Any] = {"input_ids": np.asarray(item["input_ids"], dtype=np.int64)}
        if "label_mask" in item:
          out["label_mask"] = np.asarray(item["label_mask"], dtype=np.bool_)
        if "instance_mask" in item:
          out["instance_mask"] = bool(item["instance_mask"])
        return out  # type: ignore[return-value]

      chunk_len = int(self._dataset.sequence_length)
      tokens = np.empty(self.sequence_length, dtype=np.int64)
      label_mask = np.ones(self.sequence_length, dtype=np.bool_)
      extra_denom = 0
      base = idx * k
      for c in range(k):
        item = self._dataset[int(self._global_indices[base + c])]
        sl = slice(c * chunk_len, (c + 1) * chunk_len)
        tokens[sl] = np.asarray(item["input_ids"], dtype=np.int64)
        if c > 0:
          # Never predict token 0 of chunk c from the final token of unrelated chunk c - 1.
          label_mask[c * chunk_len] = False
        if "label_mask" in item:
          label_mask[sl] &= np.asarray(item["label_mask"], dtype=np.bool_)
        if not bool(item.get("instance_mask", True)):
          # Filtered 8K chunk contributes zero CE loss while keeping its (chunk_len - 1) denominator mass.
          active_in_chunk = int(label_mask[c * chunk_len + 1 : (c + 1) * chunk_len].sum())
          label_mask[sl] = False
          extra_denom += active_in_chunk
      return {  # type: ignore[return-value]
          "input_ids": tokens,
          "label_mask": label_mask,
          "loss_denominator_extra_tokens": extra_denom,
      }

    def children(self):
      return ()

  @dataclass
  class LegacyDataStreamInstanceSourceConfig(InstanceSourceConfig):
    dataset: NumpyDatasetConfig
    data_loader_seed: int
    legacy_global_batch_size: int
    output_sequence_length: int
    label: Optional[str] = None

    def build(self, work_dir: PathOrStr) -> LegacyDataStreamInstanceSource:
      return LegacyDataStreamInstanceSource(
          dataset_cfg=self.dataset,
          data_loader_seed=self.data_loader_seed,
          legacy_global_batch_size=self.legacy_global_batch_size,
          output_sequence_length=self.output_sequence_length,
          work_dir=work_dir,
          label=self.label,
      )

  class ProportionalInterleavedInstanceSource(InstanceSource):
    """Interleaves child ``InstanceSource``s proportionally to their lengths and supports ``.locate(idx)``."""

    def __init__(
        self,
        *sources: InstanceSource,
        work_dir: PathOrStr,
        label: Optional[str] = None,
    ):
      if not sources:
        raise ValueError("ProportionalInterleavedInstanceSource requires at least one source.")
      seq_len = sources[0].sequence_length
      max_seq_len = sources[0].max_sequence_length
      for s in sources:
        if s.sequence_length != seq_len or s.max_sequence_length != max_seq_len:
          raise ValueError("All interleaved sources must share sequence_length and max_sequence_length.")
      super().__init__(
          work_dir=work_dir,
          sequence_length=seq_len,
          max_sequence_length=max_seq_len,
          label=label,
      )
      self._sources = tuple(sources)
      lengths = [len(s) for s in self._sources]
      self._total_len = sum(lengths)
      # Build exact deterministic proportional interleave schedule via largest-remainder / Bresenham deficit.
      src_ids = np.empty(self._total_len, dtype=np.int32)
      local_ids = np.empty(self._total_len, dtype=np.int64)
      emitted = [0] * len(lengths)
      acc = [0] * len(lengths)
      n_src = len(lengths)
      total = self._total_len
      for pos in range(total):
        best_s = -1
        best_val = -1
        for s_idx in range(n_src):
          if emitted[s_idx] >= lengths[s_idx]:
            continue
          acc[s_idx] += lengths[s_idx]
          if acc[s_idx] > best_val:
            best_val = acc[s_idx]
            best_s = s_idx
        acc[best_s] -= total
        src_ids[pos] = best_s
        local_ids[pos] = emitted[best_s]
        emitted[best_s] += 1
      self._src_ids = src_ids
      self._local_ids = local_ids

    @property
    def sources(self) -> Tuple[InstanceSource, ...]:
      return self._sources

    @ft.cached_property
    def fingerprint(self) -> str:
      h = hashlib.sha256()
      h.update(b"class=ProportionalInterleavedInstanceSource,")
      for s in self._sources:
        h.update(f"source={s.fingerprint},".encode("utf-8"))
      return h.hexdigest()

    def __len__(self) -> int:
      return self._total_len

    def locate(self, idx: int) -> Tuple[int, int]:
      idx = self.validate_index(idx)
      return int(self._src_ids[idx]), int(self._local_ids[idx])

    def __getitem__(self, idx: int) -> Instance:
      s_idx, l_idx = self.locate(idx)
      return self._sources[s_idx][l_idx]

    def children(self):
      return self._sources

  @dataclass
  class ProportionalInterleavedInstanceSourceConfig(InstanceSourceConfig):
    sources: List[InstanceSourceConfig]
    label: Optional[str] = None

    def build(self, work_dir: PathOrStr) -> ProportionalInterleavedInstanceSource:
      return ProportionalInterleavedInstanceSource(
          *[s.build(work_dir=work_dir) for s in self.sources],
          work_dir=work_dir,
          label=self.label,
      )

  LegacyDataStreamInstanceSource.Config = LegacyDataStreamInstanceSourceConfig
  ProportionalInterleavedInstanceSource.Config = ProportionalInterleavedInstanceSourceConfig

  LegacyDataStreamInstanceSourceConfig.__annotations__ = {
      "dataset": NumpyDatasetConfig,
      "data_loader_seed": int,
      "legacy_global_batch_size": int,
      "output_sequence_length": int,
      "label": Optional[str],
  }
  ProportionalInterleavedInstanceSourceConfig.__annotations__ = {
      "sources": List[InstanceSourceConfig],
      "label": Optional[str],
  }
  for cls in (
      LegacyDataStreamInstanceSource,
      LegacyDataStreamInstanceSourceConfig,
      ProportionalInterleavedInstanceSource,
      ProportionalInterleavedInstanceSourceConfig,
  ):
    cls.__module__ = "merged_mt_lc"

  mod.PathOrStr = PathOrStr  # type: ignore[attr-defined]
  mod.Instance = Instance  # type: ignore[attr-defined]
  mod.InstanceSource = InstanceSource  # type: ignore[attr-defined]
  mod.InstanceSourceConfig = InstanceSourceConfig  # type: ignore[attr-defined]
  mod.NumpyDatasetConfig = NumpyDatasetConfig  # type: ignore[attr-defined]
  mod.Optional = Optional  # type: ignore[attr-defined]
  mod.List = List  # type: ignore[attr-defined]
  mod.LegacyDataStreamInstanceSource = LegacyDataStreamInstanceSource  # type: ignore[attr-defined]
  mod.LegacyDataStreamInstanceSourceConfig = LegacyDataStreamInstanceSourceConfig  # type: ignore[attr-defined]
  mod.ProportionalInterleavedInstanceSource = ProportionalInterleavedInstanceSource  # type: ignore[attr-defined]
  mod.ProportionalInterleavedInstanceSourceConfig = ProportionalInterleavedInstanceSourceConfig  # type: ignore[attr-defined]
  sys.modules["merged_mt_lc"] = mod


# The batch hash of allenai/OLMo-core@fd9bba1ba3f12721ae1ff3493f0b266366debec6
# src/olmo_core/train/callbacks/batch_hash.py (``hash_batch``, used by its ``BatchHashCallback``), copied so that the
# MM-BATCH-HASH lines of a TPU run compare one to one with a GPU run's ``rank{R}.jsonl`` records: same keys, same
# bytes (the raw OLMo-core collator batch of one loader rank, before any MaxText conversion), same ``all`` digest.
OLMO_CORE_BATCH_HASH_KEYS: Tuple[str, ...] = (
    "input_ids",
    "labels",
    "loss_masks",
    "example_ids",
    "document_ids",
    "position_ids",
    "image_crop_counts",
    "pooled_patches_idx",
)


def olmo_core_batch_hash(batch: dict[str, Any], keys: Tuple[str, ...] = OLMO_CORE_BATCH_HASH_KEYS) -> dict[str, str]:
  """sha256 of every present (torch tensor) batch key, and of all of them together (``all``), as OLMo-core."""
  out: dict[str, str] = {}
  total = hashlib.sha256()
  for key in keys:
    value = batch.get(key)
    # OLMo-core hashes torch tensors only; anything else is skipped there too.
    if not (hasattr(value, "detach") and type(value).__module__.startswith("torch")):
      continue
    data = np.ascontiguousarray(value.detach().cpu().numpy()).tobytes()
    out[key] = hashlib.sha256(data).hexdigest()
    total.update(key.encode())
    total.update(data)
  out["all"] = total.hexdigest()
  return out


def maybe_log_olmo_core_batch_hash(batch: dict[str, Any], *, step: int, rank: int, max_step: int) -> Optional[dict]:
  """olmo_mm_batch_hash_steps: one ``MM-BATCH-HASH {json}`` line for loader steps 1..max_step of one loader rank.

  The JSON is OLMo-core ``BatchHashCallback``'s record (``step``, ``rank``, ``hashes``, ``index``), so a line's JSON
  can be read exactly like a line of a GPU run's ``rank{R}.jsonl``. ``step`` counts this rank's batches from the start
  of the run (a resumed run continues the count), as the GPU trainer's ``global_step`` does.
  """
  if max_step <= 0 or step > max_step:
    return None
  record: dict[str, Any] = {"step": int(step), "rank": int(rank), "hashes": olmo_core_batch_hash(batch)}
  index = batch.get("index")
  if hasattr(index, "tolist"):
    record["index"] = index.tolist()
  max_logging.log("MM-BATCH-HASH " + json.dumps(record))
  return record


def _tensor_to_numpy_mm(arr: Any, dtype_mm: Any) -> np.ndarray:
  """Convert a PyTorch or NumPy image tensor (including ``torch.bfloat16``) to ``jnp.dtype(dtype_mm)``."""
  target_dtype = jnp.dtype(dtype_mm)
  if hasattr(arr, "detach"):
    import torch  # pylint: disable=import-outside-toplevel

    t = arr.detach().cpu()
    if t.dtype == torch.bfloat16:
      np_bf16 = t.contiguous().view(torch.uint16).numpy().view(jnp.dtype("bfloat16"))
      return np_bf16.astype(target_dtype, copy=False)
    return t.numpy().astype(target_dtype, copy=False)
  return np.asarray(arr, dtype=target_dtype)


def _tensor_to_numpy(arr: Any, dtype: Any) -> np.ndarray:
  if hasattr(arr, "detach"):
    return arr.detach().cpu().numpy().astype(dtype, copy=False)
  return np.asarray(arr, dtype=dtype)


_LOW_RES_IM_START_ID = 100282
_BIDIR_IMAGE_ATTN_KEYS = ("image_span_ids", "ssmax_positions")


def build_bidir_image_attention_metadata(
    raw_in: Optional[np.ndarray],
    raw_doc: np.ndarray,
    raw_tok_type: Optional[np.ndarray],
    doc_rel_pos: np.ndarray,
    *,
    valid_token: Optional[np.ndarray] = None,
    low_res_im_start_id: Optional[int] = _LOW_RES_IM_START_ID,
) -> dict[str, np.ndarray]:
  """Compute exact OLMo-3.5 v8 per-image bidirectional attention span IDs and SSMax positions.

  Emits 2 ``[B, S]`` ``int32`` arrays on both text and image rows:
  - ``image_span_ids``: all zeros on text rows; on image tokens (``token_type_ids != 0``),
    1-based contiguous span IDs splitting on text->image transitions, document boundaries
    (``raw_doc[:, 1:] != raw_doc[:, :-1]``), and ``<low_res_im_start>`` (``100282``) so even
    back-to-back images without intervening text never merge into one bidirectional span.
  - ``ssmax_positions``: ``doc_rel_pos`` on text/non-image tokens, and
    ``max_{j in span(i)} doc_rel_pos[j]`` on image span tokens (exact parity with v8
    ``OLMo-core`` and ``olmo-eval``).
  """
  bsz, seq_len = raw_doc.shape
  tok_type_in = (
      raw_tok_type.astype(np.int64, copy=False)
      if raw_tok_type is not None
      else np.zeros((bsz, seq_len), dtype=np.int64)
  )
  is_img = tok_type_in != 0
  if valid_token is not None:
    is_img = is_img & valid_token

  starts = is_img.copy()
  if seq_len > 1:
    same_run = is_img[:, 1:] & is_img[:, :-1] & (raw_doc[:, 1:] == raw_doc[:, :-1])
    starts[:, 1:] = is_img[:, 1:] & (~same_run)
  if low_res_im_start_id is not None and raw_in is not None:
    starts = starts | (is_img & (raw_in == int(low_res_im_start_id)))
  span_ids = np.cumsum(starts.astype(np.int32), axis=1, dtype=np.int32)
  image_span_ids = np.where(is_img, span_ids, np.int32(0)).astype(np.int32)

  ssmax_positions = doc_rel_pos.astype(np.int32, copy=True)
  if np.any(image_span_ids > 0):
    for b in range(bsz):
      spans_b = image_span_ids[b]
      max_span = int(spans_b.max())
      if max_span > 0:
        span_max = np.zeros(max_span + 1, dtype=np.int32)
        np.maximum.at(span_max, spans_b, ssmax_positions[b])
        is_img_b = spans_b > 0
        ssmax_positions[b, is_img_b] = span_max[spans_b[is_img_b]]

  return {
      "image_span_ids": image_span_ids,
      "ssmax_positions": ssmax_positions,
  }


def olmo_core_batch_to_maxtext_batch(
    batch: dict[str, Any],
    *,
    max_target_length: int,
    max_crops_per_seq: int,
    max_pooled_patches_per_seq: int,
    n_patches_per_crop: int = 729,
    patch_dim: int = 588,
    pool_size: int = 4,
    dtype_mm: Any = jnp.bfloat16,
    reset_positions_on_segment: bool = True,
    padding_input_token_id: int = -1,
    pad_token_id: int = 100277,
    use_loss_weights: bool = True,
    include_router_token_mask: bool = True,
    include_bidir_image_attention: bool = False,
    include_v8_masking: bool = False,
) -> dict[str, np.ndarray]:
  """Convert an ``OLMo-core`` multimodal collator/loader batch into an exact MaxText training batch.

  Preserves exact parity with ``MultimodalOLMoDDPTrainModule`` and ``MultimodalOLMoDDPModel``:
  - ``labels`` from ``MultimodalCollator`` / ``ComposableTextReplayDataset`` are already pre-shifted
    for next-token prediction (we do NOT shift ``input_ids`` a second time).
  - ``router_token_mask`` marks non-padding tokens (``True`` for real tokens, ``False`` for right-padding).
    When ``padding_input_token_id >= 0`` (e.g. ``100257`` in ``mt_lc_256k``), padding positions in
    ``inputs`` are replaced with ``padding_input_token_id``.
  - ``inputs_segmentation`` assigns contiguous run IDs ``1, 2, ...`` over ``document_ids`` (if present),
    else ``example_ids`` (if present), else ``where(router_token_mask, 0, -1)``. Trailing ``-1`` padding
    runs receive their own isolated positive segment ID so self-attention never produces all-masked NaNs
    while staying isolated from real documents.
  - ``targets_segmentation`` zeroes ignored positions (``labels < 0``), right-padding (``~router_token_mask``),
    and padding documents (``raw_doc_ids < 0``).
  - ``loss_weights`` preserves positive ``loss_masks`` on all valid non-padding positions (including
    repetition-filtered ``labels == -100, loss_masks == 1.0`` tokens so the global CE denominator matches
    ``(loss_masks * (loss_masks > 0)).sum()`` in ``OLMo-core``).
  """
  raw_in = _tensor_to_numpy(batch["input_ids"], np.int32)
  raw_labels = _tensor_to_numpy(batch["labels"], np.int64)
  bsz, seq_in = raw_in.shape
  target_seq = int(max_target_length)
  if seq_in > target_seq:
    raise ValueError(f"Batch sequence length {seq_in} exceeds config.max_target_length={target_seq}.")

  if "router_token_mask" in batch and batch["router_token_mask"] is not None:
    raw_rtm = _tensor_to_numpy(batch["router_token_mask"], np.bool_)
  else:
    raw_rtm = np.ones((bsz, seq_in), dtype=np.bool_)

  if batch.get("document_ids") is not None:
    raw_doc = _tensor_to_numpy(batch["document_ids"], np.int64)
  elif batch.get("example_ids") is not None:
    raw_doc = _tensor_to_numpy(batch["example_ids"], np.int64)
  else:
    raw_doc = np.where(raw_rtm, 0, -1).astype(np.int64)

  if batch.get("loss_masks") is not None:
    raw_lm = _tensor_to_numpy(batch["loss_masks"], np.float32)
  else:
    raw_lm = (raw_labels >= 0).astype(np.float32)

  raw_tok_type = (
      _tensor_to_numpy(batch["token_type_ids"], np.int64) if batch.get("token_type_ids") is not None else None
  )

  if seq_in < target_seq:
    pad_len = target_seq - seq_in
    raw_in = np.pad(raw_in, ((0, 0), (0, pad_len)), constant_values=np.int32(pad_token_id))
    raw_labels = np.pad(raw_labels, ((0, 0), (0, pad_len)), constant_values=np.int64(-100))
    raw_rtm = np.pad(raw_rtm, ((0, 0), (0, pad_len)), constant_values=False)
    raw_doc = np.pad(raw_doc, ((0, 0), (0, pad_len)), constant_values=np.int64(-1))
    raw_lm = np.pad(raw_lm, ((0, 0), (0, pad_len)), constant_values=np.float32(0.0))
    if raw_tok_type is not None:
      raw_tok_type = np.pad(raw_tok_type, ((0, 0), (0, pad_len)), constant_values=np.int64(0))

  if int(padding_input_token_id) >= 0:
    inputs = np.where(raw_rtm, raw_in, np.int32(padding_input_token_id)).astype(np.int32, copy=False)
  else:
    inputs = raw_in.astype(np.int32, copy=False)

  run_change = np.ones((bsz, target_seq), dtype=np.int32)
  if target_seq > 1:
    run_change[:, 1:] = (raw_doc[:, 1:] != raw_doc[:, :-1]).astype(np.int32)
  inputs_segmentation = np.cumsum(run_change, axis=1, dtype=np.int32)

  pos_base = np.broadcast_to(np.arange(target_seq, dtype=np.int32)[None, :], (bsz, target_seq))
  seg_start_idx = np.maximum.accumulate(np.where(run_change != 0, pos_base, 0), axis=1).astype(np.int32)
  doc_rel_pos = (pos_base - seg_start_idx).astype(np.int32)
  if reset_positions_on_segment:
    positions = doc_rel_pos
  else:
    positions = pos_base.copy()

  valid_token = raw_rtm & (raw_doc >= 0)
  targets = np.where(raw_labels >= 0, raw_labels, 0).astype(np.int32)
  targets_segmentation = np.where((raw_labels >= 0) & valid_token, inputs_segmentation, 0).astype(np.int32)

  mm_np_dtype = jnp.dtype(dtype_mm)
  raw_images = batch.get("images")
  if raw_images is not None:
    if isinstance(raw_images, list):
      # Unpack CompactImages or list[(C_i, P, D), ...] if encountered.
      for item_img in raw_images:
        if len(item_img) > 0:
          n_patches_per_crop = int(item_img.shape[1])
          patch_dim = int(item_img.shape[2])
          break
      c_in = max((len(x) for x in raw_images), default=0)
      img_arr = np.zeros((bsz, c_in, n_patches_per_crop, patch_dim), dtype=mm_np_dtype)
      for i, item_img in enumerate(raw_images):
        if len(item_img) > 0:
          img_arr[i, : len(item_img)] = _tensor_to_numpy_mm(item_img, mm_np_dtype)
    else:
      raw_img_arr = _tensor_to_numpy_mm(raw_images, mm_np_dtype)
      if raw_img_arr.ndim == 3:
        # Compact 3D images: (total_crops, n_patches, patch_dim) paired with image_crop_counts: (bsz,).
        n_patches_per_crop = int(raw_img_arr.shape[1])
        patch_dim = int(raw_img_arr.shape[2])
        raw_counts = batch.get("image_crop_counts")
        if raw_counts is None:
          raise ValueError(
              f"Compact 3D batch['images'] with shape {raw_img_arr.shape} requires batch['image_crop_counts']."
          )
        crop_counts = _tensor_to_numpy(raw_counts, np.int64).reshape(-1)
        if len(crop_counts) != bsz:
          raise ValueError(f"Expected image_crop_counts length {bsz}, got {len(crop_counts)}.")
        if int(crop_counts.sum()) != int(raw_img_arr.shape[0]):
          raise ValueError(
              f"Sum of image_crop_counts ({int(crop_counts.sum())}) != images.shape[0] ({raw_img_arr.shape[0]})."
          )
        c_in = int(crop_counts.max()) if bsz > 0 else 0
        img_arr = np.zeros((bsz, c_in, n_patches_per_crop, patch_dim), dtype=mm_np_dtype)
        offset = 0
        for i, cnt in enumerate(crop_counts):
          cnt_i = int(cnt)
          if cnt_i > 0:
            img_arr[i, :cnt_i] = raw_img_arr[offset : offset + cnt_i]
            offset += cnt_i
      elif raw_img_arr.ndim == 4:
        n_patches_per_crop = int(raw_img_arr.shape[2])
        patch_dim = int(raw_img_arr.shape[3])
        c_in = int(raw_img_arr.shape[1])
        img_arr = raw_img_arr
      else:
        raise ValueError(f"Unexpected batch['images'] ndim={raw_img_arr.ndim}, shape={raw_img_arr.shape}.")
  else:
    c_in = 0
    img_arr = np.zeros((bsz, 0, n_patches_per_crop, patch_dim), dtype=mm_np_dtype)

  if c_in > int(max_crops_per_seq):
    raise ValueError(
        f"Batch has {c_in} crops per sequence, exceeding config.olmo_max_crops_per_seq={max_crops_per_seq}."
    )
  images = np.zeros((bsz, int(max_crops_per_seq), n_patches_per_crop, patch_dim), dtype=mm_np_dtype)
  if c_in > 0:
    images[:, :c_in] = img_arr

  raw_pooled = batch.get("pooled_patches_idx")
  if raw_pooled is not None:
    pooled_arr = _tensor_to_numpy(raw_pooled, np.int32)
    p_in = pooled_arr.shape[1] if pooled_arr.ndim >= 2 else 0
    if pooled_arr.ndim == 3:
      pool_size = pooled_arr.shape[2]
  else:
    p_in = 0
    pooled_arr = np.full((bsz, 0, pool_size), -1, dtype=np.int32)

  if p_in > int(max_pooled_patches_per_seq):
    raise ValueError(
        f"Batch has {p_in} pooled patches per sequence, exceeding "
        f"config.olmo_max_pooled_patches_per_seq={max_pooled_patches_per_seq}."
    )
  pooled_patches_idx = np.full((bsz, int(max_pooled_patches_per_seq), pool_size), -1, dtype=np.int32)
  if p_in > 0:
    pooled_patches_idx[:, :p_in] = pooled_arr

  out: dict[str, np.ndarray] = {
      "inputs": inputs,
      "inputs_position": positions,
      "inputs_segmentation": inputs_segmentation,
      "targets": targets,
      "targets_position": positions,
      "targets_segmentation": targets_segmentation,
      "images": images,
      "pooled_patches_idx": pooled_patches_idx,
  }
  if use_loss_weights:
    out["loss_weights"] = (np.maximum(raw_lm, 0.0) * valid_token.astype(np.float32)).astype(np.float32)
  if include_router_token_mask:
    out["router_token_mask"] = valid_token.astype(np.int32)
  if include_bidir_image_attention or include_v8_masking:
    out.update(
        build_bidir_image_attention_metadata(
            raw_in=raw_in,
            raw_doc=raw_doc,
            raw_tok_type=raw_tok_type,
            doc_rel_pos=doc_rel_pos,
            valid_token=valid_token,
        )
    )
  return out


def save_maxtext_batch_npz(
    path: str | os.PathLike[str] | epath.Path,
    batch: dict[str, np.ndarray],
    metadata: Optional[dict[str, Any]] = None,
) -> None:
  """Serialize a MaxText multimodal batch to ``.npz`` (supports local paths and ``gs://`` URIs).

  Stores per-sequence active crops in compact 3D ``uint16`` ``bfloat16`` bit-pattern
  (``images_compact_bf16_u16`` + ``image_crop_counts``) and ``pooled_patches_idx`` trimmed to
  the active pooled-patch rows so standard NumPy ``.npz`` archives stay compact and portable.
  """
  images = batch["images"]
  pooled = batch["pooled_patches_idx"]
  bsz = int(images.shape[0])
  n_patches = int(images.shape[2])
  patch_dim = int(images.shape[3])

  valid_pool_rows = np.any(pooled >= 0, axis=(0, 2))
  used_pooled = int(np.flatnonzero(valid_pool_rows)[-1] + 1) if np.any(valid_pool_rows) else 1

  images_bf16 = np.asarray(images, dtype=jnp.dtype("bfloat16"))
  images_u16 = images_bf16.view(np.uint16)

  crop_counts = np.zeros((bsz,), dtype=np.int32)
  for i in range(bsz):
    max_idx_i = int(pooled[i, :used_pooled].max()) if used_pooled > 0 else -1
    c_idx_i = (max_idx_i // max(1, n_patches) + 1) if max_idx_i >= 0 else 0
    nz_cols_i = np.any(images_u16[i] != 0, axis=(1, 2))
    c_img_i = int(np.flatnonzero(nz_cols_i)[-1] + 1) if np.any(nz_cols_i) else 0
    crop_counts[i] = max(c_idx_i, c_img_i)

  total_crops = int(crop_counts.sum())
  compact_u16 = np.empty((total_crops, n_patches, patch_dim), dtype=np.uint16)
  offset = 0
  for i in range(bsz):
    cnt = int(crop_counts[i])
    if cnt > 0:
      compact_u16[offset : offset + cnt] = images_u16[i, :cnt]
      offset += cnt

  payload: dict[str, Any] = {
      "inputs": np.asarray(batch["inputs"], dtype=np.int32),
      "inputs_position": np.asarray(batch["inputs_position"], dtype=np.int32),
      "inputs_segmentation": np.asarray(batch["inputs_segmentation"], dtype=np.int32),
      "targets": np.asarray(batch["targets"], dtype=np.int32),
      "targets_position": np.asarray(batch["targets_position"], dtype=np.int32),
      "targets_segmentation": np.asarray(batch["targets_segmentation"], dtype=np.int32),
      "images_compact_bf16_u16": compact_u16,
      "image_crop_counts": crop_counts,
      "pooled_patches_idx": np.asarray(pooled[:, :used_pooled], dtype=np.int32),
  }
  if "loss_weights" in batch and batch["loss_weights"] is not None:
    payload["loss_weights"] = np.asarray(batch["loss_weights"], dtype=np.float32)
  if "router_token_mask" in batch and batch["router_token_mask"] is not None:
    payload["router_token_mask"] = np.asarray(batch["router_token_mask"], dtype=np.int32)
  for k in _BIDIR_IMAGE_ATTN_KEYS:
    if k in batch and batch[k] is not None:
      payload[k] = np.asarray(batch[k], dtype=np.int32)
  if metadata is not None:
    payload["metadata_json"] = np.asarray(json.dumps(metadata))

  out_path = epath.Path(path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  path_str = os.fspath(out_path)
  if not path_str.startswith("gs://"):
    with builtins.open(path_str, "wb") as f:
      np.savez(f, **payload)
  else:
    buf = io.BytesIO()
    np.savez(buf, **payload)
    out_path.write_bytes(buf.getvalue())


_GCS_STORAGE_CLIENT: Any = None


def _get_gcs_storage_client() -> Any:
  global _GCS_STORAGE_CLIENT
  if _GCS_STORAGE_CLIENT is None:
    from google.cloud import storage  # pylint: disable=import-outside-toplevel

    _GCS_STORAGE_CLIENT = storage.Client()
  return _GCS_STORAGE_CLIENT


def _open_seekable_binary_stream(path_str: str) -> Any:
  if not path_str.startswith("gs://"):
    return builtins.open(path_str, "rb")
  rest = path_str[len("gs://") :]
  bucket_name, blob_name = rest.split("/", 1)
  return _get_gcs_storage_client().bucket(bucket_name).blob(blob_name).open("rb", chunk_size=8 * 1024 * 1024)


def _read_stored_npy_header(
    zf: zipfile.ZipFile, raw_f: Any, key: str
) -> Optional[Tuple[Tuple[int, ...], np.dtype, int]]:
  """Return ``(shape, dtype, data_offset)`` for an uncompressed ``ZIP_STORED`` ``.npy`` entry, or ``None``."""
  member_name = f"{key}.npy"
  if member_name not in zf.NameToInfo:
    return None
  info = zf.getinfo(member_name)
  if info.compress_type != zipfile.ZIP_STORED:
    return None
  for probe_cap in (4096, 65536):
    raw_f.seek(info.header_offset)
    probe = raw_f.read(min(info.file_size + 512, probe_cap))
    if len(probe) < 30 or probe[:4] != b"PK\x03\x04":
      return None
    fname_len, extra_len = struct.unpack_from("<HH", probe, 26)
    npy_start = 30 + fname_len + extra_len
    if npy_start >= len(probe):
      raw_f.seek(info.header_offset + npy_start)
      npy_bytes = raw_f.read(min(info.file_size, probe_cap))
    else:
      npy_bytes = probe[npy_start:]
    bio = io.BytesIO(npy_bytes)
    try:
      version = np_format.read_magic(bio)
      if version == (1, 0):
        shape, fortran, dtype = np_format.read_array_header_1_0(bio)
      elif version in ((2, 0), (3, 0)):
        shape, fortran, dtype = np_format.read_array_header_2_0(bio)
      else:
        return None
      if fortran or dtype.hasobject:
        return None
      return tuple(int(d) for d in shape), dtype, int(info.header_offset + npy_start + bio.tell())
    except EOFError:
      continue
  return None


def _read_contiguous_npy_rows(
    zf: zipfile.ZipFile, raw_f: Any, key: str, start: Optional[int], stop: Optional[int]
) -> Optional[np.ndarray]:
  meta = _read_stored_npy_header(zf, raw_f, key)
  if meta is None:
    return None
  shape, dtype, data_offset = meta
  if not shape:
    raw_f.seek(data_offset)
    buf = raw_f.read(dtype.itemsize)
    if len(buf) != dtype.itemsize:
      raise EOFError(f"Unexpected EOF reading scalar {key}.npy")
    return np.frombuffer(buf, dtype=dtype).reshape(()).copy()
  n0 = shape[0]
  s0, s1, step = slice(start, stop, 1).indices(n0)
  if step != 1:
    return None
  row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
  nbytes = max(0, s1 - s0) * row_bytes
  if nbytes == 0:
    return np.empty((0, *shape[1:]), dtype=dtype)
  raw_f.seek(data_offset + s0 * row_bytes)
  buf = bytearray(nbytes)
  mv = memoryview(buf)
  read_so_far = 0
  while read_so_far < nbytes:
    chunk = raw_f.read(nbytes - read_so_far)
    if not chunk:
      raise EOFError(f"Unexpected EOF reading slice [{s0}:{s1}] of {key}.npy")
    mv[read_so_far : read_so_far + len(chunk)] = chunk
    read_so_far += len(chunk)
  return np.frombuffer(buf, dtype=dtype).reshape((s1 - s0, *shape[1:]))


def _try_load_maxtext_batch_npz_seekable(
    path_str: str,
    *,
    max_crops_per_seq: int,
    max_pooled_patches_per_seq: int,
    mm_np_dtype: np.dtype,
    sl: slice,
    use_loss_weights: bool,
    include_router_token_mask: bool,
    include_bidir_image_attention: bool = False,
) -> Optional[dict[str, np.ndarray]]:
  """Fast byte-range reader for uncompressed ``.npz`` archives (avoids full-file download when slicing rows)."""
  if sl.step not in (None, 1):
    return None
  try:
    raw_f = _open_seekable_binary_stream(path_str)
  except Exception:  # pylint: disable=broad-except
    return None
  try:
    if not getattr(raw_f, "seekable", lambda: False)():
      return None
    with zipfile.ZipFile(raw_f, "r") as zf:
      inp_meta = _read_stored_npy_header(zf, raw_f, "inputs")
      if inp_meta is None or len(inp_meta[0]) != 2:
        return None
      full_bsz, _ = inp_meta[0]
      r_start, r_stop, _ = sl.indices(full_bsz)

      inputs_arr = _read_contiguous_npy_rows(zf, raw_f, "inputs", r_start, r_stop)
      if inputs_arr is None:
        return None
      inputs = np.asarray(inputs_arr, dtype=np.int32)
      bsz, seq_len = inputs.shape

      if "images_compact_bf16_u16.npy" in zf.NameToInfo:
        counts_raw = _read_contiguous_npy_rows(zf, raw_f, "image_crop_counts", None, None)
        compact_meta = _read_stored_npy_header(zf, raw_f, "images_compact_bf16_u16")
        if counts_raw is None or compact_meta is None or len(compact_meta[0]) != 3:
          return None
        all_counts = np.asarray(counts_raw, dtype=np.int64)
        n_patches, patch_dim = compact_meta[0][1], compact_meta[0][2]
        c_in = int(all_counts[r_start:r_stop].max()) if bsz > 0 else 0
        if c_in > int(max_crops_per_seq):
          raise ValueError(
              f"Saved batch {path_str} has {c_in} crops > config.olmo_max_crops_per_seq={max_crops_per_seq}."
          )
        images = np.zeros((bsz, int(max_crops_per_seq), n_patches, patch_dim), dtype=mm_np_dtype)
        if bsz > 0 and c_in > 0:
          offsets = np.zeros(len(all_counts) + 1, dtype=np.int64)
          np.cumsum(all_counts, out=offsets[1:])
          c_start = int(offsets[r_start])
          c_end = int(offsets[r_stop])
          sub_raw = _read_contiguous_npy_rows(zf, raw_f, "images_compact_bf16_u16", c_start, c_end)
          if sub_raw is None:
            return None
          sub_u16 = np.ascontiguousarray(sub_raw, dtype=np.uint16)
          sub_mm = sub_u16.view(jnp.dtype("bfloat16")).astype(mm_np_dtype, copy=False)
          local_off = 0
          for j in range(bsz):
            cnt = int(all_counts[r_start + j])
            if cnt > 0:
              images[j, :cnt] = sub_mm[local_off : local_off + cnt]
              local_off += cnt
      else:
        img_raw = _read_contiguous_npy_rows(zf, raw_f, "images_bf16_u16", r_start, r_stop)
        if img_raw is None:
          return None
        img_u16 = np.ascontiguousarray(img_raw, dtype=np.uint16)
        img_sub = img_u16.view(jnp.dtype("bfloat16")).astype(mm_np_dtype, copy=False)
        c_in, n_patches, patch_dim = img_sub.shape[1], img_sub.shape[2], img_sub.shape[3]
        if c_in > int(max_crops_per_seq):
          raise ValueError(
              f"Saved batch {path_str} has {c_in} crops > config.olmo_max_crops_per_seq={max_crops_per_seq}."
          )
        images = np.zeros((bsz, int(max_crops_per_seq), n_patches, patch_dim), dtype=mm_np_dtype)
        images[:, :c_in] = img_sub

      pooled_raw = _read_contiguous_npy_rows(zf, raw_f, "pooled_patches_idx", r_start, r_stop)
      if pooled_raw is None:
        return None
      pooled_sub = np.asarray(pooled_raw, dtype=np.int32)
      p_in, pool_size = pooled_sub.shape[1], pooled_sub.shape[2]
      if p_in > int(max_pooled_patches_per_seq):
        raise ValueError(
            f"Saved batch {path_str} has {p_in} pooled patches > "
            f"config.olmo_max_pooled_patches_per_seq={max_pooled_patches_per_seq}."
        )
      pooled_patches_idx = np.full((bsz, int(max_pooled_patches_per_seq), pool_size), -1, dtype=np.int32)
      pooled_patches_idx[:, :p_in] = pooled_sub

      in_pos = _read_contiguous_npy_rows(zf, raw_f, "inputs_position", r_start, r_stop)
      in_seg = _read_contiguous_npy_rows(zf, raw_f, "inputs_segmentation", r_start, r_stop)
      tgts = _read_contiguous_npy_rows(zf, raw_f, "targets", r_start, r_stop)
      tgt_pos = _read_contiguous_npy_rows(zf, raw_f, "targets_position", r_start, r_stop)
      tgt_seg_raw = _read_contiguous_npy_rows(zf, raw_f, "targets_segmentation", r_start, r_stop)
      if any(arr is None for arr in (in_pos, in_seg, tgts, tgt_pos, tgt_seg_raw)):
        return None
      targets_seg = np.asarray(tgt_seg_raw, dtype=np.int32)
      out: dict[str, np.ndarray] = {
          "inputs": inputs,
          "inputs_position": np.asarray(in_pos, dtype=np.int32),
          "inputs_segmentation": np.asarray(in_seg, dtype=np.int32),
          "targets": np.asarray(tgts, dtype=np.int32),
          "targets_position": np.asarray(tgt_pos, dtype=np.int32),
          "targets_segmentation": targets_seg,
          "images": images,
          "pooled_patches_idx": pooled_patches_idx,
      }
      if use_loss_weights:
        if "loss_weights.npy" in zf.NameToInfo:
          lw_raw = _read_contiguous_npy_rows(zf, raw_f, "loss_weights", r_start, r_stop)
          if lw_raw is None:
            return None
          out["loss_weights"] = np.asarray(lw_raw, dtype=np.float32)
        else:
          out["loss_weights"] = (targets_seg != 0).astype(np.float32)
      if include_router_token_mask:
        if "router_token_mask.npy" in zf.NameToInfo:
          rtm_raw = _read_contiguous_npy_rows(zf, raw_f, "router_token_mask", r_start, r_stop)
          if rtm_raw is None:
            return None
          out["router_token_mask"] = np.asarray(rtm_raw, dtype=np.int32)
        else:
          out["router_token_mask"] = np.ones((bsz, seq_len), dtype=np.int32)
      if include_bidir_image_attention:
        defaults = {
            "image_span_ids": np.zeros((bsz, seq_len), dtype=np.int32),
            "ssmax_positions": out["inputs_position"],
        }
        for k in _BIDIR_IMAGE_ATTN_KEYS:
          if f"{k}.npy" in zf.NameToInfo:
            arr_raw = _read_contiguous_npy_rows(zf, raw_f, k, r_start, r_stop)
            if arr_raw is None:
              return None
            out[k] = np.asarray(arr_raw, dtype=np.int32)
          else:
            out[k] = defaults[k]
      return out
  except ValueError:
    raise
  except Exception:  # pylint: disable=broad-except
    return None
  finally:
    raw_f.close()


def load_maxtext_batch_npz(
    path: str | os.PathLike[str] | epath.Path,
    *,
    max_crops_per_seq: int,
    max_pooled_patches_per_seq: int,
    dtype_mm: Any = jnp.bfloat16,
    row_slice: Optional[slice] = None,
    use_loss_weights: bool = True,
    include_router_token_mask: bool = True,
    include_bidir_image_attention: bool = False,
) -> dict[str, np.ndarray]:
  """Load a pre-exported ``.npz`` batch from local disk or GCS and pad vision arrays to config caps."""
  sl = row_slice if row_slice is not None else slice(None)
  mm_np_dtype = jnp.dtype(dtype_mm)
  p_obj = epath.Path(path)
  path_str = os.fspath(p_obj)
  fast_loaded = _try_load_maxtext_batch_npz_seekable(
      path_str,
      max_crops_per_seq=max_crops_per_seq,
      max_pooled_patches_per_seq=max_pooled_patches_per_seq,
      mm_np_dtype=mm_np_dtype,
      sl=sl,
      use_loss_weights=use_loss_weights,
      include_router_token_mask=include_router_token_mask,
      include_bidir_image_attention=include_bidir_image_attention,
  )
  if fast_loaded is not None:
    return fast_loaded
  npz_source: Any = path_str if not path_str.startswith("gs://") else io.BytesIO(p_obj.read_bytes())
  with np.load(npz_source, allow_pickle=False) as z:
    inputs = np.asarray(z["inputs"][sl], dtype=np.int32)
    bsz, seq_len = inputs.shape
    if "images_compact_bf16_u16" in z:
      all_counts = np.asarray(z["image_crop_counts"], dtype=np.int64)
      row_indices = list(range(*sl.indices(len(all_counts))))
      c_in = max((int(all_counts[r]) for r in row_indices), default=0)
      compact_arr = z["images_compact_bf16_u16"]
      n_patches, patch_dim = int(compact_arr.shape[1]), int(compact_arr.shape[2])
      if c_in > int(max_crops_per_seq):
        raise ValueError(
            f"Saved batch {path} has {c_in} crops > config.olmo_max_crops_per_seq={max_crops_per_seq}."
        )
      images = np.zeros((bsz, int(max_crops_per_seq), n_patches, patch_dim), dtype=mm_np_dtype)
      if bsz > 0 and c_in > 0:
        offsets = np.zeros(len(all_counts) + 1, dtype=np.int64)
        np.cumsum(all_counts, out=offsets[1:])
        if sl.step in (None, 1):
          c_start = int(offsets[row_indices[0]])
          c_end = int(offsets[row_indices[-1] + 1])
          sub_u16 = np.ascontiguousarray(compact_arr[c_start:c_end], dtype=np.uint16)
          sub_mm = sub_u16.view(jnp.dtype("bfloat16")).astype(mm_np_dtype, copy=False)
          local_off = 0
          for j, r in enumerate(row_indices):
            cnt = int(all_counts[r])
            if cnt > 0:
              images[j, :cnt] = sub_mm[local_off : local_off + cnt]
              local_off += cnt
        else:
          for j, r in enumerate(row_indices):
            cnt = int(all_counts[r])
            if cnt > 0:
              sub_u16 = np.ascontiguousarray(compact_arr[offsets[r] : offsets[r + 1]], dtype=np.uint16)
              images[j, :cnt] = sub_u16.view(jnp.dtype("bfloat16")).astype(mm_np_dtype, copy=False)
    else:
      img_u16 = np.ascontiguousarray(z["images_bf16_u16"][sl], dtype=np.uint16)
      img_sub = img_u16.view(jnp.dtype("bfloat16")).astype(mm_np_dtype, copy=False)
      c_in, n_patches, patch_dim = img_sub.shape[1], img_sub.shape[2], img_sub.shape[3]
      if c_in > int(max_crops_per_seq):
        raise ValueError(
            f"Saved batch {path} has {c_in} crops > config.olmo_max_crops_per_seq={max_crops_per_seq}."
        )
      images = np.zeros((bsz, int(max_crops_per_seq), n_patches, patch_dim), dtype=mm_np_dtype)
      images[:, :c_in] = img_sub

    pooled_sub = np.asarray(z["pooled_patches_idx"][sl], dtype=np.int32)
    p_in, pool_size = pooled_sub.shape[1], pooled_sub.shape[2]
    if p_in > int(max_pooled_patches_per_seq):
      raise ValueError(
          f"Saved batch {path} has {p_in} pooled patches > "
          f"config.olmo_max_pooled_patches_per_seq={max_pooled_patches_per_seq}."
      )
    pooled_patches_idx = np.full((bsz, int(max_pooled_patches_per_seq), pool_size), -1, dtype=np.int32)
    pooled_patches_idx[:, :p_in] = pooled_sub

    targets_seg = np.asarray(z["targets_segmentation"][sl], dtype=np.int32)
    out: dict[str, np.ndarray] = {
        "inputs": inputs,
        "inputs_position": np.asarray(z["inputs_position"][sl], dtype=np.int32),
        "inputs_segmentation": np.asarray(z["inputs_segmentation"][sl], dtype=np.int32),
        "targets": np.asarray(z["targets"][sl], dtype=np.int32),
        "targets_position": np.asarray(z["targets_position"][sl], dtype=np.int32),
        "targets_segmentation": targets_seg,
        "images": images,
        "pooled_patches_idx": pooled_patches_idx,
    }
    if use_loss_weights:
      if "loss_weights" in z:
        out["loss_weights"] = np.asarray(z["loss_weights"][sl], dtype=np.float32)
      else:
        out["loss_weights"] = (targets_seg != 0).astype(np.float32)
    if include_router_token_mask:
      if "router_token_mask" in z:
        out["router_token_mask"] = np.asarray(z["router_token_mask"][sl], dtype=np.int32)
      else:
        out["router_token_mask"] = np.ones((bsz, seq_len), dtype=np.int32)
    if include_bidir_image_attention:
      defaults = {
          "image_span_ids": np.zeros((bsz, seq_len), dtype=np.int32),
          "ssmax_positions": out["inputs_position"],
      }
      for k in _BIDIR_IMAGE_ATTN_KEYS:
        if k in z:
          out[k] = np.asarray(z[k][sl], dtype=np.int32)
        else:
          out[k] = defaults[k]
  return out


def _resolve_vision_caps(config) -> Tuple[int, int, int, int, int]:
  img_sz = config.image_size_for_vit
  img_h, img_w = tuple(img_sz) if isinstance(img_sz, (list, tuple)) else (int(img_sz), int(img_sz))
  patch = int(config.patch_size_for_vit)
  channels = int(config.num_channels_for_vit)
  n_patches = (img_h // patch) * (img_w // patch)
  patch_dim = channels * patch * patch
  pool_h, pool_w = (img_h // patch + 1) // 2, (img_w // patch + 1) // 2
  n_crops = int(getattr(config, "olmo_max_crops_per_seq", 64))
  n_pooled = (
      int(config.olmo_max_pooled_patches_per_seq)
      if int(getattr(config, "olmo_max_pooled_patches_per_seq", 0)) > 0
      else n_crops * pool_h * pool_w
  )
  pool_size = int(getattr(config, "olmo_connector_pool_size", 4))
  return n_crops, n_pooled, n_patches, patch_dim, pool_size


def build_olmo_core_mixture_loader(
    config_path: str | os.PathLike[str] | epath.Path,
    *,
    work_dir: str,
    shard_index: int = 0,
    shard_count: int = 1,
    path_remap_from: str = "",
    path_remap_to: str = "",
    global_batch_tokens: Optional[int] = None,
    pack_buffer_size: Optional[int] = None,
    num_workers: int = 0,
    batch_prefetch_depth: Optional[int] = None,
    processes: bool = False,
    prefetch_max_in_flight: Optional[int] = None,
    seed_offset: int = 0,
    dataset: Any = None,
) -> Tuple[Any, dict[str, Any]]:
  """Build a live ``OLMo-core`` ``MixtureDataLoader`` from a serialized experiment ``config.json``.

  ``dataset``: an already built ``MultimodalDatasetMixture`` of the same config (see
  :func:`build_olmo_core_mixture_dataset`), shared by the loaders of several ranks on one host instead of building the
  sources once per rank.
  """
  if path_remap_from and path_remap_to:
    install_path_remap_prefix(path_remap_from, path_remap_to)
  register_merged_mt_lc_shim()
  from olmo_core.data.multimodal.alignment import MultimodalMixtureConfig  # pylint: disable=import-outside-toplevel
  from olmo_core.data.multimodal.collator import MultimodalCollator  # pylint: disable=import-outside-toplevel
  from olmo_core.data.multimodal.mixture_data_loader import (  # pylint: disable=import-outside-toplevel
      MixtureDataLoader,
      MixtureDataLoaderConfig,
  )

  raw_cfg = json.loads(epath.Path(config_path).read_text())
  if path_remap_from and path_remap_to:
    raw_cfg = remap_paths_in_obj(raw_cfg, path_remap_from, path_remap_to)

  Path(work_dir).mkdir(parents=True, exist_ok=True)
  ds_dict = _set_work_dirs_recursive(dict(raw_cfg["dataset"]), work_dir)
  dl_dict = _set_work_dirs_recursive(dict(raw_cfg["data_loader"]), work_dir)
  if global_batch_tokens is not None:
    dl_dict["global_batch_size"] = int(global_batch_tokens)
  if pack_buffer_size is not None:
    dl_dict["pack_buffer_size"] = int(pack_buffer_size)
  if seed_offset:
    dl_dict["seed"] = int(dl_dict.get("seed", 0)) ^ int(seed_offset)
  # Inside a JAX host process the workers stay threads: a fork after the TPU runtime is up deadlocks. The producer
  # process of _ProducerNpzHostLoader (olmo_mm_producer.py) has no JAX runtime and asks for processes: OLMo-core
  # forks its batch producer from the caller and the example workers from that (start the ranks one at a time;
  # filelock refuses a fork while another thread holds a lock).
  use_processes = bool(processes) and int(num_workers) > 0
  dl_dict["prefetch_processes"] = use_processes
  dl_dict["batch_prefetch_process"] = use_processes
  seq_len_cfg = int(dl_dict.get("sequence_length") or 0)
  if int(num_workers) <= 0:
    dl_dict["prefetch_workers"] = 0
    dl_dict["batch_prefetch_depth"] = 0
  else:
    dl_dict["prefetch_workers"] = int(num_workers)
    if use_processes:
      default_depth = 2  # the batch producer process needs a depth above 0
    else:
      default_depth = 0 if seq_len_cfg >= 65536 else min(int(dl_dict.get("batch_prefetch_depth") or 1), 1)
    dl_dict["batch_prefetch_depth"] = (
        max(0, int(batch_prefetch_depth)) if batch_prefetch_depth is not None else default_depth
    )
    in_flight_cap = max(16, int(num_workers) * 4) if seq_len_cfg >= 65536 else max(32, int(num_workers) * 16)
    if prefetch_max_in_flight is not None:
      # The cap is per source group, and a prepared 256K example holds its decoded image patches: with fast process
      # workers the groups' in-flight examples filled a 404 GB host (2026-11-21). The producer sets this small.
      in_flight_cap = max(1, int(prefetch_max_in_flight))
    dl_dict["prefetch_max_in_flight"] = min(int(dl_dict.get("prefetch_max_in_flight") or in_flight_cap), in_flight_cap)

  dl_cfg = MixtureDataLoaderConfig.from_dict(dl_dict)
  if dataset is None:
    dataset = MultimodalMixtureConfig.from_dict(ds_dict).build()
  dp_world = int(shard_count)
  dp_rank = int(shard_index)
  if dp_world == 1 and dp_rank == 0:
    loader = dl_cfg.build(dataset)
  else:
    if (
        dl_cfg.sequence_length <= 0
        or dl_cfg.global_batch_size <= 0
        or dl_cfg.global_batch_size % (dl_cfg.sequence_length * dp_world) != 0
    ):
      raise ValueError(
          f"global_batch_size ({dl_cfg.global_batch_size}) must be a positive multiple of "
          f"sequence_length ({dl_cfg.sequence_length}) * shard_count ({dp_world})."
      )
    pad_token_id = dataset.tokenizer.pad_token_id
    if pad_token_id is None:
      pad_token_id = dataset.tokenizer.eos_token_id
    if pad_token_id is None:
      raise ValueError("Tokenizer in OLMo-core multimodal mixture must define pad_token_id or eos_token_id.")
    from olmo_core.nn.vision.molmo2_tokens import IM_PATCH_ID

    im_patch_id = getattr(getattr(dataset, "token_ids", None), "im_patch_id", IM_PATCH_ID)
    loader = MixtureDataLoader(
        dataset.datasets,
        dataset.weights,
        MultimodalCollator(
            pad_token_id=pad_token_id,
            pad_sequence_length=dl_cfg.sequence_length,
            batch_metadata=dl_cfg.batch_metadata,
            image_dtype=dl_cfg.image_dtype.as_pt() if dl_cfg.image_dtype is not None else None,
            compact_images=dl_cfg.compact_images,
            image_patch_token_id=im_patch_id,
        ),
        work_dir=dl_cfg.work_dir,
        global_batch_size=dl_cfg.global_batch_size,
        seed=dl_cfg.seed,
        epoch_instances=dl_cfg.epoch_instances,
        pack=dl_cfg.pack,
        pack_max_crops=dl_cfg.pack_max_crops,
        pack_buffer_size=dl_cfg.pack_buffer_size,
        pack_image_weight=dl_cfg.pack_image_weight,
        continuous_stream=dl_cfg.continuous_stream,
        est_tokens_per_example=dl_cfg.est_tokens_per_example,
        prefetch_workers=dl_cfg.prefetch_workers,
        prefetch_max_in_flight=dl_cfg.prefetch_max_in_flight,
        prefetch_processes=dl_cfg.prefetch_processes,
        defer_packed_image_copy=(
            False if dl_cfg.defer_packed_image_copy is None else dl_cfg.defer_packed_image_copy
        ),
        batch_prefetch_depth=dl_cfg.batch_prefetch_depth,
        batch_prefetch_process=dl_cfg.batch_prefetch_process,
        max_consecutive_data_errors=dl_cfg.max_consecutive_data_errors,
        max_total_data_errors=dl_cfg.max_total_data_errors,
        dp_world_size=dp_world,
        dp_rank=dp_rank,
        dataset_names=dataset.names,
        allow_legacy_state_without_dataset_fingerprints=(
            dl_cfg.allow_legacy_state_without_dataset_fingerprints
        ),
        source_groups=dl_cfg.source_groups,
        group_sequence_quotas=dl_cfg.group_sequence_quotas,
    )
  loader.reshuffle(epoch=1)
  return loader, raw_cfg


def build_olmo_core_mixture_dataset(
    config_path: str | os.PathLike[str] | epath.Path,
    *,
    work_dir: str,
    path_remap_from: str = "",
    path_remap_to: str = "",
) -> Any:
  """Build the ``MultimodalDatasetMixture`` of a serialized ``OLMo-core`` experiment config once (all ranks share it)."""
  # The image sources decode with these; without them OLMo-core's loader skips every image example as a data error
  # (up to max_total_data_errors) and the run silently trains on text only.
  import PIL  # pylint: disable=import-outside-toplevel,unused-import
  import torchvision  # pylint: disable=import-outside-toplevel,unused-import
  if path_remap_from and path_remap_to:
    install_path_remap_prefix(path_remap_from, path_remap_to)
  register_merged_mt_lc_shim()
  from olmo_core.data.multimodal.alignment import MultimodalMixtureConfig  # pylint: disable=import-outside-toplevel

  raw_cfg = json.loads(epath.Path(config_path).read_text())
  if path_remap_from and path_remap_to:
    raw_cfg = remap_paths_in_obj(raw_cfg, path_remap_from, path_remap_to)
  Path(work_dir).mkdir(parents=True, exist_ok=True)
  ds_dict = _set_work_dirs_recursive(dict(raw_cfg["dataset"]), work_dir)
  return MultimodalMixtureConfig.from_dict(ds_dict).build()


def resolve_olmo_mm_config_path(cfg_path: str) -> str:
  """``olmo_mm_config_path`` as given, or, when it is a relative path that does not exist, relative to MaxText's
  ``configs`` directory (configs shipped with MaxText, e.g. ``olmo/olmo_mm/<run>_config.json``)."""
  if not cfg_path or "://" in cfg_path or os.path.isabs(cfg_path) or os.path.exists(cfg_path):
    return cfg_path
  from maxtext import configs as _configs  # pylint: disable=import-outside-toplevel

  candidate = os.path.join(os.path.dirname(os.path.abspath(_configs.__file__)), cfg_path)
  return candidate if os.path.exists(candidate) else cfg_path


def write_source_subset_config(cfg_path: str, keep_sources: List[str], out_dir: str) -> str:
  """``olmo_mm_keep_sources``: a copy of the OLMo-core config at ``cfg_path`` whose ``dataset`` keeps only the named
  sources (in their original order), with ``target_loss_mass`` and ``mean_loss_weight`` cut to the same names.
  Written to ``out_dir`` and returned; the loader (in-process or producer) then reads it like any config.

  The images-off arm of a multimodal run: keep only the text source(s), everything else (loader seed, packing, the
  text sources' own settings, the model with its vision tower) unchanged. OLMo-core sets the sampling weights from
  ``target_loss_mass / mean_loss_weight``, so the kept sources keep their relative shares.
  """
  raw_cfg = json.loads(epath.Path(cfg_path).read_text())
  ds = raw_cfg["dataset"]
  sources = ds.get("sources") or {}
  missing = [name for name in keep_sources if name not in sources]
  if missing:
    raise ValueError(f"olmo_mm_keep_sources: {missing} not among the config's sources {list(sources)}.")
  keep = [name for name in sources if name in set(keep_sources)]
  ds["sources"] = {name: sources[name] for name in keep}
  for key in ("target_loss_mass", "mean_loss_weight"):
    if isinstance(ds.get(key), dict) and ds[key]:
      ds[key] = {name: ds[key][name] for name in keep if name in ds[key]}
  dropped = [name for name in sources if name not in set(keep)]
  Path(out_dir).mkdir(parents=True, exist_ok=True)
  digest = hashlib.sha256(json.dumps(raw_cfg, sort_keys=True).encode()).hexdigest()[:12]
  out_path = os.path.join(out_dir, f"olmo_mm_config_keep_{digest}.json")
  tmp = f"{out_path}.tmp{os.getpid()}"
  with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(raw_cfg, fh, indent=2)
  os.replace(tmp, out_path)
  max_logging.log(
      f"olmo_mm_keep_sources: training {keep} of {cfg_path}; dropped {len(dropped)} source(s) {dropped}; "
      f"config written to {out_path}"
  )
  return out_path


def host_loaded_global_rows(global_mesh, global_batch_size_to_load: int, max_target_length: int) -> List[int]:
  """Global batch rows this host loads, in local batch order.

  ``multihost_dataloading._form_global_array`` splits the local batch over ``global_mesh.local_devices`` in order and
  lays the global array out on ``P(mesh.axis_names)``; this is the inverse map (as ``hf_data_processing``'s
  ``local_rows_trained``).
  """
  sharding = jax.sharding.NamedSharding(global_mesh, jax.sharding.PartitionSpec(global_mesh.axis_names))
  indices = sharding.devices_indices_map((int(global_batch_size_to_load), int(max_target_length)))
  rows: List[int] = []
  for d in global_mesh.local_devices:
    rows += list(range(*indices[d][0].indices(int(global_batch_size_to_load))))
  return rows


class _PreExportedNpzHostLoader:
  """Per-host iterable yielding slices of pre-exported ``batch_XXXXX.npz`` global batches."""

  _include_bidir_image_attention: bool = False

  def __init__(
      self,
      *,
      batches_dir: str,
      shard_index: int,
      shard_count: int,
      per_host_batch: int,
      max_crops_per_seq: int,
      max_pooled_patches_per_seq: int,
      dtype_mm: Any,
      use_loss_weights: bool,
      initial_batch_step: int = 0,
      include_bidir_image_attention: bool = False,
  ):
    root = epath.Path(batches_dir)
    if not root.exists():
      raise FileNotFoundError(f"olmo_mm_batches_dir does not exist: {batches_dir}")
    files = sorted(p for p in root.iterdir() if p.name.endswith(".npz"))
    if not files:
      raise ValueError(f"No .npz batch files found in olmo_mm_batches_dir={batches_dir}")
    self._files = files
    self._row_slice = slice(shard_index * per_host_batch, (shard_index + 1) * per_host_batch)
    self._max_crops = int(max_crops_per_seq)
    self._max_pooled = int(max_pooled_patches_per_seq)
    self._dtype_mm = dtype_mm
    self._use_loss_weights = bool(use_loss_weights)
    self._include_bidir_image_attention = bool(include_bidir_image_attention)
    self._step = int(initial_batch_step)
    self._shard_count = int(shard_count)
    self._per_host_batch = int(per_host_batch)
    self._cache_sliced = os.environ.get("OLMO_MM_CACHE_SLICED_NPZ", "0") == "1" and len(self._files) <= 32
    self._sliced_cache: dict[int, dict[str, np.ndarray]] = {}

  def __iter__(self):
    return self

  def __next__(self) -> dict[str, np.ndarray]:
    file_idx = self._step % len(self._files)
    path = self._files[file_idx]
    self._step += 1
    if self._cache_sliced and file_idx in self._sliced_cache:
      return self._sliced_cache[file_idx]
    batch = load_maxtext_batch_npz(
        path,
        max_crops_per_seq=self._max_crops,
        max_pooled_patches_per_seq=self._max_pooled,
        dtype_mm=self._dtype_mm,
        row_slice=self._row_slice,
        use_loss_weights=self._use_loss_weights,
        include_router_token_mask=True,
        include_bidir_image_attention=self._include_bidir_image_attention,
    )
    if batch["inputs"].shape[0] != self._per_host_batch:
      raise ValueError(
          f"Batch {path} yielded {batch['inputs'].shape[0]} rows for slice {self._row_slice}, "
          f"expected per_host_batch={self._per_host_batch} (shard_count={self._shard_count})."
      )
    if self._cache_sliced:
      self._sliced_cache[file_idx] = batch
    return batch


class _LiveMixtureHostLoader:
  """Per-host iterable wrapping ``OLMo-core`` ``MixtureDataLoader`` and converting batches on the fly."""

  _include_bidir_image_attention: bool = False

  def __init__(
      self,
      *,
      config_path: str,
      work_dir: str,
      shard_index: int,
      shard_count: int,
      per_host_batch: int,
      max_target_length: int,
      max_crops_per_seq: int,
      max_pooled_patches_per_seq: int,
      n_patches_per_crop: int,
      patch_dim: int,
      pool_size: int,
      dtype_mm: Any,
      reset_positions_on_segment: bool,
      padding_input_token_id: int,
      use_loss_weights: bool,
      path_remap_from: str,
      path_remap_to: str,
      num_workers: int,
      seed_offset: int = 0,
      initial_batch_step: int = 0,
      row_slice: Optional[slice] = None,
      dataset: Any = None,
      batch_hash_steps: int = 0,
      processes: bool = False,
      batch_prefetch_depth: Optional[int] = None,
      prefetch_max_in_flight: Optional[int] = None,
      pack_buffer_size: Optional[int] = None,
      include_bidir_image_attention: bool = False,
  ):
    # olmo_mm_batch_hash_steps: log OLMo-core batch hashes of this rank's batches 1..batch_hash_steps.
    self._rank = int(shard_index)
    self._batch_step = int(initial_batch_step)
    self._batch_hash_steps = int(batch_hash_steps)
    # Rows of each rank batch this host keeps (None: all). See OLMO_MM_LOADER_WORLD in _make_mm_loader_for_host.
    self._row_slice = row_slice
    global_batch_tokens = int(per_host_batch) * int(shard_count) * int(max_target_length)
    self._loader, raw_cfg = build_olmo_core_mixture_loader(
        config_path,
        work_dir=work_dir,
        shard_index=shard_index,
        shard_count=shard_count,
        path_remap_from=path_remap_from,
        path_remap_to=path_remap_to,
        global_batch_tokens=global_batch_tokens,
        pack_buffer_size=pack_buffer_size,
        num_workers=num_workers,
        batch_prefetch_depth=batch_prefetch_depth,
        processes=processes,
        prefetch_max_in_flight=prefetch_max_in_flight,
        seed_offset=seed_offset,
        dataset=dataset,
    )
    tm_pad_id = raw_cfg.get("train_module", {}).get("padding_input_token_id")
    if int(padding_input_token_id) >= 0:
      self._padding_input_token_id = int(padding_input_token_id)
    elif tm_pad_id is not None:
      self._padding_input_token_id = int(tm_pad_id)
    else:
      self._padding_input_token_id = -1

    self._max_target_length = int(max_target_length)
    self._max_crops = int(max_crops_per_seq)
    self._max_pooled = int(max_pooled_patches_per_seq)
    self._n_patches = int(n_patches_per_crop)
    self._patch_dim = int(patch_dim)
    self._pool_size = int(pool_size)
    self._dtype_mm = dtype_mm
    self._reset_positions = bool(reset_positions_on_segment)
    self._use_loss_weights = bool(use_loss_weights)
    self._include_bidir_image_attention = bool(include_bidir_image_attention)

    self._iter = iter(self._loader)
    for _ in range(int(initial_batch_step)):
      try:
        next(self._iter)
      except StopIteration:
        self._loader.reshuffle()
        self._iter = iter(self._loader)
        next(self._iter)

  def __iter__(self):
    return self

  def __next__(self) -> dict[str, np.ndarray]:
    try:
      raw_batch = next(self._iter)
    except StopIteration:
      self._loader.reshuffle()
      self._iter = iter(self._loader)
      raw_batch = next(self._iter)
    self._batch_step += 1
    maybe_log_olmo_core_batch_hash(raw_batch, step=self._batch_step, rank=self._rank, max_step=self._batch_hash_steps)
    out = olmo_core_batch_to_maxtext_batch(
        raw_batch,
        max_target_length=self._max_target_length,
        max_crops_per_seq=self._max_crops,
        max_pooled_patches_per_seq=self._max_pooled,
        n_patches_per_crop=self._n_patches,
        patch_dim=self._patch_dim,
        pool_size=self._pool_size,
        dtype_mm=self._dtype_mm,
        reset_positions_on_segment=self._reset_positions,
        padding_input_token_id=self._padding_input_token_id,
        use_loss_weights=self._use_loss_weights,
        include_router_token_mask=True,
        include_bidir_image_attention=self._include_bidir_image_attention,
    )
    if self._row_slice is not None:
      rank_rows = next(iter(out.values())).shape[0]
      for name, arr in out.items():
        if arr.shape[0] != rank_rows:
          raise ValueError(f"OLMO_MM_LOADER_WORLD: {name} has {arr.shape[0]} rows, expected {rank_rows}.")
      out = {name: np.ascontiguousarray(arr[self._row_slice]) for name, arr in out.items()}
    return out


class _ProducerNpzHostLoader:
  """This host's batches from producer processes (olmo_mm_producer.py), one per loader rank, that run the live
  loader with process workers and write compact ``.npz`` files into a local directory; see that module for why.
  Started here with fork and exec (``python -m``), so they have no TPU runtime. One producer per rank keeps each
  forked worker's inherited heap to one rank's state (host memory: four ranks in one producer reached 370 GB
  with 64 workers). Each step reads one file per rank (the next step's on a thread, so the reads overlap the
  step), concatenates them in rank order and deletes them. ``OLMO_MM_PRODUCER=1`` selects this loader."""

  _include_bidir_image_attention: bool = False

  def __init__(
      self,
      *,
      spec: dict[str, Any],
      per_host_batch: int,
      max_crops_per_seq: int,
      max_pooled_patches_per_seq: int,
      dtype_mm: Any,
      use_loss_weights: bool,
      include_bidir_image_attention: bool = False,
  ):
    import concurrent.futures  # pylint: disable=import-outside-toplevel
    import subprocess  # pylint: disable=import-outside-toplevel
    import time  # pylint: disable=import-outside-toplevel

    self._time = time
    self._subprocess = subprocess
    self._env = dict(os.environ)
    self._env["JAX_PLATFORMS"] = "cpu"
    self._env.pop("OLMO_MM_PRODUCER", None)
    self._dirs, self._specs, self._procs = [], [], []
    for rank in spec["ranks"]:
      rank_dir = os.path.join(spec["out_dir"], f"rank_{int(rank)}")
      os.makedirs(rank_dir, exist_ok=True)
      for name in os.listdir(rank_dir):  # a previous attempt's files
        if name.endswith(".npz") or name.endswith(".tmp"):
          os.remove(os.path.join(rank_dir, name))
      rank_spec = dict(spec, ranks=[int(rank)], out_dir=rank_dir)
      spec_path = os.path.join(rank_dir, "spec.json")
      with builtins.open(spec_path, "w", encoding="utf-8") as f:
        json.dump(rank_spec, f)
      self._dirs.append(rank_dir)
      self._specs.append(spec_path)
    # OLMO_MM_PRODUCER_LAZY=1: start the producers at the first batch request, after the checkpoint load and the
    # compile, instead of here. Their memory (about 70 GiB of workers and in-flight examples for four ranks, plus
    # the page cache of what they read) then never overlaps the training process's start-up peak (about 200 GiB a
    # host at 256K, 2026-11-21). Costs the producers' own start-up (about 13 minutes) at step 0.
    self._lazy = os.environ.get("OLMO_MM_PRODUCER_LAZY", "0") == "1"
    if not self._lazy:
      self._start()
    self._step = int(spec.get("start_step", 0))
    self._per_host_batch = int(per_host_batch)
    self._max_crops = int(max_crops_per_seq)
    self._max_pooled = int(max_pooled_patches_per_seq)
    self._dtype_mm = dtype_mm
    self._use_loss_weights = bool(use_loss_weights)
    self._include_bidir_image_attention = bool(include_bidir_image_attention)
    self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    self._pending = None

  def _start(self) -> None:
    for spec_path in self._specs:
      self._procs.append(
          self._subprocess.Popen(  # pylint: disable=consider-using-with
              [sys.executable, "-m", "maxtext.input_pipeline.olmo_mm_producer", "--spec", spec_path], env=self._env
          )
      )

  def _load_rank(self, i: int, step: int) -> dict[str, np.ndarray]:
    path = os.path.join(self._dirs[i], f"batch_{step:07d}.npz")
    while not os.path.exists(path):
      rc = self._procs[i].poll()
      if rc is not None:
        raise RuntimeError(f"olmo_mm producer for {self._dirs[i]} exited with code {rc} before batch {step} (see its log)")
      self._time.sleep(0.05)
    batch = load_maxtext_batch_npz(
        path,
        max_crops_per_seq=self._max_crops,
        max_pooled_patches_per_seq=self._max_pooled,
        dtype_mm=self._dtype_mm,
        row_slice=None,
        use_loss_weights=self._use_loss_weights,
        include_router_token_mask=True,
        include_bidir_image_attention=self._include_bidir_image_attention,
    )
    os.remove(path)
    return batch

  def _load(self, step: int) -> dict[str, np.ndarray]:
    parts = [self._load_rank(i, step) for i in range(len(self._dirs))]
    if any(set(p) != set(parts[0]) for p in parts):
      raise ValueError("producer rank batches have different fields")
    batch = {name: np.concatenate([p[name] for p in parts], axis=0) for name in parts[0]}
    if batch["inputs"].shape[0] != self._per_host_batch:
      raise ValueError(f"producer batch {step} has {batch['inputs'].shape[0]} rows, expected {self._per_host_batch}")
    return batch

  def __iter__(self):
    return self

  def __next__(self) -> dict[str, np.ndarray]:
    if self._pending is None:
      if not self._procs:
        self._start()
      self._pending = self._pool.submit(self._load, self._step)
    batch = self._pending.result()
    self._step += 1
    self._pending = self._pool.submit(self._load, self._step)
    return batch


class _MultiRankHostLoader:
  """One host reading several consecutive loader ranks; its batch is their batches concatenated in rank order."""

  def __init__(self, loaders):
    import concurrent.futures  # pylint: disable=import-outside-toplevel

    self._loaders = list(loaders)
    self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(self._loaders))

  def __iter__(self):
    return self

  def __next__(self) -> dict[str, np.ndarray]:
    parts = [f.result() for f in [self._pool.submit(next, loader) for loader in self._loaders]]
    if any(set(p) != set(parts[0]) for p in parts):
      raise ValueError("OLMO_MM_LOADER_WORLD: rank batches have different fields.")
    return {name: np.concatenate([p[name] for p in parts], axis=0) for name in parts[0]}


class _TrainedRowsHostLoader:
  """A host's local batch when ``per_device_batch_size < 1``: only rows the loss trains on carry data.

  With a fractional per-device batch every device still loads rows, and the train step keeps the first
  ``global_batch_size_to_train_on`` rows of the global batch (``pre_train/train.py`` ``loss_fn``; with gradient
  accumulation the micro-batches interleave rows, so the trained rows are still ``[0, global_batch_size_to_train_on)``).
  Those trained rows are the batch of a ``loader_world``-rank ``OLMo-core`` run (default: one rank per trained row,
  i.e. the GPU run's ranks when it ran one sequence per rank): global row ``r`` is row ``r % rows_per_rank`` of rank
  ``r // rows_per_rank``. Each host builds the loaders of the ranks whose rows it holds and fills its other rows
  with zeros (the loss slices them off), so the ``OLMo-core`` stream advances by exactly one global batch per step.
  """

  def __init__(self, local_rows: List[int], cutoff: int, rows_per_rank: int, rank_loaders: dict):
    import concurrent.futures  # pylint: disable=import-outside-toplevel

    self._local_rows = list(local_rows)
    self._cutoff = int(cutoff)
    self._rows_per_rank = int(rows_per_rank)
    self._ranks = sorted(rank_loaders)
    self._loaders = dict(rank_loaders)
    self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(self._ranks)))

  def __iter__(self):
    return self

  def __next__(self) -> dict[str, np.ndarray]:
    futures = {rank: self._pool.submit(next, self._loaders[rank]) for rank in self._ranks}
    parts = {rank: f.result() for rank, f in futures.items()}
    template = parts[self._ranks[0]]
    if any(set(p) != set(template) for p in parts.values()):
      raise ValueError("olmo_mm: rank batches have different fields.")
    out = {}
    for name, ref in template.items():
      fill = -1 if name == "pooled_patches_idx" else 0
      arr = np.full((len(self._local_rows),) + ref.shape[1:], fill, dtype=ref.dtype)
      for i, row in enumerate(self._local_rows):
        if row < self._cutoff:
          rank, offset = divmod(row, self._rows_per_rank)
          src = parts[rank][name]
          if src.shape[0] != self._rows_per_rank:
            raise ValueError(f"olmo_mm: rank {rank} {name} has {src.shape[0]} rows, expected {self._rows_per_rank}.")
          arr[i] = src[offset]
      out[name] = arr
    return out


# --------------------------------------------------------------------------------------------------------------------
# Prepacked text stream + interleaved image rows (OLMO_MM_TEXT_NPZ_DIR): the Small multimodal SFT ablation.
#
# Text comes from a prepacked global-batch stream (``step00001.npz`` ...; H263's reader contract: ``input_ids`` and
# target-coordinate ``label_mask`` ``[R, L]``, ``doc_lens_flat`` + ``doc_lens_offsets[R + 1]`` or JSON ``doc_lens[R]``),
# read row by row in file order: text row ``t`` is row ``t % R`` of file ``t // R + 1``. Image sequences come from
# OLMo-core's MixtureDataLoader over an image-only mixture (``olmo_mm_config_path``), one loader rank per trained row.
# ``ImageSlotSchedule`` decides which trained slots hold an image sequence; every other slot takes the next text row.
# With ``OLMO_MM_IMAGE_ROWS=0`` the run trains exactly the text stream's steps (step k = file k), so the text-only arm
# and the image arm see the same text rows in the same order and differ only in the image slots.
# --------------------------------------------------------------------------------------------------------------------


class ImageSlotSchedule:
  """Image slots of a run with ``rows`` trained rows per step, ``steps`` steps and ``image_rows`` image sequences.

  Slot ``g = (step - 1) * rows + row`` (``step`` 1-based, ``row`` in ``[0, rows)``) holds an image sequence iff
  ``floor((g + 1) N / T) > floor(g N / T)`` with ``N = image_rows``, ``T = rows * steps`` (evenly spread, exact
  integer arithmetic). Text slot ``g`` takes text row ``g - floor(g N / T)``.
  """

  def __init__(self, rows: int, steps: int, image_rows: int):
    self.rows, self.steps, self.image_rows = int(rows), int(steps), int(image_rows)
    self.total = self.rows * self.steps
    if self.rows <= 0 or self.steps <= 0 or not 0 <= self.image_rows < self.total:
      raise ValueError(f"ImageSlotSchedule: bad rows={rows} steps={steps} image_rows={image_rows}")
    self.text_rows = self.total - self.image_rows

  def slot(self, step: int, row: int) -> int:
    return (int(step) - 1) * self.rows + int(row)

  def images_before(self, g: int) -> int:
    return (int(g) * self.image_rows) // self.total

  def is_image(self, g: int) -> bool:
    return self.images_before(int(g) + 1) > self.images_before(g)

  def text_index(self, g: int) -> int:
    return int(g) - self.images_before(g)

  def image_count_before_step(self, row: int, step: int) -> int:
    """Image slots at ``row`` in steps ``1 .. step - 1`` (the image sequences rank ``row`` has served)."""
    return sum(1 for s in range(1, int(step)) if self.is_image(self.slot(s, row)))


class PrepackedTextRows:
  """Random access to the rows of a prepacked ``step#####.npz`` stream (small LRU cache of decoded files)."""

  def __init__(self, root: str, cache_files: int = 4):
    self._root = epath.Path(root)
    first = self._path(1)
    if first is None:
      raise FileNotFoundError(f"OLMO_MM_TEXT_NPZ_DIR={root}: no step00001.npz")
    self.rows_per_file = int(self._load(1)["input_ids"].shape[0])
    self._cache: dict[int, dict[str, Any]] = {}
    self._order: List[int] = []
    self._cache_files = int(cache_files)

  def _path(self, step: int):
    for name in (f"step{step:05d}.npz", f"step{step:04d}.npz"):
      p = self._root / name
      if p.exists():
        return p
    return None

  def _load(self, step: int) -> dict[str, Any]:
    path = self._path(step)
    if path is None:
      raise FileNotFoundError(f"OLMO_MM_TEXT_NPZ_DIR: no file for step {step} under {self._root}")
    z = np.load(io.BytesIO(path.read_bytes()), allow_pickle=False)
    input_ids = np.asarray(z["input_ids"])
    n_rows = input_ids.shape[0]
    if "doc_lens" in z.files:
      doc_lens = [np.asarray(json.loads(str(s)), dtype=np.int64) for s in z["doc_lens"]]
    else:
      flat, off = np.asarray(z["doc_lens_flat"]), np.asarray(z["doc_lens_offsets"])
      doc_lens = [flat[off[r] : off[r + 1]].astype(np.int64) for r in range(n_rows)]
    return {"input_ids": input_ids, "label_mask": np.asarray(z["label_mask"]).astype(bool), "doc_lens": doc_lens,
            "path": str(path)}

  def file(self, step: int) -> dict[str, Any]:
    if step not in self._cache:
      self._cache[step] = self._load(step)
      self._order.append(step)
      while len(self._order) > self._cache_files:
        self._cache.pop(self._order.pop(0), None)
    return self._cache[step]

  def row(self, t: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, int]:
    """Text row ``t`` (0-based): ``(input_ids, label_mask, doc_lens, file path, row in file)``."""
    step, r = divmod(int(t), self.rows_per_file)
    f = self.file(step + 1)
    return f["input_ids"][r], f["label_mask"][r], f["doc_lens"][r], f["path"], r


REPLAY_EOS_ID, REPLAY_IM_START_ID = 100257, 100264  # <|endoftext|>, <|im_start|> (dolma2 / Olmo 3.5 tokenizer)


def replay_eos_label_mask(input_ids: np.ndarray, label_mask: np.ndarray, doc_lens: np.ndarray) -> Tuple[np.ndarray, int]:
  """H270's replay end-token fix for one prepacked TEXT row (``olmo_mm_text_replay_eos_mask``): untrain the final
  token of every document that does not start with ``<|im_start|>`` and ends in a trained ``<|endoftext|>``.

  The rows' documents are whole (``doc_lens``), so a document's last token is its real end. Chat documents start with
  ``<|im_start|>`` and keep every target; in the C16 stream the others are the long-context replay documents
  (allenai/olmo-post-training-ledger experiments/h270). Applied to text rows only, by the loader that reads them, so
  image rows are never touched whatever their first token. ``label_mask`` is in token coordinates (``label_mask[i]``:
  token ``i`` is trained). Returns the new mask and the number of targets it dropped.
  """
  ids = np.asarray(input_ids)
  mask = np.asarray(label_mask).astype(bool).copy()
  dropped, start = 0, 0
  for n in np.asarray(doc_lens, dtype=np.int64):
    n = int(n)
    if n <= 0:
      continue
    end = start + n - 1
    if n >= 2 and ids[start] != REPLAY_IM_START_ID and ids[end] == REPLAY_EOS_ID and mask[end]:
      mask[end] = False
      dropped += 1
    start += n
  return mask, dropped


def prepacked_row_to_olmo_core_batch(input_ids: np.ndarray, label_mask: np.ndarray, doc_lens: np.ndarray) -> dict:
  """One prepacked row as a 1-row OLMo-core text batch (as ``sft_numpy_cache.instance_to_example`` builds one).

  ``label_mask[i]``: token ``i`` is trained (predicted at ``i - 1``), so ``labels[i] = input_ids[i + 1]`` where
  ``label_mask[i + 1]``. ``document_ids`` number the documents of ``doc_lens``; positions after them are padding
  (``document_ids = -1``, ``router_token_mask = False``, no loss).
  """
  ids = np.asarray(input_ids).astype(np.int64)
  mask = np.asarray(label_mask).astype(bool)
  dl = np.asarray(doc_lens, dtype=np.int64)
  dl = dl[dl > 0]
  n = int(ids.shape[0])
  used = int(dl.sum())
  if used > n:
    raise ValueError(f"prepacked row: doc_lens sum {used} > row length {n}")
  if mask[used:].any() or (used > 0 and mask[0]):
    raise ValueError("prepacked row: a padding position or position 0 is marked as a label")
  labels = np.full(n, -100, dtype=np.int64)
  labels[:-1] = np.where(mask[1:], ids[1:], -100)
  doc = np.full(n, -1, dtype=np.int64)
  doc[:used] = np.repeat(np.arange(len(dl), dtype=np.int64), dl)
  rtm = np.zeros(n, dtype=bool)
  rtm[:used] = True
  return {
      "input_ids": ids[None, :],
      "labels": labels[None, :],
      "loss_masks": (labels >= 0).astype(np.float32)[None, :],
      "document_ids": doc[None, :],
      "router_token_mask": rtm[None, :],
  }


def _maxtext_batch_hash(arrays: dict[str, np.ndarray]) -> dict[str, str]:
  """sha256 of every key of a converted MaxText row batch; ``images`` over its used crops only (the rest are zero
  padding whose count is fixed by the config), so image rows hash their real pixels cheaply."""
  out: dict[str, str] = {}
  total = hashlib.sha256()
  for key in sorted(arrays):
    arr = arrays[key]
    if key == "images" and "pooled_patches_idx" in arrays:
      pooled = arrays["pooled_patches_idx"]
      n_patch = int(arr.shape[2]) if arr.ndim >= 3 else 1
      used = int(pooled.max()) // n_patch + 1 if pooled.size and int(pooled.max()) >= 0 else 0
      arr = arr[:, :used]
    data = np.ascontiguousarray(arr).tobytes()
    out[key] = hashlib.sha256(data).hexdigest()[:16]
    total.update(key.encode())
    total.update(str(arr.shape).encode())
    total.update(data)
  out["all"] = total.hexdigest()
  return out


class _PrepackedMixedHostLoader:
  """A host's local batch: prepacked text rows and scheduled image rows in its trained slots, zeros elsewhere."""

  def __init__(
      self,
      *,
      local_rows: List[int],
      cutoff: int,
      text: PrepackedTextRows,
      schedule: ImageSlotSchedule,
      image_loader_for_rank,  # callable(rank, consumed) -> iterator of 1-row MaxText batches, or None
      next_step: int,
      convert_kwargs: dict,
      host: int,
      hash_steps: int,
      replay_eos_mask: bool = False,
  ):
    self._local_rows = list(local_rows)
    self._cutoff = int(cutoff)
    self._text = text
    self._schedule = schedule
    self._step = int(next_step)
    self._convert_kwargs = dict(convert_kwargs)
    self._host = int(host)
    self._hash_steps = int(hash_steps)
    self._replay_eos_mask = bool(replay_eos_mask)
    if schedule.rows != self._cutoff:
      raise ValueError(f"OLMO_MM_TEXT_NPZ_DIR: schedule rows {schedule.rows} != trained rows {self._cutoff}")
    self._image_loaders = {}
    trained = sorted({r for r in self._local_rows if r < self._cutoff})
    if schedule.image_rows > 0:
      if image_loader_for_rank is None:
        raise ValueError("OLMO_MM_IMAGE_ROWS > 0 needs olmo_mm_config_path (an image-only OLMo-core mixture)")
      # Build the host's rank loaders concurrently: on a resume each replays every image row its rank already drew
      # (next() over the OLMo-core loader), so a sequential build costs the sum over ranks. Each rank's loader is
      # independent (its own shard of the stream and its own workers), so building them in parallel changes no row.
      consumed = {r: schedule.image_count_before_step(r, self._step) for r in trained}
      if len(trained) > 1:
        import concurrent.futures  # pylint: disable=import-outside-toplevel

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(trained)) as pool:
          futures = {r: pool.submit(image_loader_for_rank, r, consumed[r]) for r in trained}
          self._image_loaders = {r: futures[r].result() for r in trained}
      else:
        self._image_loaders = {r: image_loader_for_rank(r, consumed[r]) for r in trained}
    self._template = None
    self._pool = None

  def __iter__(self):
    return self

  def _text_row(self, t: int) -> Tuple[dict, str]:
    ids, mask, doc_lens, path, r = self._text.row(t)
    if self._replay_eos_mask:  # text rows only: image rows never reach this method
      mask, _ = replay_eos_label_mask(ids, mask, doc_lens)
    batch = prepacked_row_to_olmo_core_batch(ids, mask, doc_lens)
    out = olmo_core_batch_to_maxtext_batch(batch, **self._convert_kwargs)
    return out, f"text:{t}={os.path.basename(path)}#{r}"

  def __next__(self) -> dict[str, np.ndarray]:
    step = self._step
    if step > self._schedule.steps:
      raise StopIteration
    rows: List[Optional[dict]] = []
    desc: List[str] = []
    # This step's image rows are drawn from their ranks' loaders concurrently.
    image_rows = [r for r in self._local_rows if r < self._cutoff and self._schedule.is_image(self._schedule.slot(step, r))]
    if image_rows and self._pool is None:
      import concurrent.futures  # pylint: disable=import-outside-toplevel
      self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(self._image_loaders)))
    pending = {r: self._pool.submit(next, self._image_loaders[r]) for r in image_rows}
    for row in self._local_rows:
      if row >= self._cutoff:
        rows.append(None)
        continue
      g = self._schedule.slot(step, row)
      if row in pending:
        arrays = pending[row].result()
        rows.append(arrays)
        desc.append(f"{row}:image")
      else:
        arrays, d = self._text_row(self._schedule.text_index(g))
        rows.append(arrays)
        desc.append(f"{row}:{d}")
    template = next((r for r in rows if r is not None), None)
    if template is None:
      if self._template is None:
        # A host with no trained row: one blank text row as the template.
        self._template, _ = self._text_row(0)
      template = self._template
    out = {}
    for name, ref in template.items():
      fill = -1 if name == "pooled_patches_idx" else 0
      arr = np.full((len(self._local_rows),) + ref.shape[1:], fill, dtype=ref.dtype)
      for i, r in enumerate(rows):
        if r is not None:
          if set(r) != set(template):
            raise ValueError("OLMO_MM_TEXT_NPZ_DIR: text and image rows have different fields")
          arr[i] = r[name][0]
      out[name] = arr
    if desc:
      line = f"SMALLMM-ROWS step={step} host={self._host} " + " ".join(desc)
      if self._hash_steps < 0 or step <= self._hash_steps:
        trained = [i for i, row in enumerate(self._local_rows) if row < self._cutoff]
        hashes = _maxtext_batch_hash({k: v[trained] for k, v in out.items()})
        line += " hash=" + json.dumps(hashes, sort_keys=True)
      max_logging.log(line)
    self._step += 1
    return out


def _make_prepacked_mixed_loader(config, *, global_mesh, global_load: int, resumed_step: int, caps: tuple):
  """``OLMO_MM_TEXT_NPZ_DIR`` mode (see ``_PrepackedMixedHostLoader``)."""
  n_crops, n_pooled, n_patches, patch_dim, pool_size = caps
  text_dir = os.environ["OLMO_MM_TEXT_NPZ_DIR"].strip()
  image_rows = int(os.environ.get("OLMO_MM_IMAGE_ROWS", "0") or 0)
  steps = int(os.environ.get("OLMO_MM_SCHEDULE_STEPS", "0") or 0) or int(config.steps)
  cutoff = int(config.global_batch_size_to_train_on)
  schedule = ImageSlotSchedule(cutoff, steps, image_rows)
  expected_text = int(os.environ.get("OLMO_MM_TEXT_ROWS", "0") or 0)
  if expected_text and expected_text != schedule.text_rows:
    raise ValueError(
        f"OLMO_MM_TEXT_ROWS={expected_text} but {steps} steps x {cutoff} rows - {image_rows} image rows "
        f"= {schedule.text_rows} text rows"
    )
  text = PrepackedTextRows(text_dir)
  last_file = (schedule.text_rows - 1) // text.rows_per_file + 1
  if text._path(last_file) is None:  # pylint: disable=protected-access
    raise FileNotFoundError(f"OLMO_MM_TEXT_NPZ_DIR: the run needs files up to step{last_file:05d}.npz")
  local_rows = host_loaded_global_rows(global_mesh, global_load, config.max_target_length)
  use_loss_weights = bool(getattr(config, "olmo_use_loss_weights", False))
  include_bidir_image_attention = bool(getattr(config, "olmo_bidirectional_image_attention", False))
  # One padding input id for text and image rows in both arms (the image mixture's train_module value, else EOS).
  padding_input_token_id = int(getattr(config, "olmo_mm_padding_input_token_id", -1))
  if padding_input_token_id < 0:
    padding_input_token_id = int(os.environ.get("OLMO_MM_PADDING_INPUT_ID", "100257"))
  convert_kwargs = dict(
      max_target_length=int(config.max_target_length),
      max_crops_per_seq=n_crops,
      max_pooled_patches_per_seq=n_pooled,
      n_patches_per_crop=n_patches,
      patch_dim=patch_dim,
      pool_size=pool_size,
      dtype_mm=config.dtype_mm,
      reset_positions_on_segment=bool(getattr(config, "olmo_reset_positions_on_segment", True)),
      padding_input_token_id=padding_input_token_id,
      use_loss_weights=use_loss_weights,
      include_router_token_mask=True,
      include_bidir_image_attention=include_bidir_image_attention,
  )
  cfg_path = resolve_olmo_mm_config_path((getattr(config, "olmo_mm_config_path", "") or "").strip())
  image_loader_for_rank = None
  if image_rows > 0:
    if not cfg_path:
      raise ValueError("OLMO_MM_IMAGE_ROWS > 0 needs olmo_mm_config_path (an image-only OLMo-core mixture)")
    raw = json.loads(epath.Path(cfg_path).read_text())
    for name, src in raw["dataset"]["sources"].items():
      if "numpy_dir" in src or "SftNumpyCache" in str(src.get("_CLASS_", "")):
        raise ValueError(f"OLMO_MM_TEXT_NPZ_DIR: the image mixture {cfg_path} has a text source {name!r}")
    work_dir = (getattr(config, "olmo_mm_work_dir", "") or "/tmp/olmo_mm_work").strip()
    remap_from = getattr(config, "olmo_path_remap_from", "") or ""
    remap_to = getattr(config, "olmo_path_remap_to", "") or ""
    dataset = build_olmo_core_mixture_dataset(
        cfg_path, work_dir=work_dir, path_remap_from=remap_from, path_remap_to=remap_to
    )

    def image_loader_for_rank(rank, consumed):  # pylint: disable=function-redefined
      return _LiveMixtureHostLoader(
          config_path=cfg_path,
          work_dir=work_dir,
          shard_index=rank,
          shard_count=cutoff,
          per_host_batch=1,
          max_target_length=config.max_target_length,
          max_crops_per_seq=n_crops,
          max_pooled_patches_per_seq=n_pooled,
          n_patches_per_crop=n_patches,
          patch_dim=patch_dim,
          pool_size=pool_size,
          dtype_mm=config.dtype_mm,
          reset_positions_on_segment=convert_kwargs["reset_positions_on_segment"],
          padding_input_token_id=padding_input_token_id,
          use_loss_weights=use_loss_weights,
          path_remap_from=remap_from,
          path_remap_to=remap_to,
          num_workers=int(getattr(config, "olmo_mm_num_workers", 0)),
          initial_batch_step=consumed,
          dataset=dataset,
          batch_hash_steps=int(getattr(config, "olmo_mm_batch_hash_steps", 0) or 0),
          include_bidir_image_attention=include_bidir_image_attention,
      )

  next_step = int(resumed_step) + int(os.environ.get("OLMO_MM_RESUME_STEP_OFFSET", "0") or 0) + 1
  max_logging.log(
      f"OLMo MM prepacked text + image rows: text={text_dir} ({text.rows_per_file} rows/file) image_rows={image_rows} "
      f"steps={steps} trained rows/step={cutoff} text rows={schedule.text_rows} (files 1..{last_file}) "
      f"images={cfg_path or '-'} host={jax.process_index()} loads global rows {local_rows} next_step={next_step}"
  )
  return _PrepackedMixedHostLoader(
      local_rows=local_rows,
      cutoff=cutoff,
      text=text,
      schedule=schedule,
      image_loader_for_rank=image_loader_for_rank,
      next_step=next_step,
      convert_kwargs=convert_kwargs,
      host=jax.process_index(),
      hash_steps=int(os.environ.get("OLMO_MM_ROW_HASH_STEPS", "-1")),
      replay_eos_mask=bool(getattr(config, "olmo_mm_text_replay_eos_mask", False)),
  )


def _make_mm_loader_for_host(
    config,
    *,
    process_indices: List[int],
    is_eval: bool = False,
    global_mesh=None,
):
  this_proc = jax.process_index()
  shard_index = process_indices.index(this_proc)
  shard_count = len(process_indices)

  global_load = config.global_batch_size_to_load_eval if is_eval else config.global_batch_size_to_load
  num_procs = jax.process_count()
  per_host_batch = global_load // num_procs
  if per_host_batch * num_procs != global_load:
    raise ValueError(f"global_batch_size_to_load={global_load} is not divisible by jax.process_count()={num_procs}")

  n_crops, n_pooled, n_patches, patch_dim, pool_size = _resolve_vision_caps(config)
  use_loss_weights = bool(getattr(config, "olmo_use_loss_weights", False))
  include_bidir_image_attention = bool(getattr(config, "olmo_bidirectional_image_attention", False))
  resumed_step = 0 if is_eval else _detect_resumed_step(config)
  batch_hash_steps = 0 if is_eval else int(getattr(config, "olmo_mm_batch_hash_steps", 0) or 0)

  if (os.environ.get("OLMO_MM_TEXT_NPZ_DIR") or "").strip() and not is_eval:
    if global_mesh is None:
      raise ValueError("OLMO_MM_TEXT_NPZ_DIR needs the global mesh (trained-row layout).")
    return _make_prepacked_mixed_loader(
        config,
        global_mesh=global_mesh,
        global_load=global_load,
        resumed_step=resumed_step,
        caps=(n_crops, n_pooled, n_patches, patch_dim, pool_size),
    )

  batches_dir = (getattr(config, "olmo_mm_batches_dir", "") or "").strip()
  cfg_path = resolve_olmo_mm_config_path((getattr(config, "olmo_mm_config_path", "") or "").strip())
  keep_sources = [str(name) for name in (getattr(config, "olmo_mm_keep_sources", None) or [])]
  if keep_sources and not batches_dir:
    if not cfg_path:
      raise ValueError("olmo_mm_keep_sources needs olmo_mm_config_path.")
    cfg_path = write_source_subset_config(
        cfg_path, keep_sources, (getattr(config, "olmo_mm_work_dir", "") or "/tmp/olmo_mm_work").strip()
    )
  if batches_dir:
    max_logging.log(
        f"OLMo MM pre-exported batch loader: dir={batches_dir} shard={shard_index}/{shard_count} "
        f"per_host_batch={per_host_batch} seq={config.max_target_length} crops={n_crops} pooled={n_pooled} "
        f"resumed_step={resumed_step}"
    )
    return _PreExportedNpzHostLoader(
        batches_dir=batches_dir,
        shard_index=shard_index,
        shard_count=shard_count,
        per_host_batch=per_host_batch,
        max_crops_per_seq=n_crops,
        max_pooled_patches_per_seq=n_pooled,
        dtype_mm=config.dtype_mm,
        use_loss_weights=use_loss_weights,
        initial_batch_step=resumed_step,
        include_bidir_image_attention=include_bidir_image_attention,
    )

  if not cfg_path:
    raise ValueError(
        "When dataset_type=olmo_mm, set either config.olmo_mm_batches_dir (pre-exported .npz batches) "
        "or config.olmo_mm_config_path (OLMo-core multimodal config.json)."
    )

  cutoff = int(config.global_batch_size_to_train_on if not is_eval else config.micro_batch_size_to_eval_on)
  if global_mesh is not None and cutoff < global_load:
    # per_device_batch_size < 1: only rows [0, cutoff) of each loaded global batch are trained (see
    # _TrainedRowsHostLoader). OLMO_MM_LOADER_WORLD=W (default: cutoff) is the OLMo-core run's rank count.
    loader_world = int(os.environ.get("OLMO_MM_LOADER_WORLD", "0") or 0) or cutoff
    if cutoff % loader_world != 0:
      raise ValueError(f"OLMO_MM_LOADER_WORLD={loader_world} must divide the trained rows per step ({cutoff}).")
    rows_per_rank = cutoff // loader_world
    local_rows = host_loaded_global_rows(global_mesh, global_load, config.max_target_length)
    if len(local_rows) != per_host_batch:
      raise ValueError(f"olmo_mm: host holds {len(local_rows)} rows of the loaded batch, expected {per_host_batch}.")
    ranks = sorted({row // rows_per_rank for row in local_rows if row < cutoff})
    if not ranks:
      raise ValueError(f"olmo_mm: host {this_proc} was chosen to load data but holds no trained row.")
    work_dir = (getattr(config, "olmo_mm_work_dir", "") or "/tmp/olmo_mm_work").strip()
    remap_from = getattr(config, "olmo_path_remap_from", "") or ""
    remap_to = getattr(config, "olmo_path_remap_to", "") or ""
    max_logging.log(
        f"OLMo MM live MixtureDataLoader (trained rows): config={cfg_path} work_dir={work_dir} host={this_proc} "
        f"loads global rows {local_rows} (trained: rows < {cutoff}); OLMo-core ranks {ranks} of {loader_world}, "
        f"{rows_per_rank} row(s) each; seq={config.max_target_length} crops={n_crops} pooled={n_pooled} "
        f"resumed_step={resumed_step}"
    )
    dataset = build_olmo_core_mixture_dataset(
        cfg_path, work_dir=work_dir, path_remap_from=remap_from, path_remap_to=remap_to
    )
    rank_loaders = {
        rank: _LiveMixtureHostLoader(
            config_path=cfg_path,
            work_dir=work_dir,
            shard_index=rank,
            shard_count=loader_world,
            per_host_batch=rows_per_rank,
            max_target_length=config.max_target_length,
            max_crops_per_seq=n_crops,
            max_pooled_patches_per_seq=n_pooled,
            n_patches_per_crop=n_patches,
            patch_dim=patch_dim,
            pool_size=pool_size,
            dtype_mm=config.dtype_mm,
            reset_positions_on_segment=bool(getattr(config, "olmo_reset_positions_on_segment", True)),
            padding_input_token_id=int(getattr(config, "olmo_mm_padding_input_token_id", -1)),
            use_loss_weights=use_loss_weights,
            path_remap_from=remap_from,
            path_remap_to=remap_to,
            num_workers=int(getattr(config, "olmo_mm_num_workers", 0)),
            seed_offset=0x1F1F1F1F if is_eval else 0,
            initial_batch_step=resumed_step,
            dataset=dataset,
            batch_hash_steps=batch_hash_steps,
            include_bidir_image_attention=include_bidir_image_attention,
        )
        for rank in ranks
    }
    return _TrainedRowsHostLoader(local_rows, cutoff, rows_per_rank, rank_loaders)

  # OLMO_MM_LOADER_WORLD=W: read the batches a W-rank run draws (the loader's order is a function of its seed,
  # rank and world size, and each rank packs its own stream), in the same row order.
  # W < hosts: host h reads rank h // k of W, k = hosts / W, and keeps its k-th of that rank's rows. For recipes
  #   whose group_sequence_quotas are multiples of the GPU run's rank count but not of the host count.
  # W > hosts: host h reads the r = W / hosts ranks h*r .. h*r+r-1, each for per_host_batch / r rows. For stages
  #   where each loading host carries several of the GPU run's one-sequence ranks (256K mid-training).
  row_slice = None
  host_ranks = None
  loader_world = int(os.environ.get("OLMO_MM_LOADER_WORLD", "0") or 0)
  if loader_world > 0 and loader_world != shard_count:
    if shard_count % loader_world == 0:
      hosts_per_rank = shard_count // loader_world
      row_start = (shard_index % hosts_per_rank) * per_host_batch
      row_slice = slice(row_start, row_start + per_host_batch)
      max_logging.log(
          f"OLMO_MM_LOADER_WORLD={loader_world}: host shard {shard_index}/{shard_count} reads rank "
          f"{shard_index // hosts_per_rank}/{loader_world}, rows {row_start}:{row_start + per_host_batch} of "
          f"{per_host_batch * hosts_per_rank}."
      )
      shard_index, shard_count, per_host_batch = shard_index // hosts_per_rank, loader_world, per_host_batch * hosts_per_rank
    elif loader_world % shard_count == 0 and per_host_batch % (loader_world // shard_count) == 0:
      ranks_per_host = loader_world // shard_count
      host_ranks = [shard_index * ranks_per_host + j for j in range(ranks_per_host)]
      max_logging.log(
          f"OLMO_MM_LOADER_WORLD={loader_world}: host shard {shard_index}/{shard_count} reads ranks "
          f"{host_ranks[0]}..{host_ranks[-1]} of {loader_world}, {per_host_batch // ranks_per_host} rows each."
      )
      shard_count, per_host_batch = loader_world, per_host_batch // ranks_per_host
    else:
      raise ValueError(
          f"OLMO_MM_LOADER_WORLD={loader_world} must divide the host count {shard_count}, or be a multiple of it "
          f"whose ranks-per-host divides per_host_batch={per_host_batch}."
      )

  work_dir = (getattr(config, "olmo_mm_work_dir", "") or "/tmp/olmo_mm_work").strip()
  max_logging.log(
      f"OLMo MM live MixtureDataLoader: config={cfg_path} work_dir={work_dir} shard={shard_index}/{shard_count} "
      f"per_host_batch={per_host_batch} seq={config.max_target_length} crops={n_crops} pooled={n_pooled} "
      f"resumed_step={resumed_step}"
  )
  def build_live(rank):
    return _LiveMixtureHostLoader(
      row_slice=row_slice,
      config_path=cfg_path,
      work_dir=work_dir,
      shard_index=rank,
      shard_count=shard_count,
      per_host_batch=per_host_batch,
      max_target_length=config.max_target_length,
      max_crops_per_seq=n_crops,
      max_pooled_patches_per_seq=n_pooled,
      n_patches_per_crop=n_patches,
      patch_dim=patch_dim,
      pool_size=pool_size,
      dtype_mm=config.dtype_mm,
      reset_positions_on_segment=bool(getattr(config, "olmo_reset_positions_on_segment", True)),
      padding_input_token_id=int(getattr(config, "olmo_mm_padding_input_token_id", -1)),
      use_loss_weights=use_loss_weights,
      path_remap_from=getattr(config, "olmo_path_remap_from", "") or "",
      path_remap_to=getattr(config, "olmo_path_remap_to", "") or "",
      num_workers=int(getattr(config, "olmo_mm_num_workers", 0)),
      seed_offset=0x1F1F1F1F if is_eval else 0,
      initial_batch_step=resumed_step,
      batch_hash_steps=batch_hash_steps,
      include_bidir_image_attention=include_bidir_image_attention,
    )

  if os.environ.get("OLMO_MM_PRODUCER", "0") == "1":
    # The live loader in a producer process with process workers (olmo_mm_producer.py); this process only reads
    # its files. The training process does not build the loader, so the loading hosts reach the checkpoint load's
    # barrier with the others.
    ranks = [shard_index] if host_ranks is None else list(host_ranks)
    base = os.environ.get("OLMO_MM_PRODUCER_DIR", "/dev/shm/olmo_mm_batches")
    spec = {
        "out_dir": os.path.join(base, "eval" if is_eval else "train"),
        "ranks": ranks,
        "ahead": int(os.environ.get("OLMO_MM_PRODUCER_AHEAD", "4")),
        "start_step": resumed_step,
        "live_kwargs": dict(
            config_path=cfg_path,
            work_dir=work_dir,
            shard_count=shard_count,
            per_host_batch=per_host_batch,
            max_target_length=int(config.max_target_length),
            max_crops_per_seq=n_crops,
            max_pooled_patches_per_seq=n_pooled,
            n_patches_per_crop=n_patches,
            patch_dim=patch_dim,
            pool_size=pool_size,
            dtype_mm=str(jnp.dtype(config.dtype_mm)),
            reset_positions_on_segment=bool(getattr(config, "olmo_reset_positions_on_segment", True)),
            padding_input_token_id=int(getattr(config, "olmo_mm_padding_input_token_id", -1)),
            use_loss_weights=use_loss_weights,
            path_remap_from=getattr(config, "olmo_path_remap_from", "") or "",
            path_remap_to=getattr(config, "olmo_path_remap_to", "") or "",
            num_workers=int(os.environ.get("OLMO_MM_PRODUCER_WORKERS", "48")),
            processes=True,
            batch_prefetch_depth=int(os.environ.get("OLMO_MM_PRODUCER_DEPTH", "2")),
            prefetch_max_in_flight=int(os.environ.get("OLMO_MM_PRODUCER_IN_FLIGHT", "4")),
            # The packer's buffer of prepared examples, each with its decoded image patches at 256K; the GPU
            # config's 1,536 a rank is sized for one rank per GPU on a 2 TB node. Unset: the config's value.
            pack_buffer_size=(
                int(os.environ["OLMO_MM_PRODUCER_PACK_BUFFER"]) if os.environ.get("OLMO_MM_PRODUCER_PACK_BUFFER") else None
            ),
            seed_offset=0x1F1F1F1F if is_eval else 0,
            initial_batch_step=resumed_step,
            row_slice=[row_slice.start, row_slice.stop] if row_slice is not None else None,
            # MM-BATCH-HASH lines are written by the producer process (same stdout as the trainer's).
            batch_hash_steps=batch_hash_steps,
            include_bidir_image_attention=include_bidir_image_attention,
        ),
    }
    max_logging.log(
        f"OLMo MM producer process: ranks {ranks} of {shard_count}, {spec['live_kwargs']['num_workers']} process "
        f"workers a rank, {spec['ahead']} batches ahead in {spec['out_dir']}"
    )
    return _ProducerNpzHostLoader(
        spec=spec,
        per_host_batch=len(ranks) * per_host_batch,
        max_crops_per_seq=n_crops,
        max_pooled_patches_per_seq=n_pooled,
        dtype_mm=config.dtype_mm,
        use_loss_weights=use_loss_weights,
        include_bidir_image_attention=include_bidir_image_attention,
    )
  if host_ranks is None:
    return build_live(shard_index)
  return _MultiRankHostLoader([build_live(rank) for rank in host_ranks])


def make_olmo_mm_train_iterator(config, global_mesh, process_indices):
  """Train iterator for ``dataset_type=olmo_mm``."""
  loader = _make_mm_loader_for_host(config, process_indices=process_indices, is_eval=False, global_mesh=global_mesh)
  return multihost_dataloading.MultiHostDataLoadIterator(
      loader,
      global_mesh,
      config.generate_padding_batch_train,
      expansion_loading_factor_for_grain=-1,
  )


def make_olmo_mm_eval_iterator(config, global_mesh, process_indices):
  """Eval iterator for ``dataset_type=olmo_mm``."""
  loader = _make_mm_loader_for_host(config, process_indices=process_indices, is_eval=True, global_mesh=global_mesh)
  return multihost_dataloading.MultiHostDataLoadIterator(
      loader,
      global_mesh,
      config.generate_padding_batch_eval,
      expansion_loading_factor_for_grain=-1,
  )
