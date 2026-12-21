"""Write the image-only OLMo-core mixture config for the Small multimodal SFT (OLMO_MM_TEXT_NPZ_DIR mode).

Starts from the Tiny H231 config (``olmo35_mmsft_4n_emo256k_config.json``: stage-2 v1 sources, loader settings), drops
the text source, and sets each image source's target loss mass from OLMo-core #942's stage-2 v1 dose rule at the
requested image-token dose (``olmo35_sft_mm_v1.expected_examples`` x ``MEAN_LOSS_WEIGHTS``, anchors at fixed tokens),
renormalized over the image sources. Also prints the schedule numbers (image rows, steps, loss share) for a text
stream of ``--text-rows`` rows with ``--text-supervised`` supervised tokens.

Usage: python make_small_mm_image_config.py --dose 1.55e9 --rows 16 --text-rows 129216 \
         --text-supervised 7575051137 --seed 34521 --out olmo35_small_mmsft_images_s2v1_1p55b.json
Needs OLMo-core #942 importable (``olmo_core.data.multimodal.mixtures.olmo35_sft_mm_v1``).

``--mixture v4`` (OLMo-core ``jasonr/olmo35-mmsft-v4``, ``olmo35_sft_mm_v4``) builds every source from
``olmo35_sft_mm_v4.build_source_config`` instead of the Tiny config's v1 sources (the v1 sources v4 keeps serialize
identically), with the same loss-mass rule (``expected_examples`` x ``MEAN_LOSS_WEIGHTS``). ``--data-root`` points the
sources that have a copy in the v4 data tree at it (``olmo35_sft_mm_v4.data_root_overrides``).
``--allow-placeholder-means`` stands in the median v1 measurement for v4 sources not measured yet; the output then
says PLACEHOLDER and must not be launched. ``--tokenizer-revision`` replaces the Tiny config's revision (C18 used
03c29652a9d74902fe9d39bc0ad211748c7e7ae6, edited into its config by hand).
"""

import argparse
import inspect
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
TINY = os.path.join(HERE, "olmo35_mmsft_4n_emo256k_config.json")
TEXT_SOURCE = "text_sft"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--dose", type=float, required=True, help="image-data tokens (packed positions) over the run")
  ap.add_argument("--rows", type=int, default=16, help="trained rows per step")
  ap.add_argument("--seq", type=int, default=65536)
  ap.add_argument("--text-rows", type=int, required=True, help="text rows the run trains (prepacked stream)")
  ap.add_argument("--text-supervised", type=int, required=True, help="their supervised tokens (loss mass)")
  ap.add_argument("--pack-fill", type=float, default=0.95)
  ap.add_argument("--seed", type=int, default=34521)
  ap.add_argument("--work-dir", default="/tmp/olmo_mm_work")
  ap.add_argument("--out", required=True)
  ap.add_argument("--mixture", choices=("v1", "v4"), default="v1", help="OLMo-core stage-2 image mixture")
  ap.add_argument("--variant", default="base",
                  help="v4: olmo35_sft_mm_v4 variant (base = H306's v4; hires = H309's 24-crop document/OCR draws)")
  ap.add_argument("--data-root", default=None, help="v4: root of the copied v4 data tree (default: loader defaults)")
  ap.add_argument("--allow-placeholder-means", action="store_true",
                  help="v4: median v1 means for unmeasured sources (output marked PLACEHOLDER, not for launch)")
  ap.add_argument("--tokenizer-revision", default=None, help="replace the Tiny config's tokenizer_revision")
  args = ap.parse_args()
  if args.variant != "base" and args.mixture != "v4":
    raise SystemExit("--variant applies to --mixture v4 only")

  raw = json.load(open(TINY))
  ds = raw["dataset"]
  if args.tokenizer_revision is not None:
    ds["tokenizer_revision"] = args.tokenizer_revision
  placeholders = []
  if args.mixture == "v1":
    if args.data_root is not None or args.allow_placeholder_means:
      raise SystemExit("--data-root and --allow-placeholder-means are v4 options")
    from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v1 as v1  # pylint: disable=import-outside-toplevel

    examples = v1.expected_examples(args.dose)
    names = [n for n in ds["sources"] if n != TEXT_SOURCE]
    if set(names) != set(examples):
      raise SystemExit(f"source mismatch: config {sorted(set(names) ^ set(examples))}")
    mass = {n: examples[n] * v1.MEAN_LOSS_WEIGHTS[n] for n in names}
    total_mass = sum(mass.values())
    ds["sources"] = {n: ds["sources"][n] for n in names}
    ds["target_loss_mass"] = {n: mass[n] / total_mass for n in names}
    ds["mean_loss_weight"] = {n: ds["mean_loss_weight"][n] for n in names}
  else:
    from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v1 as v1  # pylint: disable=import-outside-toplevel
    from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v4 as v4  # pylint: disable=import-outside-toplevel

    # Older OLMo-core commits have no variants; the base variant keeps their calls unchanged.
    vkw = {} if args.variant == "base" else {"variant": args.variant}
    # Share variants (OLMo-core token_shares) may change shares and add sources.
    share_variant = bool(vkw) and "variant" in inspect.signature(v4.expected_examples).parameters
    names = list(v4.token_shares(args.variant)) if share_variant else list(v4.SOURCES)
    if vkw:
      mean_tokens, mean_loss = v4.mean_tokens(args.variant), v4.mean_loss_weights(args.variant)
    else:
      mean_tokens, mean_loss = dict(v4.MEAN_TOKENS), dict(v4.MEAN_LOSS_WEIGHTS)
    placeholders = [n for n in names if n not in mean_tokens or n not in mean_loss]
    if placeholders and not args.allow_placeholder_means:
      raise SystemExit(f"{len(placeholders)} v4 sources have no measured means: {placeholders}")
    for n in placeholders:
      mean_tokens.setdefault(n, statistics.median(v1.MEAN_TOKENS.values()))
      mean_loss.setdefault(n, statistics.median(v1.MEAN_LOSS_WEIGHTS.values()))
    examples = v4.expected_examples(args.dose, mean_tokens=mean_tokens, **(vkw if share_variant else {}))
    mass = {n: examples[n] * mean_loss[n] for n in names}
    total_mass = sum(mass.values())
    ds["sources"] = {
        n: v4.build_source_config(n, max_sequence_length=args.seq, data_root=args.data_root, **vkw).as_config_dict()
        for n in names
    }
    ds["target_loss_mass"] = {n: mass[n] / total_mass for n in names}
    ds["mean_loss_weight"] = {n: mean_loss[n] for n in names}
  dl = raw["data_loader"]
  dl["global_batch_size"] = args.rows * args.seq
  dl["seed"] = args.seed
  dl["work_dir"] = args.work_dir

  image_rows = args.dose / (args.seq * args.pack_fill)
  image_rows = int(math.ceil(image_rows / args.rows) * args.rows)  # whole steps' worth, so steps are integral
  # U = ceil((T + I) / R) and image slots R x U - T, so the loader's check (steps x rows - image rows = text rows)
  # holds when T is not a multiple of R; the extra slots (< R) are image rows past the dose.
  steps = -(-(args.text_rows + image_rows) // args.rows)
  dose_rows, image_rows = image_rows, steps * args.rows - args.text_rows
  share = total_mass / (total_mass + args.text_supervised)
  note = (
      "Image-only stage-2 v1 mixture for OLMO_MM_TEXT_NPZ_DIR runs (text from a prepacked stream). Generated by "
      "make_small_mm_image_config.py from olmo35_mmsft_4n_emo256k_config.json; only dataset, data_loader and "
      "train_module.padding_input_token_id are read."
  )
  if args.mixture == "v4":
    note = note.replace("stage-2 v1 mixture", "stage-2 v4 mixture (olmo35_sft_mm_v4)")
    note += f" Sources built by olmo35_sft_mm_v4.build_source_config (data_root={args.data_root})."
    if vkw:
      note += f" Variant {args.variant!r}."
    if placeholders:
      note = (f"PLACEHOLDER - NOT FOR LAUNCH: {len(placeholders)} sources use the median v1 mean tokens and loss "
              f"weight, not measurements: {', '.join(placeholders)}. " + note)
  out = {
      "_note": note,
      "schedule": {
          "image_dose_tokens": args.dose,
          "image_examples": sum(examples.values()),
          "image_loss_mass": total_mass,
          "text_rows": args.text_rows,
          "text_supervised_tokens": args.text_supervised,
          "image_dose_rows": dose_rows,
          "image_rows": image_rows,
          "steps_text_matched": steps,
          "image_loss_share": share,
          "OLMO_MM_IMAGE_ROWS": image_rows,
          "OLMO_MM_SCHEDULE_STEPS": steps,
          "OLMO_MM_TEXT_ROWS": args.text_rows,
      },
      "dataset": ds,
      "data_loader": dl,
      "train_module": {"padding_input_token_id": raw["train_module"]["padding_input_token_id"]},
  }
  with open(args.out, "w") as f:
    json.dump(out, f, indent=1)
  print(json.dumps(out["schedule"], indent=1))


if __name__ == "__main__":
  main()
