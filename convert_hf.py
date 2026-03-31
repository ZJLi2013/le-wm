"""Download LeWM checkpoints from Hugging Face and convert to eval-compatible format.

The eval.py script expects serialized JEPA objects (`*_object.ckpt`) produced by
`torch.save(model, path)`. Hugging Face model repos store weights-only checkpoints
(`weights.pt`) alongside architecture metadata (`config.json`).

This script bridges the two: it downloads from HF, reconstructs the JEPA model,
loads the weights, and saves the full object checkpoint that eval.py can consume.

Usage:
    # Convert all available tasks
    python convert_hf.py

    # Convert specific tasks
    python convert_hf.py --tasks pusht tworooms
"""

import argparse
import json
import os
import sys

import torch
import stable_pretraining as spt
from huggingface_hub import hf_hub_download

from jepa import JEPA
from module import ARPredictor, Embedder, MLP

HF_REPOS = {
    "pusht": {
        "repo": "quentinll/lewm-pusht",
        "output_dir": "pusht",
    },
    "tworooms": {
        "repo": "quentinll/lewm-tworooms",
        "output_dir": "two-room",
    },
    "cube": {
        "repo": "quentinll/lewm-cube",
        "output_dir": "cube",
    },
    "reacher": {
        "repo": "quentinll/lewm-reacher",
        "output_dir": "reacher",
    },
}


def build_model_from_config(cfg: dict) -> JEPA:
    """Reconstruct a JEPA model from a HuggingFace config.json."""
    enc_cfg = cfg["encoder"]
    encoder = spt.backbone.utils.vit_hf(
        enc_cfg["scale"],
        patch_size=enc_cfg["patch_size"],
        image_size=enc_cfg["image_size"],
        pretrained=False,
        use_mask_token=False,
    )

    predictor = ARPredictor(**cfg["predictor"])
    action_encoder = Embedder(**cfg["action_encoder"])
    projector = MLP(**cfg["projector"], norm_fn=torch.nn.BatchNorm1d)
    pred_proj = MLP(**cfg["pred_proj"], norm_fn=torch.nn.BatchNorm1d)

    return JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=pred_proj,
    )


def convert_task(task: str, cache_dir: str) -> None:
    info = HF_REPOS[task]
    repo_id = info["repo"]
    output_dir = os.path.join(cache_dir, info["output_dir"])

    print(f"\n=== {task} ({repo_id}) ===")

    config_path = hf_hub_download(repo_id=repo_id, filename="config.json")
    weights_path = hf_hub_download(repo_id=repo_id, filename="weights.pt")

    with open(config_path) as f:
        cfg = json.load(f)

    model = build_model_from_config(cfg)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "lewm_object.ckpt")
    torch.save(model, out_path)

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"  Saved: {out_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(HF_REPOS.keys()),
        default=list(HF_REPOS.keys()),
        help="Tasks to convert (default: all)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Override $STABLEWM_HOME (default: ~/.stable-wm/)",
    )
    args = parser.parse_args()

    cache_dir = args.cache_dir or os.environ.get(
        "STABLEWM_HOME", os.path.expanduser("~/.stable-wm")
    )

    print(f"Output directory: {cache_dir}")
    for task in args.tasks:
        convert_task(task, cache_dir)

    print("\nDone! You can now run eval.py with these checkpoints.")


if __name__ == "__main__":
    main()
