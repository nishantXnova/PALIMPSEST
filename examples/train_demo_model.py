"""Reproduce the bundled talkable CPU demo model.

The bundled byte-level TinyStories demo in ``models/palimpsest-tiny-stories``
was trained on CPU, single process, with the command this script runs:

    python examples/train_demo_model.py --data tinystories-valid.txt \
        --out models/palimpsest-tiny-stories

Training data: the validation split of ``roneneldan/TinyStories``
(``TinyStories-valid.txt``, 22.5 MB); pass ``--download`` to fetch it, or use
``--hf-dataset roneneldan/TinyStories`` through ``palimpsest_ai.train``'s
datasets loader when available.

This is a 463,892-parameter byte-level model (not a tokenizer/BPB benchmark).
It is meant to be an actually talkable local demo that fits on a phone and in
git, not a competitive LLM.  See ``models/palimpsest-tiny-stories/README.md``
for the measured validation loss, sample transcripts, and limits.

After training the script exports:

* ``model.plm`` - fp32 ``PALMDL1`` for the C runtime;
* ``model-int8.plm`` - per-row int8 ``PALMDL1`` (~4x smaller).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TINYSTORIES_VALID_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, help="local TinyStories-valid.txt text file")
    ap.add_argument("--download", action="store_true", help="download TinyStories-valid.txt")
    ap.add_argument(
        "--data-cache",
        type=Path,
        default=ROOT / "models" / "tinystories-valid.txt",
        help="where --download saves the text file",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "palimpsest-tiny-stories")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = args.data
    if args.download:
        args.data_cache.parent.mkdir(parents=True, exist_ok=True)
        if not args.data_cache.exists():
            print(f"downloading {TINYSTORIES_VALID_URL}", flush=True)
            urllib.request.urlretrieve(TINYSTORIES_VALID_URL, args.data_cache)
        data = args.data_cache
    if not data or not data.is_file():
        ap.error("pass --data FILE or --download")
    args.out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "palimpsest_ai.train",
        "--data",
        str(data),
        "--chars",
        "12000000",
        "--val-fraction",
        "0.05",
        "--preset",
        "tiny",
        "--seq-len",
        "256",
        "--batch-size",
        "8",
        "--steps",
        str(args.steps),
        "--lr",
        "5e-4",
        "--warmup",
        "300",
        "--eval-every",
        "1000",
        "--eval-batches",
        "4",
        "--eval-batch-size",
        "4",
        "--log-every",
        "200",
        "--seed",
        str(args.seed),
        "--out",
        str(args.out),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)

    from palimpsest_ai import PalimpsestForCausalLM

    model = PalimpsestForCausalLM.from_pretrained(str(args.out)).eval()
    fp32_path = args.out / "model.plm"
    int8_path = args.out / "model-int8.plm"
    model.save_portable(str(fp32_path))
    model.save_portable(str(int8_path), quantize="int8")
    print(
        json.dumps(
            {
                "params": model.num_parameters(),
                "state_bytes": model.state_bytes(),
                "model_plm_bytes": fp32_path.stat().st_size,
                "model_int8_plm_bytes": int8_path.stat().st_size,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
