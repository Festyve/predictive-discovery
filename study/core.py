"""Reuse the original pilot's frozen problem generators and analysis helpers."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "pilot"
sys.path.insert(0, str(PILOT))

import common
import evaluate
import probes
import rules

SCALE = ROOT / "results" / "scale"
EDITS = ROOT / "results" / "edits"
MODELS = ("qwen", "smol", "qwen7")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def probe_data(name, scale=SCALE):
    import numpy as np
    folder = scale if name == "qwen7" else PILOT / "data"
    qa = common.read_jsonl(folder / f"{name}_qa.jsonl")
    hidden = np.load(folder / f"{name}_qa.npy", allow_pickle=False)
    train = np.array([q["split"] == "train" for q in qa])
    labels = np.array([q["error"] for q in qa])
    assert len(qa) == len(hidden) == 1800 and train.sum() == 1200
    return hidden[train], labels[train]
