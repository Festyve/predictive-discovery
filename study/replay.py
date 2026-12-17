"""Replay every completed study into a temporary directory and verify summaries."""
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import edits, headroom, opportunity, planning, scale
from .core import EDITS, MODELS, PILOT, ROOT, SCALE


def compare(a, b, name):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise AssertionError(name + " keys differ")
        for k in a:
            compare(a[k], b[k], name + "/" + k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise AssertionError(name + " lengths differ")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, name + "/" + str(i))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not math.isclose(a, b, abs_tol=1e-7, rel_tol=1e-7):
            raise AssertionError(f"{name} expected {a}, got {b}")
    elif a != b:
        raise AssertionError(name + " mismatch")


def check(folder, temp, file):
    compare(json.loads((folder / file).read_text()), json.loads((temp / file).read_text()), file)
    print("Matched", file, flush=True)


def replay_scale(temp):
    """Keep raw inputs beside the replayed tables for follow-on diagnostics."""
    folder = temp / "scale"
    folder.mkdir(parents=True)
    for part in ("qa", "search"):
        for ext in ("npy", "jsonl"):
            name = "qwen7_" + part + "." + ext
            shutil.copyfile(SCALE / name, folder / name)
    scale.analyze(folder, folder)
    for file in ("qa_summary.json", "search_summary.json"):
        check(SCALE, folder, file)


def run():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        original = tmp / "pilot"
        shutil.copytree(PILOT, original, ignore=shutil.ignore_patterns("models", "__pycache__", ".*"))
        subprocess.run([sys.executable, "replay.py"], cwd=original, check=True)
        for f in sorted((PILOT / "data").glob("*_summary.json")):
            check(PILOT / "data", original / "data", f.name)
        headroom.analyze(tmp / "edits")
        check(EDITS, tmp / "edits", "headroom.json")
        if (SCALE / "search_summary.json").exists():
            replay_scale(tmp)
        if (ROOT / "results/opportunity.json").exists():
            opportunity.analyze(tmp / "scale", tmp)
            check(ROOT / "results", tmp, "opportunity.json")
        if (ROOT / "results/planning.json").exists():
            planning.run(tmp, tmp / "scale")
            check(ROOT / "results", tmp, "planning.json")
        if (EDITS / "summary.json").exists():
            models = json.loads((EDITS / "summary.json").read_text())["models"]
            edits.analyze(EDITS, tmp / "scale", tmp / "edits", models)
            check(EDITS, tmp / "edits", "summary.json")
        source = ROOT / "results" / "utility"
        for part in ("copy", "hint"):
            name = part + "_summary.json"
            if (source / name).exists():
                from . import utility_search, utility_hints
                run_part = utility_search if part == "copy" else utility_hints
                run_part.analyze(source, tmp / "utility")
                check(source, tmp / "utility", name)
                diagnostics = part + "_diagnostics.json"
                if (source / diagnostics).exists():
                    from . import utility_diagnostics
                    audit = (utility_diagnostics.analyze_copy if part == "copy"
                             else utility_diagnostics.analyze_hints)
                    audit(source, tmp / "utility")
                    check(source, tmp / "utility", diagnostics)
        source = ROOT / "results" / "stress"
        if (source/"reader_transfer.json").exists():
            from .stress_hints import run as reader_run
            reader_run(source, tmp/"stress")
            check(source, tmp/"stress", "reader_transfer.json")
        if (source/"exact_summary.json").exists():
            import numpy as np
            from .stress_analysis import analyze
            from .stress_bank import build
            build(tmp/"stress")
            np.testing.assert_allclose(np.load(source/"bank.npy",allow_pickle=False),
                                       np.load(tmp/"stress"/"bank.npy",allow_pickle=False),
                                       atol=1e-8, rtol=1e-8)
            analyze(source,tmp/"stress")
            check(source,tmp/"stress","exact_summary.json")
            if (source/"switch_summary.json").exists():
                from .stress_switch import run as switch
                switch(source,tmp/"stress")
                np.testing.assert_allclose(np.load(source/"repeat_payoff.npy",allow_pickle=False),
                                           np.load(tmp/"stress"/"repeat_payoff.npy",allow_pickle=False),
                                           atol=1e-8,rtol=1e-8)
                check(source,tmp/"stress","switch_summary.json")
                if (source/"menu_summary.json").exists():
                    from .stress_menu import run as menu
                    menu(source,tmp/"stress")
                    check(source,tmp/"stress","menu_summary.json")


if __name__ == "__main__":
    run()
