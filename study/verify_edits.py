"""Check edit probability and score arithmetic independently of the NumPy summaries."""
import csv
import itertools
import json
import math
import statistics
from .core import EDITS, common, rules
from .design import case, neighbors


def audit():
    from check import slow
    info = json.loads((EDITS / "summary.json").read_text())
    with (EDITS / "prompts.csv").open(newline="") as f:
        rows = {(r["model"], r["task"], int(r["setting"]), int(r["position"])): r
                for r in csv.DictReader(f)}
    scalar_checks = 0
    checked = []
    for model in info["models"]:
        data = common.read_jsonl(EDITS / (model + ".jsonl"))
        assert len(data) == 384
        for row in data:
            powers = [math.exp(z) for z in row["logp"]]
            assert len(powers) == 26 and 0 < sum(powers) <= 1.000000001
            if row["mode"] != "copy":
                continue
            task, j, pos = row["task"], row["setting"], row["position"]
            tab = rows[(model, task, j, pos)]
            assert math.isclose(float(tab["prob_exact"]), powers[0], abs_tol=1e-12)
            assert math.isclose(float(tab["prob_one"]), sum(powers[1:]), abs_tol=1e-12)
            checked.append(float(tab["replacement"]))
            for split in ["", "fresh_"]:
                assert abs(float(tab[split + "total"]) - float(tab[split + "replacement"])
                           - float(tab[split + "location"])) < 1e-9
            if pos != 0 or j not in (0, 17):
                continue
            d, ref, _ = case(task, j)
            codes = neighbors(ref)
            values = []
            for stream, size in [(1, 24), (2, 64)]:
                x = rules.instance(d, stream, size)
                values.append([slow(d, code, x) for code in codes])
                scalar_checks += len(codes)
            val, test = values
            gains = [test[i] - test[0] if val[i] > val[0] + 1e-9 else 0. for i in range(1, 26)]
            p = [v / sum(powers[1:]) for v in powers[1:]]
            positions = [next(k for k in range(7) if ref[k] != z[k]) for z in codes[1:]]
            total, matched = 0., 0.
            for i, prob in enumerate(p):
                at_same_position = [g for g, k in zip(gains, positions) if k == positions[i]]
                total += gains[i] * prob
                matched += statistics.mean(at_same_position) * prob
            assert abs(float(tab["copy"]) - total) < 1e-7
            assert abs(float(tab["matched"]) - matched) < 1e-7
    reported = info["estimates"]["pooled_all"]["paired"]["replacement"]["mean"]
    assert abs(statistics.mean(checked) - reported) < 1e-10
    print("Verified matched edit calculations across", len(checked), "catalogues and", scalar_checks, "scalar scores")
