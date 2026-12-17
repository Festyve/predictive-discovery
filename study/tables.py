"""Build the readable evidence ledger directly from archived JSON summaries."""
import json
from .core import ROOT, PILOT, SCALE, EDITS, MODELS


def read(p):
    return json.loads(p.read_text())


def interval(d):
    return f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def render():
    data = PILOT / "data"
    qa = read(data / "qa_summary.json")
    bank = read(data / "search_summary.json")
    qa["qwen7"] = read(SCALE / "qa_summary.json")
    bank.update(read(SCALE / "search_summary.json"))
    names = dict(qwen="Qwen2.5 0.5B", smol="SmolLM2 360M", qwen7="Qwen2.5 7B", both="Original paired pilot")
    lines = ["# Evidence ledger", "",
             "These tables distinguish the original paired pilot from the later same-family replication. "
             "All quality scores are on a 0–100 scale. Task averages use equal weights. Intervals are paired 95% bootstrap intervals conditional on the fitted model and observed proposal bank.",
             "", "## Before the answer", "",
             "Held-out discrimination for answer-key misses. Each model answered the same 600 held-out questions. The relation column uses the training prevalence. Macro averages within-relation AUROC where both labels occur.",
             "", "| Model | Misses | Probe AUROC [95% interval] | Entropy | Relation | Macro |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for m in MODELS:
        g, r = qa[m], qa[m]["all"]
        lo, hi = g["intervals"]["probe"]
        lines.append(f"| {names[m]} | {r['errors']} | {r['probe']:.3f} [{lo:.3f}, {hi:.3f}] | "
                     f"{r['entropy']:.3f} | {r['relation']:.3f} | {g['macro_auc']['probe']:.3f} |")
    lines += ["", "## Fixed-budget branch choice", "",
              "High-risk minus the exact average of 220 random branch subsets. Each policy uses nine proposals. "
              "The pooled pilot averages only the two original models before resampling. The 7B model is evaluated separately.",
              "", "| Model | High risk | Random | Difference [95% interval] | High risk minus entropy |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for m in ("both", *MODELS):
        g = bank[m + "_all"]
        d = g["methods"]
        lines.append(f"| {names[m]} | {d['high']['quality']:.3f} | {d['random']['quality']:.3f} | "
                     f"{interval(g['delta']['high'])} | {interval(g['comparisons']['high_vs_entropy'])} |")
    lines += ["", "### Replication breakdown", "",
              "| Task | Gain over random | Gain over entropy | Fixed hand rule | Validation-chosen library |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for t, title in (("schedule", "Scheduling"), ("pack", "Packing"), ("all", "Average")):
        g = bank["qwen7_" + t]
        v = g["diagnostics"]
        lines.append(f"| {title} | {interval(g['delta']['high'])} | {interval(g['comparisons']['high_vs_entropy'])} | "
                     f"{v['fixed']:.3f} | {v['reference_set']:.3f} |")
    s = bank["qwen7_all"]
    ok = (s["delta"]["high"]["mean"] >= 1 and s["delta"]["high"]["lo"] > 0
          and s["comparisons"]["high_vs_entropy"]["mean"] > 0
          and all(bank["qwen7_" + t]["delta"]["high"]["mean"] > 0 for t in ["schedule", "pack"]))
    lines += ["", "The 7B result " + ("meets" if ok else "does not meet") +
              " the [pre-run decision rule](../docs/scale-protocol.md). The same settings across models make this a paired scaling check. External generalization remains open.",
              "", "### All 7B selectors and controls", "",
              "| Policy | Test quality | Difference from random |",
              "| --- | ---: | ---: |"]
    for key, v in s["methods"].items():
        lines.append(f"| {key.replace('_',' ')} | {v['quality']:.3f} | {interval(s['delta'][key])} |")
    opp = read(ROOT / "results/opportunity.json")
    lines += ["", "## Exploratory branch diagnostics", "",
              "Mean gains over random on the second half of each task's settings. The first half supplies historical validation targets. "
              "Full validation uses four times the candidate budget. The subset oracle has access to test answers.",
              "", "| Model | Risk | Learned hidden | Learned symbols | Full validation | Subset oracle |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for m in MODELS:
        g = opp[m]["vs_random"]
        cells = [f"{g[k]['mean']:+.3f}" for k in ("high", "trained_hidden", "trained_symbols", "full_validation", "subset_oracle")]
        lines.append("| " + names[m] + " | " + " | ".join(cells) + " |")
    bounds = read(EDITS / "headroom.json")["all_fresh"]
    lines += ["", "## Separate one-edit diagnostic", "",
              f"With a strong incumbent, {bounds['settings_with_improvement']} of 64 settings had a validation-accepted edit that improved on 1,024 fresh instances. "
              f"The hindsight gain relative to the incumbent was bounded by {bounds['oracle_with_fallback']:.4f} points on average. "
              f"The maximum replacement effect versus random substitutions at the same position was {bounds['replacement_upper']:.4f} points. "
              "See the [per-setting data](edits/headroom.csv).",
              "", "## Reading the evidence", "",
              "The primary statistic is the predeclared high-risk comparison. Additional policies and diagnostics are exploratory. "
              "The conditionally generated formulas describe a narrow, simulated search task. No human creativity score, general hallucination rate or claim of a new algorithm follows from them.",
              "", "[Reproduction instructions](../docs/reproduction.md) · [Prospective study plan](../docs/next-study.md)"]
    if (EDITS / "summary.json").exists():
        stats = read(EDITS / "summary.json")
        pos = lines.index("## Reading the evidence")
        extra = ["### Model probability under exactly one change", "",
                 "One is the average unconditional probability of exactly one edit under a copy prompt. Other columns are conditional gains with the incumbent as fallback. The interval compares model replacements with uniform replacements at the same positions.",
                 "", "| Model | One | Copy | Matched | Deliberate | Copy minus matched [95% interval] |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for model in [*stats["models"], "pooled"]:
            d = stats["estimates"][model + "_all"]
            a = d["mean"]
            z = d["paired"]["replacement"]
            contrast = "{mean:+.5f} [{lo:+.5f}, {hi:+.5f}]".format(**z)
            extra.append(f"| {names.get(model, 'All three models')} | {a['prob_one']:.3%} | {a['copy']:+.5f} | "
                         f"{a['matched']:+.5f} | {a['deliberate']:+.5f} | {contrast} |")
        extra += ["", "These expectations enumerate all 25 one-symbol alternatives for each prompt under the constrained grammar. The primary model average weights models equally within settings. The unconditioned contribution from one-symbol errors can be much smaller. [All contrasts](edits/summary.json) include both the original and the fresh test banks.", ""]
        lines[pos:pos] = extra
    utility = ROOT / "results" / "utility"
    if all((utility / (s + "_summary.json")).exists() for s in ("copy", "hint")):
        block = ["## Direct usefulness follow-up", "",
                 "The new predictors are trained on conditional benefit among mistakes. "
                 "The primary AUROC averages within each evaluable model and task or relation.", "",
                 "| Study | Helpful / errors | Macro AUROC [95% interval] | Valid resamples |",
                 "| --- | ---: | ---: | ---: |"]
        for study, label in (("copy","Source errors"), ("hint","Answer-key misses")):
            record = read(utility / (study + "_summary.json"))
            point = record["discrimination"]["macro"]["useful"]
            n = sum(m["test"]["errors"] for m in record["counts"].values())
            key = "useful" if study == "copy" else "positive"
            k = sum(m["test"][key] for m in record["counts"].values())
            block.append(f"| {label} | {k} / {n:,} | {point['mean']:.3f} "
                         f"[{point['low']:.3f}, {point['high']:.3f}] | {point['valid']:,} / 10,000 |")
        block += ["", "[Results, uncertainty and conditional controls](../docs/utility-results.md) · "
                  "[Application guide](../docs/utility-reproduction.md)", ""]
        lines[2:2] = block
    stress = ROOT / "results" / "stress" / "exact_summary.json"
    if stress.exists():
        study = read(stress)
        block = ["## Opportunity and reader transfer", "",
                 "The two new families share 256 test settings in four tasks. Gains use one proposal and a validation check. "
                 "The 95% intervals resample settings within task and source tier.", "",
                 "| Model | Matched AUROC | Prompt-only AUROC | Selector vs uniform | Selector vs deliberate |",
                 "| --- | ---: | ---: | ---: | ---: |"]
        for key,label in (("llama32","Llama 3.2 1B"),("gemma3","Gemma 3 1B"),("combined","Mean")):
            ranks=study[key]["ranks"]
            cols=[label]+[f"{ranks[n]['matched']['mean']:.3f}" for n in ("usefulness","prompt")]
            for name in ("uniform","improve"):
                point=study[key]["policies"]["usefulness_minus_"+name]
                cols.append("{mean:+.3f} [{low:+.3f}, {high:+.3f}]".format(**point))
            block.append("| "+" | ".join(cols)+" |")
        block += ["", "[Assessment, controls and prior work](../docs/stress-results.md) · "
                  "[Reproduction](../docs/stress-reproduction.md) · [All records](stress)", ""]
        lines[2:2] = block
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (ROOT / "results/README.md").write_text(render())
