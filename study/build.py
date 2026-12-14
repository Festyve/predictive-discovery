"""Typeset the private research draft using ICML's original preprint option."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "pilot" / "data"
SCALE = ROOT / "results" / "scale"
FOLDER = ROOT / "scratch" / "paper"
TEMPLATE = "https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip"
CHECKSUM = "d0160e57f2814c65bbe5cf6ac2acfb001e4a3abc0b3061f16e00c5ce76823905"


def prepare():
    FOLDER.mkdir(parents=True, exist_ok=True)
    archive = FOLDER / "icml2027.zip"
    if not archive.is_file():
        subprocess.run(["curl", "-fsSL", "--proto", "=https", "--max-time", "90",
                        TEMPLATE, "-o", str(archive)], check=True)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Inspect any updated conference style before adoption.")
    with zipfile.ZipFile(archive) as z:
        for name in ("icml2027.sty", "icml2027.bst", "algorithm.sty", "algorithmic.sty", "fancyhdr.sty"):
            (FOLDER / name).write_bytes(z.read("icml2027/" + name))
    for name in ("main.tex", "references.bib"):
        shutil.copyfile(ROOT / "paper" / name, FOLDER / name)


def chart(rows, path="effects.pdf", heading="Experiment", title="Factual-risk selection minus random selection"):
    w, h = 336, 42 + 21 * len(rows)
    c = Canvas(str(FOLDER / path), pagesize=(w, h), invariant=True)
    c.setTitle(title)
    c.setAuthor("Research draft")
    ink, sub, green = "#142E42", "#465E70", "#006A62"
    bound = max(1, max(abs(q[key]) for _, q in rows for key in ("lo", "hi")))
    bound = int(bound + .9999)
    x = lambda v: 166 + 55 * v / bound
    c.setFillColor(HexColor(sub))
    c.setFont("Helvetica-Bold", 10.8)
    c.drawString(2, h - 10, heading)
    c.drawCentredString(166, h - 10, "Gain in points")
    c.drawRightString(w - 1, h - 10, "Mean [95% interval]")
    for tick in (-bound, 0, bound):
        c.setStrokeColor(HexColor("#B9C9D0" if tick else "#586C79"))
        c.setLineWidth(.8 if tick else 1)
        c.line(x(tick), 19, x(tick), h - 17)
        c.setFont("Helvetica", 10.8)
        c.drawCentredString(x(tick), 5, f"{tick:+d}" if tick else "0")
    for i, (name, stat) in enumerate(rows):
        y = h - 28 - 21*i
        color = HexColor(green if i == 0 or name.endswith("7B") or name == "Learned states" else ink)
        c.setFillColor(color)
        c.setStrokeColor(color)
        c.setFont("Helvetica-Bold" if i == 0 else "Helvetica", 11.5)
        c.drawString(2, y - 3.5, name)
        c.setLineWidth(1.4)
        c.line(x(stat["lo"]), y, x(stat["hi"]), y)
        for k in ("lo", "hi"):
            c.line(x(stat[k]), y - 3, x(stat[k]), y + 3)
        c.circle(x(stat["mean"]), y, 3, fill=1, stroke=0)
        c.setFont("Helvetica", 10.8)
        c.drawRightString(w - 1, y - 3.5, "{mean:+.3f} [{lo:+.2f}, {hi:+.2f}]".format(**stat))
    c.save()


def tables():
    pilot = json.loads((PILOT / "search_summary.json").read_text())
    qa = json.loads((PILOT / "qa_summary.json").read_text())
    models = [("qwen", "Qwen 0.5B"), ("smol", "SmolLM 0.36B")]
    if (SCALE / "search_summary.json").exists():
        pilot.update(json.loads((SCALE / "search_summary.json").read_text()))
        qa["qwen7"] = json.loads((SCALE / "qa_summary.json").read_text())
        models.append(("qwen7", "Qwen 7B"))
    chart([("Pilot, pooled", pilot["both_all"]["delta"]["high"])] +
          [(label, pilot[m + "_all"]["delta"]["high"]) for m, label in models])
    if (ROOT / "results/opportunity.json").exists():
        opp = json.loads((ROOT / "results/opportunity.json").read_text())["qwen7"]["vs_random"]
        labels = [("Frozen risk", "high"), ("Entropy", "entropy"), ("Learned risk", "trained_risk"),
                  ("Learned symbols", "trained_symbols"), ("Learned states", "trained_hidden")]
        chart([(name, opp[key]) for name, key in labels], "opportunity.pdf", "Selector",
              "Exploratory gains on 32 settings for Qwen 7B")
    lines = []
    for m, label in models:
        q = qa[m]["all"]
        lines.append(f"{label} & {q['errors']} & {q['probe']:.3f} & {q['entropy']:.3f} & "
                     + f"{q['relation']:.3f} & {qa[m]['macro_auc']['probe']:.3f}" + r" \\")
    (FOLDER / "qa.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for m, label in models:
        q = pilot[m + "_all"]
        vals = [q["methods"][k]["quality"] for k in ("high", "random", "entropy", "grammar")]
        vals.append(q["diagnostics"]["fixed"])
        lines.append(label + " & " + " & ".join(f"{v:.2f}" for v in vals) + r" \\")
    (FOLDER / "scores.tex").write_text("\n".join(lines) + "\n")

    bounds = json.loads((ROOT / "results/edits/headroom.json").read_text())
    rows = []
    for key, label in [("schedule", "Scheduling"), ("pack", "Packing"), ("all", "Pooled")]:
        d = bounds[key + "_fresh"]
        rows.append(f"{label} & {d['settings_with_improvement']}/{d['settings']} & "
                    + f"{d['oracle_with_fallback']:.3f} & {d['replacement_upper']:.3f}" + r" \\")
    (FOLDER / "bounds.tex").write_text("\n".join(rows) + "\n")
    path = ROOT / "results/edits/summary.json"
    if path.exists():
        results = json.loads(path.read_text())["estimates"]
        rows = []
        for m, label in models:
            d = results[m + "_all"]["mean"]
            rows.append(f"{label} & {100*d['prob_one']:.3f} & {d['copy']:+.4f} & "
                        + f"{d['matched']:+.4f} & {d['deliberate']:+.4f}" + r" \\")
        (FOLDER / "edit-table.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    prepare()
    tables()
    # Expand table rows before TeX parses the alignment.
    doc = FOLDER / "main.tex"
    src = doc.read_text()
    for table in ("scores.tex", "qa.tex", "bounds.tex", "edit-table.tex"):
        if table not in src:
            continue
        src = src.replace(r"\input{" + table + "}", (FOLDER / table).read_text().rstrip())
    doc.write_text(src)
    env = dict(os.environ, SOURCE_DATE_EPOCH=str(int(datetime.datetime(
        2026, 12, 15, 12, tzinfo=datetime.timezone.utc).timestamp())))
    subprocess.run(["tectonic", "--untrusted", "--keep-logs", "main.tex"],
                   cwd=FOLDER, env=env, check=True)
    shutil.copyfile(FOLDER / "main.pdf", ROOT / "docs" / "research-draft.pdf")
