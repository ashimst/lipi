"""Build every results table of the paper from runs/.

Writes
    paper/generated/<table>.tex   one LaTeX table per file, \\input by the manuscript and supplement
    paper/generated/numbers.json  derived numbers quoted in the text (means, gaps, tests)

Every value is a mean (and standard deviation) over the five training seeds of a
job unless the caption says otherwise. Run after `python run.py genealogy`:

    python tools/make_paper_tables.py
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from lipi.data import SCRIPTS, runs_dir, script_classes  # noqa: E402

OUT = REPO / "paper" / "generated"
SEEDS = range(5)
ENCODERS = {"conv4": "Conv-4", "conv6": "Conv-6", "shufflenet_v2": "ShuffleNetV2",
            "mobilenet_v2": "MobileNetV2", "resnet12": "ResNet-12", "resnet18_imagenet": "ResNet-18 (ImageNet)"}
NAMES = {"brahmi": "Brahmi", "lichhavi": "Licchavi", "bhujimol": "Bhujimol", "nandinagari": "Nandinagari",
         "maithili": "Maithili", "tibetan": "Tibetan", "kirat": "Kirat"}
TEST_SCRIPTS = ["bhujimol", "maithili", "tibetan", "kirat"]
METHODS = {"protonet": "ProtoNet", "simpleshot": "SimpleShot", "laplacianshot": "LaplacianShot"}
SETTINGS = ["5w1s", "5w5s", "20w1s", "20w5s"]
CORRUPTIONS = {"ink_bleed": "Ink bleed", "noise": "Substrate noise", "illumination": "Illumination",
               "erosion": "Stroke erosion", "combined": "Combined"}
numbers = {}


# ---------------------------------------------------------------- loading
def result(job):
    path = runs_dir() / job / "result.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def seeds(name):
    runs = [result(f"{name}-s{s}") for s in SEEDS]
    missing = [s for s, r in zip(SEEDS, runs) if r is None]
    if missing:
        raise SystemExit(f"{name}: seeds {missing} not finished")
    return runs


def values(name, *path):
    out = []
    for r in seeds(name):
        node = r["evaluation"]
        for key in path:
            node = node[key]
        out.append(node["acc"] if isinstance(node, dict) else node)
    return np.array(out, dtype=float)


def m_sd(a):
    return round(float(np.mean(a)), 2), round(float(np.std(a, ddof=1)), 2)


def pm(a, bold=False):
    m, s = m_sd(a)
    body = f"{m:.2f} \\pm {s:.2f}"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def welch(a, b):
    return round(float(stats.ttest_ind(a, b, equal_var=False).pvalue), 4)


def write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(text.strip() + "\n", encoding="utf-8")


def table(env, caption, label, colspec, header, rows, width=None, size="\\small", extra_labels=()):
    width = width or ("\\textwidth" if env == "table*" else "\\columnwidth")
    labels = "".join(f"\\label{{{l}}}" for l in (label, *extra_labels))
    centre = "\\centering\n" if env == "table*" else ""
    return (f"\\begin{{{env}}}\n{centre}\\caption{{{caption}}}{labels}\n{size}\\setlength{{\\tabcolsep}}{{2.5pt}}\n"
            f"\\begin{{tabular*}}{{{width}}}{{@{{\\extracolsep\\fill}}{colspec}@{{}}}}\n\\toprule\n{header}\n\\midrule\n"
            + "\n".join(rows) + f"\n\\bottomrule\n\\end{{tabular*}}\n\\end{{{env}}}")


def enc(e, size=56):
    return f"ancestry-{e}-{size}px"


# ---------------------------------------------------------------- main paper
def encoders():
    cols = [("core", "protonet/5w1s"), ("core", "protonet/5w5s"), ("core", "protonet/20w5s"),
            ("core", "laplacianshot/5w1s"), ("core", "laplacianshot/5w5s")]
    data = {e: [values(enc(e), *c) for c in cols] for e in ENCODERS}
    best = [max(ENCODERS, key=lambda e: data[e][i].mean()) for i in range(len(cols))]
    rows = []
    for e, label in ENCODERS.items():
        params = seeds(enc(e))[0]["parameters"] / 1e6
        cells = [pm(data[e][i], bold=(best[i] == e)) for i in range(len(cols))]
        rows.append(f"{label} & {params:.2f}M & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
    for e, label in (("conv6", "Conv-6, untrained"), ("resnet12", "ResNet-12, untrained")):
        params = seeds(f"untrained-{e}-56px")[0]["parameters"] / 1e6
        rows.append(f"{label} & {params:.2f}M & " + " & ".join(pm(values(f'untrained-{e}-56px', *c)) for c in cols) + " \\\\")
    write("encoders", table(
        "table*",
        "Encoders on Protocol 1 at $56 \\times 56$ (accuracy \\%, mean $\\pm$ standard deviation over five training "
        "seeds, each scored on the same 1,000 source-disjoint test episodes). ResNet-18 starts from ImageNet weights; "
        "the other encoders are trained from random initialization. The last two rows use untrained encoders with "
        "random weights (five initializations). Individual runs are in Supplementary Table~\\ref{S-tab:seed_runs}.",
        "tab:seeds", "lcccccc",
        "& & \\multicolumn{3}{c}{\\textbf{ProtoNet}} & \\multicolumn{2}{c}{\\textbf{LaplacianShot}} \\\\\n"
        "\\textbf{Encoder} & \\textbf{Params} & \\textbf{5w 1s} & \\textbf{5w 5s} & \\textbf{20w 5s} & \\textbf{5w 1s} & \\textbf{5w 5s} \\\\",
        rows))

    c6, r12 = data["conv6"], data["resnet12"]
    n = numbers["encoders"] = {
        e: {k: m_sd(data[e][i]) for i, k in enumerate(["pn_5w1s", "pn_5w5s", "pn_20w5s", "ls_5w1s", "ls_5w5s"])}
        for e in ENCODERS}
    numbers["encoder_tests"] = {
        "conv6_vs_resnet12_5w5s": {"gap": round(float(c6[1].mean() - r12[1].mean()), 2), "p": welch(c6[1], r12[1])},
        "conv6_vs_resnet12_20w5s": {"gap": round(float(c6[2].mean() - r12[2].mean()), 2), "p": welch(c6[2], r12[2])},
        "conv6_vs_resnet12_5w1s": {"gap": round(float(c6[0].mean() - r12[0].mean()), 2), "p": welch(c6[0], r12[0])},
        "conv6_vs_conv4_5w5s": {"gap": round(float(c6[1].mean() - data["conv4"][1].mean()), 2),
                                "p": welch(c6[1], data["conv4"][1])},
        "conv6_vs_conv4_5w1s": {"gap": round(float(c6[0].mean() - data["conv4"][0].mean()), 2),
                                "p": welch(c6[0], data["conv4"][0])},
        "resnet18_vs_resnet12_5w5s": {"gap": round(float(data["resnet18_imagenet"][1].mean() - r12[1].mean()), 2),
                                      "p": welch(data["resnet18_imagenet"][1], r12[1])},
        "laplacian_gain_5w1s": {e: round(float(data[e][3].mean() - data[e][0].mean()), 2) for e in ENCODERS},
    }
    numbers["untrained"] = {e: {"pn_5w1s": m_sd(values(f"untrained-{e}-56px", "core", "protonet/5w1s")),
                                "pn_5w5s": m_sd(values(f"untrained-{e}-56px", "core", "protonet/5w5s"))}
                            for e in ("conv6", "resnet12")}
    return n


def resolution():
    rows, res = [], {}
    for size in (28, 56, 84, 112, 128):
        flat, gap = values(enc("conv6", size), "core", "protonet/5w5s"), values(enc("conv6_gap", size), "core", "protonet/5w5s")
        flat1, gap1 = values(enc("conv6", size), "core", "protonet/5w1s"), values(enc("conv6_gap", size), "core", "protonet/5w1s")
        dim = 64 * (size // 16) ** 2
        res[size] = {"flat_5w5s": m_sd(flat), "gap_5w5s": m_sd(gap), "flat_5w1s": m_sd(flat1), "gap_5w1s": m_sd(gap1),
                     "flat_minus_gap": round(float(flat.mean() - gap.mean()), 2), "dim": dim}
        name = f"$\\mathbf{{{size} \\times {size}}}$" if size == 56 else f"${size} \\times {size}$"
        rows.append(f"{name} & {dim:,} & {pm(flat, size == 56)} & {pm(gap, size == 56)} \\\\")
    write("resolution", table(
        "table", "Input size for Conv-6 (ProtoNet, 5-way 5-shot, accuracy \\%, mean $\\pm$ standard deviation over "
        "five seeds). Flattened: the final feature map is flattened, so the embedding grows with input size. "
        "GAP: global average pooling, 64 dimensions at every size.", "tab:resolution_ablation", "lccc",
        "\\textbf{Input} & \\textbf{Flattened dim.} & \\textbf{Flattened} & \\textbf{GAP (64-d)} \\\\", rows, size="\\footnotesize"))
    numbers["resolution"] = res
    write("gap_resolution", table(
        "table", "Conv-6 with a flattened or globally pooled embedding at five input sizes, 1-shot and 5-shot "
        "(ProtoNet, 5-way, accuracy \\%, mean $\\pm$ standard deviation over five seeds).",
        "tab:gap_resolution", "lcccc",
        "& \\multicolumn{2}{c}{\\textbf{Flattened}} & \\multicolumn{2}{c}{\\textbf{GAP}} \\\\\n"
        "\\textbf{Input} & 5w 1s & 5w 5s & 5w 1s & 5w 5s \\\\",
        [f"${s} \\times {s}$ & " + " & ".join(
            pm(values(enc(v, s), "core", f"protonet/{k}")) for v in ("conv6", "conv6_gap") for k in ("5w1s", "5w5s"))
         + " \\\\" for s in (28, 56, 84, 112, 128)], size="\\footnotesize"))


def wayshot():
    grid, rows = {}, []
    for w in (5, 10, 15, 20):
        cells = []
        for k in (1, 5, 10):
            a = values(enc("conv6"), "grid", f"{w}w{k}s")
            grid[f"{w}w{k}s"] = m_sd(a)
            cells.append(pm(a))
        rows.append(f"{w}-way & " + " & ".join(cells) + " \\\\")
    write("wayshot", table(
        "table", "Conv-6 at $56 \\times 56$ (ProtoNet) for $N$-way $K$-shot test episodes on Protocol 1 "
        "(accuracy \\%, mean $\\pm$ standard deviation over five seeds; 1,000 source-disjoint episodes per cell).",
        "tab:way_shot", "lccc", " & \\textbf{1-shot} & \\textbf{5-shot} & \\textbf{10-shot} \\\\", rows))
    numbers["wayshot"] = grid


def perscript():
    out, rows = {}, []
    for s in TEST_SCRIPTS + ["nandinagari"]:
        one, five = values(enc("conv6"), "scripts", f"{s}/5w1s"), values(enc("conv6"), "scripts", f"{s}/5w5s")
        out[s] = {"5w1s": m_sd(one), "5w5s": m_sd(five), "classes": len(script_classes(s))}
    order = sorted(TEST_SCRIPTS, key=lambda s: -out[s]["5w5s"][0])
    for s in order:
        rows.append(f"{NAMES[s]} & {out[s]['classes']} & ${out[s]['5w1s'][0]:.2f} \\pm {out[s]['5w1s'][1]:.2f}$ & "
                    f"${out[s]['5w5s'][0]:.2f} \\pm {out[s]['5w5s'][1]:.2f}$ \\\\")
    s = "nandinagari"
    rows += ["\\midrule", f"Nandinagari (val.) & {out[s]['classes']} & ${out[s]['5w1s'][0]:.2f} \\pm {out[s]['5w1s'][1]:.2f}$ & "
             f"${out[s]['5w5s'][0]:.2f} \\pm {out[s]['5w5s'][1]:.2f}$ \\\\"]
    write("perscript", table(
        "table", "Conv-6 at $56 \\times 56$ (ProtoNet) with episodes drawn from one script at a time (5-way, accuracy "
        "\\%, mean $\\pm$ standard deviation over five seeds; 1,000 source-disjoint episodes each). Nandinagari is the "
        "validation script.", "tab:per_script", "lccc",
        "\\textbf{Script} & \\textbf{Classes} & \\textbf{1-shot} & \\textbf{5-shot} \\\\", rows, size="\\footnotesize"))
    numbers["perscript"] = out
    numbers["perscript_order"] = order


def methods():
    data = {m: {k: values(enc("conv6"), "core", f"{m}/{k}") for k in SETTINGS} for m in METHODS}
    best = {k: max(METHODS, key=lambda m: data[m][k].mean()) for k in SETTINGS}
    kinds = {"protonet": "Inductive", "simpleshot": "Inductive", "laplacianshot": "Transductive"}
    cites = {"protonet": "snell2017prototypical", "simpleshot": "wang2019simpleshotrevisitingnearestneighborclassification",
             "laplacianshot": "ziko2021laplacianregularizedfewshotlearning"}
    rows = [f"{label}~\\cite{{{cites[m]}}} & {kinds[m]} & " + " & ".join(pm(data[m][k], best[k] == m) for k in SETTINGS) + " \\\\"
            for m, label in METHODS.items()]
    write("methods", table(
        "table*", "Inference methods on Conv-6 at $56 \\times 56$ (Protocol 1, accuracy \\%, mean $\\pm$ standard "
        "deviation over five seeds; 1,000 source-disjoint test episodes per cell). SimpleShot and LaplacianShot reuse "
        "the ProtoNet-trained encoder without further training.", "tab:algorithm_comparison", "llcccc",
        "\\textbf{Method} & \\textbf{Type} & \\textbf{5-way 1-shot} & \\textbf{5-way 5-shot} & \\textbf{20-way 1-shot} & \\textbf{20-way 5-shot} \\\\",
        rows))
    numbers["methods"] = {m: {k: m_sd(data[m][k]) for k in SETTINGS} for m in METHODS}

    rows, unb = [], {}
    for m, label in METHODS.items():
        cells = []
        for k in ("5w1s", "5w5s"):
            bal, un = data[m][k], values(enc("conv6"), "unbalanced", f"{m}/{k}")
            unb[f"{m}/{k}"] = {"balanced": m_sd(bal), "unbalanced": m_sd(un)}
            cells += [pm(bal), pm(un)]
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    write("unbalanced", table(
        "table", "5-way accuracy (\\%) of Conv-6 with 10 queries per class (balanced) and 2 to 18 queries per class "
        "(unbalanced); mean $\\pm$ standard deviation over five seeds, 1,000 source-disjoint episodes each.",
        "tab:unbalanced", "lcccc",
        "& \\multicolumn{2}{c}{\\textbf{1-shot}} & \\multicolumn{2}{c}{\\textbf{5-shot}} \\\\\n"
        "\\textbf{Method} & Bal. & Unbal. & Bal. & Unbal. \\\\", rows, size="\\footnotesize"))
    numbers["unbalanced"] = unb


def omniglot():
    rows, out = [], {}
    spec = [("Conv-6, ProtoNet", enc("conv6"), "protonet"), ("Conv-6, LaplacianShot", enc("conv6"), "laplacianshot"),
            ("ResNet-12, ProtoNet", enc("resnet12"), "protonet"), ("Conv-6 untrained, ProtoNet", "untrained-conv6-56px", "protonet")]
    rows.append("\\multicolumn{5}{@{}l}{\\textit{Omniglot evaluation set}} \\\\")
    for label, name, m in spec:
        vals = {k: values(name, "omniglot", f"{m}/{k}") for k in SETTINGS}
        out[label] = {k: m_sd(v) for k, v in vals.items()}
        rows.append(f"{label} & " + " & ".join(pm(vals[k]) for k in SETTINGS) + " \\\\")
    p1 = {k: values(enc("conv6"), "core", f"protonet/{k}") for k in SETTINGS}
    rows += ["\\midrule", "\\multicolumn{5}{@{}l}{\\textit{Protocol 1 test scripts}} \\\\",
             "Conv-6, ProtoNet & " + " & ".join(pm(p1[k]) for k in SETTINGS) + " \\\\"]
    write("omniglot", table(
        "table*", "Accuracy (\\%) on the Omniglot evaluation set (659 classes, 20 alphabets) of encoders trained only on "
        "Brahmi and Licchavi at $56 \\times 56$, with the Protocol 1 result of the same Conv-6 models for comparison. "
        "Mean $\\pm$ standard deviation over five seeds (five random initializations for the untrained row); 1,000 "
        "episodes per cell, $Q = 10$ for 5-way and $Q = 5$ for 20-way. Omniglot has no augmented copies, so standard "
        "sampling is used.", "tab:omniglot", "lcccc",
        "\\textbf{Encoder and method} & \\textbf{5-way 1-shot} & \\textbf{5-way 5-shot} & \\textbf{20-way 1-shot} & \\textbf{20-way 5-shot} \\\\",
        rows))
    out["protocol1"] = {k: m_sd(v) for k, v in p1.items()}
    out["diff_vs_protocol1"] = {k: round(out["Conv-6, ProtoNet"][k][0] - out["protocol1"][k][0], 2) for k in SETTINGS}
    numbers["omniglot"] = out


def transfer(prefix, label, caption):
    mean = np.zeros((7, 7)); sd = np.zeros((7, 7))
    for i, src in enumerate(SCRIPTS):
        for j, tgt in enumerate(SCRIPTS):
            a = values(f"{prefix}_{src}-conv6-56px", "scripts", f"{tgt}/5w5s")
            mean[i, j], sd[i, j] = a.mean(), a.std(ddof=1)
    rows = []
    for i, src in enumerate(SCRIPTS):
        cells = [f"\\textbf{{{mean[i, j]:.2f}}}" if i == j else f"{mean[i, j]:.2f}" for j in range(7)]
        rows.append(f"{NAMES[src]} & " + " & ".join(cells) + " \\\\")
    header = f"\\textbf{{{'Withheld' if prefix == 'loso' else 'Trained on'}}} & " + " & ".join(
        f"\\textbf{{{NAMES[s]}}}" for s in SCRIPTS) + " \\\\"
    return mean, sd, table("table*", caption, label, "l" + "c" * 7, header, rows)


def loso_single():
    off = ~np.eye(7, dtype=bool)
    mean, sd, text = transfer(
        "loso", "tab:cross_script_matrix",
        "Leave-one-script-out results (Conv-6, $56 \\times 56$, ProtoNet, 5-way 5-shot; accuracy \\%, mean over five "
        "seeds, 1,000 source-disjoint episodes per cell). Each row is a model trained on five scripts and validated on a "
        "sixth, with the named script withheld; columns are the scripts evaluated. Bold diagonal cells are the only "
        "cells in which the evaluated script was absent from training; off-diagonal cells evaluate classes the model was "
        "trained or validated on. Standard deviations over seeds are $0.06$ to $0.65$ points.")
    sd_range = (round(float(sd.min()), 2), round(float(sd.max()), 2))
    text = text.replace("$0.06$ to $0.65$", f"${sd_range[0]:.2f}$ to ${sd_range[1]:.2f}$")
    write("loso", text)
    cost = {s: round(float(np.mean(mean[off[:, j], j]) - mean[j, j]), 2) for j, s in enumerate(SCRIPTS)}
    numbers["loso"] = {"diag": {s: [round(float(mean[j, j]), 2), round(float(sd[j, j]), 2)] for j, s in enumerate(SCRIPTS)},
                       "diag_mean": round(float(mean.diagonal().mean()), 2), "offdiag_mean": round(float(mean[off].mean()), 2),
                       "cost": cost, "cost_mean": round(float(np.mean(list(cost.values()))), 2),
                       "column_offdiag_mean": {s: round(float(np.mean(mean[off[:, j], j])), 2) for j, s in enumerate(SCRIPTS)},
                       "tibetan_column": [round(float(mean[:, 5].min()), 2), round(float(mean[:, 5].max()), 2)],
                       "sd_range": sd_range}

    mean, sd, text = transfer(
        "single", "tab:single_matrix",
        "Single-script transfer (Conv-6, $56 \\times 56$, ProtoNet, 5-way 5-shot; accuracy \\%, mean over five seeds). "
        "Each row is a model trained on one script (80\\% of its classes; the other 20\\% are used for validation); "
        "columns are the scripts evaluated. Diagonal cells (bold) evaluate the held-out 20\\% of the training "
        "script's classes; off-diagonal cells evaluate scripts never seen in training.")
    write("single", text)
    numbers["single"] = {"offdiag_mean": round(float(mean[off].mean()), 2),
                         "offdiag_range": [round(float(mean[off].min()), 2), round(float(mean[off].max()), 2)],
                         "row_mean": {s: round(float(np.mean(mean[i, off[i]])), 2) for i, s in enumerate(SCRIPTS)},
                         "diag": {s: round(float(mean[i, i]), 2) for i, s in enumerate(SCRIPTS)}}


def confusion():
    rows, out = [], {}
    for s in TEST_SCRIPTS:
        runs = [r["evaluation"]["confusion"][s] for r in seeds(enc("conv6"))]
        rates = np.array([r["error_rate"] for r in runs])
        pooled = Counter()
        for r in runs:
            for c in r["confusions"]:
                pooled[(c["true"], c["pred"])] += c["count"]
        top = pooled.most_common(4)
        out[s] = {"error_rate": m_sd(rates), "top": [[a, b, n] for (a, b), n in pooled.most_common(8)]}
        conf = ", ".join(f"\\texttt{{{a}}}$\\rightarrow$\\texttt{{{b}}} ({n})" for (a, b), n in top)
        rows.append((m_sd(rates)[0], f"{NAMES[s]} & {pm(rates)} & {conf} \\\\"))
    rows = [r for _, r in sorted(rows)]
    write("confusions", f"""\\begin{{table*}}[t]
\\centering
\\caption{{Errors of Conv-6 with episodes drawn from one test script at a time (1,000 source-disjoint 5-way 5-shot
episodes and 50,000 queries per script and seed). Error rate: mean $\\pm$ standard deviation over five seeds. Confusions
are given as true $\\rightarrow$ predicted label, with the number of errors summed over the five seeds (each seed
contributes its 15 most frequent confusions); labels are the romanized class names of the corpus.}}\\label{{tab:confusions}}
\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{@{{}}lcp{{0.68\\textwidth}}@{{}}}}
\\toprule
\\textbf{{Script}} & \\textbf{{Error (\\%)}} & \\textbf{{Most frequent confusions}} \\\\
\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}")
    numbers["confusion"] = out


def degradation():
    out = {}
    for e in ENCODERS:
        clean = values(enc(e), "degradation", "clean")
        out[e] = {"clean": m_sd(clean)}
        for c in CORRUPTIONS:
            for sev in (0.25, 0.5, 0.75, 1.0):
                a = values(enc(e), "degradation", f"{c}/{sev}")
                out[e][f"{c}/{sev}"] = m_sd(a)
            a = values(enc(e), "degradation", f"{c}/1.0")
            out[e][f"{c}/drop"] = round(float((clean - a).mean()), 2)
    tests = {}
    for c in CORRUPTIONS:
        d6 = values(enc("conv6"), "degradation", "clean") - values(enc("conv6"), "degradation", f"{c}/1.0")
        d12 = values(enc("resnet12"), "degradation", "clean") - values(enc("resnet12"), "degradation", f"{c}/1.0")
        tests[c] = welch(d6, d12)
    numbers["degradation"] = out
    numbers["degradation_p_drop_conv6_vs_resnet12"] = tests

    def cell(e, key, drop=None):
        m, s = out[e][key]
        return f"${m:.2f} \\pm {s:.2f}$" + (f" (${-drop:.1f}$)" if drop is not None else "")

    rows = ["None (clean) & " + cell("conv6", "clean") + " & " + cell("resnet12", "clean") + " \\\\"]
    for c, label in CORRUPTIONS.items():
        rows.append(f"{label} & " + cell("conv6", f"{c}/1.0", out["conv6"][f"{c}/drop"]) + " & "
                    + cell("resnet12", f"{c}/1.0", out["resnet12"][f"{c}/drop"]) + " \\\\")
    write("degradation", table(
        "table*", "Accuracy (\\%) at the highest severity ($s = 1$), mean $\\pm$ standard deviation over five seeds, "
        "with the mean drop from clean queries in parentheses (5-way 5-shot, $56 \\times 56$, 1,000 source-disjoint "
        "episodes per model).", "tab:degradation", "lcc",
        "\\textbf{Corruption} & \\textbf{Conv-6} & \\textbf{ResNet-12} \\\\", rows))

    rows = []
    for c, label in CORRUPTIONS.items():
        rows.append(f"{label} & " + " & ".join(f"${out[e][f'{c}/{s}'][0]:.1f} \\pm {out[e][f'{c}/{s}'][1]:.1f}$"
                                                for e in ("conv6", "resnet12") for s in (0.25, 0.5, 0.75, 1.0)) + " \\\\")
    write("degradation_full", table(
        "table*", "5-way 5-shot accuracy (\\%) with clean support and degraded queries at every severity; mean $\\pm$ "
        "standard deviation over the five seed models ($56 \\times 56$, 1,000 source-disjoint episodes per model). "
        f"Clean accuracy is ${out['conv6']['clean'][0]:.2f}$ (Conv-6) and ${out['resnet12']['clean'][0]:.2f}$ (ResNet-12).",
        "tab:degradation_full", "lcccccccc",
        "& \\multicolumn{4}{c}{\\textbf{Conv-6}} & \\multicolumn{4}{c}{\\textbf{ResNet-12}} \\\\\n"
        "\\textbf{Corruption} & 0.25 & 0.5 & 0.75 & 1.0 & 0.25 & 0.5 & 0.75 & 1.0 \\\\", rows, size="\\footnotesize"))

    rows = []
    for e, label in ENCODERS.items():
        rows.append(f"{label} & ${out[e]['clean'][0]:.1f}$ & " + " & ".join(
            f"${out[e][f'{c}/1.0'][0]:.1f}$" for c in CORRUPTIONS) + " \\\\")
    write("degradation_encoders", table(
        "table*", "5-way 5-shot accuracy (\\%) of every encoder with clean queries and at the highest severity of each "
        "corruption (mean over five seeds, $56 \\times 56$).", "tab:degradation_encoders", "lcccccc",
        "\\textbf{Encoder} & \\textbf{Clean} & " + " & ".join(f"\\textbf{{{v}}}" for v in CORRUPTIONS.values()) + " \\\\",
        rows, size="\\footnotesize"))


# ---------------------------------------------------------------- supplement only
def samplers():
    rows, diffs = [], {"standard": {}, "originals": {}}
    for m, label in METHODS.items():
        for k in SETTINGS:
            dis = values(enc("conv6"), "core", f"{m}/{k}").mean()
            std = values(enc("conv6"), "samplers", f"standard/{m}/{k}").mean()
            org = values(enc("conv6"), "samplers", f"originals/{m}/{k}").mean()
            diffs["standard"][f"{m}/{k}"] = round(float(std - dis), 2)
            diffs["originals"][f"{m}/{k}"] = round(float(org - dis), 2)
            setting = k.replace("w", "-way ").replace("s", "-shot")
            rows.append(f"{label} & {setting} & ${dis:.2f}$ & ${std:.2f}$ (${std - dis:+.2f}$) & ${org:.2f}$ (${org - dis:+.2f}$) \\\\")
    write("samplers", table(
        "table*", "Conv-6 accuracy (\\%) with three sampling rules on the same episodes (mean over five seeds, "
        "$56 \\times 56$, 1,000 episodes each). Disjoint: support and query from different glyph pairs (used "
        "throughout). Standard: images drawn at random, so a glyph and its augmented copy can fall on opposite sides of "
        "an episode. Originals: original glyphs only, no augmented image. Differences from the disjoint rule in "
        "parentheses.", "tab:sampler", "llccc",
        "\\textbf{Method} & \\textbf{Setting} & \\textbf{Disjoint} & \\textbf{Standard} & \\textbf{Originals only} \\\\",
        rows, size="\\footnotesize", extra_labels=("tab:originals",)))
    numbers["samplers"] = {mode: {"range": [min(d.values()), max(d.values())],
                                  "mean": round(float(np.mean(list(d.values()))), 2)} for mode, d in diffs.items()}


def pretrained():
    rows, out = [], {}
    for name, label in (("resnet50_imagenet", "ResNet-50 (ImageNet), frozen"), ("dinov2_small", "DINOv2 ViT-S/14, frozen")):
        core = result(f"frozen-{name}")["evaluation"]["core"]
        out[name] = {k: [core[f"protonet/{k}"]["acc"], core[f"protonet/{k}"]["ci95"]] for k in ("5w1s", "5w5s", "20w5s")}
        rows.append(f"{label} & " + " & ".join(f"${v[0]:.2f} \\pm {v[1]:.2f}$" for v in out[name].values()) + " \\\\")
    rows.append("\\midrule")
    for e in ("resnet18_imagenet", "conv6"):
        rows.append(f"{ENCODERS[e]}, fine-tuned & " if e != "conv6" else "Conv-6, trained & ")
        rows[-1] += " & ".join(pm(values(enc(e), "core", f"protonet/{k}")) for k in ("5w1s", "5w5s", "20w5s")) + " \\\\"
    write("pretrained", table(
        "table", "Pretrained encoders on Protocol 1 (ProtoNet; accuracy \\%). Frozen rows: features at $224 \\times 224$, "
        "one deterministic run, 95\\% confidence half-width over 1,000 episodes. Trained rows: $56 \\times 56$, mean "
        "$\\pm$ standard deviation over five seeds.", "tab:pretrained", "lccc",
        "\\textbf{Encoder} & \\textbf{5w 1s} & \\textbf{5w 5s} & \\textbf{20w 5s} \\\\", rows, size="\\footnotesize"))
    numbers["frozen"] = out


def within():
    rows, out = [], {}
    for s in SCRIPTS:
        runs = [r["supervised"] for r in seeds(f"within-{s}")]
        a = np.array([r["acc"] for r in runs])
        out[s] = m_sd(a)
        rows.append(f"{NAMES[s]} & {runs[0]['classes']} & {runs[0]['train_images']:,} & {runs[0]['test_images']} & {pm(a)} \\\\")
    write("within", table(
        "table", "Within-script supervised Conv-6 classifiers (Section~\\ref{sec:within_script}): trained on glyph pairs "
        "0--19 and tested on pairs 20--24 of every class (accuracy \\%, mean $\\pm$ standard deviation over five seeds).",
        "tab:within_script", "lcccc",
        "\\textbf{Script} & \\textbf{Classes} & \\textbf{Train} & \\textbf{Test} & \\textbf{Accuracy (\\%)} \\\\",
        rows, size="\\footnotesize"))
    numbers["within"] = out


def seed_runs():
    rows = []
    keys = ["protonet/5w1s", "protonet/5w5s", "protonet/20w5s", "laplacianshot/5w1s", "laplacianshot/5w5s"]
    epochs = {}
    for e, label in ENCODERS.items():
        for s, r in enumerate(seeds(enc(e))):
            t = r["training"]
            epochs.setdefault(e, []).append((t["epochs_run"], t["best_epoch"]))
            rows.append(f"{label if s == 0 else ''} & {s} & {t['epochs_run']} & {t['best_epoch']} & "
                        + " & ".join(f"{r['evaluation']['core'][k]['acc']:.2f}" for k in keys) + " \\\\")
        rows.append("\\addlinespace[2pt]")
    write("seed_runs", table(
        "table*", "Every training run behind Table~\\ref{tab:seeds}: epochs run, epoch of the selected checkpoint, and "
        "test accuracy (\\%) on 1,000 source-disjoint episodes (LS = LaplacianShot).", "tab:seed_runs", "lcccccccc",
        "\\textbf{Encoder} & \\textbf{Seed} & \\textbf{Epochs} & \\textbf{Best} & \\textbf{5w 1s} & \\textbf{5w 5s} & "
        "\\textbf{20w 5s} & \\textbf{LS 5w 1s} & \\textbf{LS 5w 5s} \\\\", rows[:-1], size="\\footnotesize"))
    numbers["epochs"] = {e: {"epochs_run": [a for a, _ in v], "best_epoch": [b for _, b in v]} for e, v in epochs.items()}


def genealogy():
    g = json.loads((runs_dir() / "genealogy.json").read_text(encoding="utf-8"))
    titles = {"main": "Figure~\\ref{fig:cladogram}", "kirat_sister_of_tibetan": "Kirat sister of Tibetan",
              "bhujimol_via_licchavi": "Bhujimol via the Licchavi line",
              "tibetan_via_siddhamatrka": "Tibetan via Siddham\\=atr\\d{k}\\=a",
              "nagari_via_siddhamatrka": "N\\=agar\\={\\i} via Siddham\\=atr\\d{k}\\=a",
              "all_three_alternatives": "Last three combined"}
    rows = []
    for name, entry in g["trees"].items():
        cells = []
        for key in ("structure", "loso", "single"):
            a = entry[key]
            cells += [f"${a['pearson_r']:+.2f}$", f"${a['mantel_p']:.2f}$"]
        rows.append(f"{titles.get(name, name)} & " + " & ".join(cells) + " \\\\")
    write("tree_sensitivity", table(
        "table*", "Genealogy tests on the main and alternative trees: Pearson $r$ and exact Mantel $p$ (5,040 "
        "permutations) between tree distance and structural distance (21 script pairs), leave-one-script-out accuracy, "
        "and single-script transfer accuracy (42 off-diagonal cells each).", "tab:tree_sensitivity", "lcccccc",
        "& \\multicolumn{2}{c}{\\textbf{Structure}} & \\multicolumn{2}{c}{\\textbf{LOSO}} & \\multicolumn{2}{c}{\\textbf{Single-script}} \\\\\n"
        "\\textbf{Tree} & $r$ & $p$ & $r$ & $p$ & $r$ & $p$ \\\\", rows, size="\\footnotesize"))
    alt = [e for n, e in g["trees"].items() if n != "main"]
    numbers["genealogy"] = {
        "main": {k: g["trees"]["main"][k] for k in ("structure", "loso", "single")},
        "alternatives": {k: {"max_abs_r": max(abs(e[k]["pearson_r"]) for e in alt),
                             "min_mantel_p": min(e[k]["mantel_p"] for e in alt)} for k in ("structure", "loso", "single")},
        "tree_distance_range": [int(np.min(np.array(g["trees"]["main"]["tree_distance"])[~np.eye(7, dtype=bool)])),
                                int(np.max(g["trees"]["main"]["tree_distance"]))]}


if __name__ == "__main__":
    for step in (encoders, resolution, wayshot, perscript, methods, omniglot, loso_single, confusion, degradation,
                 samplers, pretrained, within, seed_runs, genealogy):
        step()
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    print(f"wrote {len(list(OUT.glob('*.tex')))} tables and numbers.json to {OUT}")
