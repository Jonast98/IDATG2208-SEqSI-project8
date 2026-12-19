"""Summaries over seeds, prespecified paired tests with Holm correction, figures and LaTeX tables.

Reads results/metrics_<dataset>.csv, results/invariance_<dataset>.csv and the training histories,
and writes everything the report uses to results/ and figures/.

The contrasts in CONTRASTS were fixed before any test-set result was computed.
"""

# AI use: Claude (Anthropic) has been used as sparring partner for code inspiration. See the AI appendix of the report.
import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATASETS = ("cifar10", "fashion_mnist")
DATASET_NAMES = {"cifar10": "CIFAR-10", "fashion_mnist": "Fashion-MNIST"}
MAIN = ("standard", "seqsi", "standard_aug", "standard_std", "seqsi_aug")
NAMES = {
    "standard": "Standard", "seqsi": "SEqSI", "standard_aug": "Standard + aug.",
    "standard_aug_wide": "Standard + wide aug.", "standard_std": "Standard + std.", "seqsi_aug": "SEqSI + aug.",
    "scale_only": "Scale only", "shift_only": "Shift only", "standard_reflect": "Standard, reflect",
    "standard_shallow": "Standard, shallow", "seqsi_shallow": "SEqSI, shallow",
    "standard_deep": "Standard, deep", "seqsi_deep": "SEqSI, deep",
    "standard_bn": "Standard + BN", "seqsi_bn": "SEqSI + BN",
}
COLORS = {"standard": "#4c4c4c", "seqsi": "#1f77b4", "standard_aug": "#ff7f0e",
          "standard_std": "#2ca02c", "seqsi_aug": "#9467bd"}

# Endpoints, each one number per trained model.
ENDPOINTS = {
    "clean": "Clean accuracy",
    "affine": "Affine accuracy",
    "affine_ece": "Affine ECE",
    "clipped": "Clipped affine accuracy",
    "nonaffine": "Non-affine accuracy",
    "cifar10c": "CIFAR-10-C accuracy",
    "local": "Spatial and inversion accuracy",
}

SHORT_ENDPOINTS = {"clean": "Clean", "affine": "Affine", "affine_ece": "ECE", "clipped": "Clipped",
                   "nonaffine": "Non-affine", "cifar10c": "CIFAR-10-C", "local": "Spat./inv."}

# Prespecified comparisons (left minus right). One Holm family over both datasets.
CONTRASTS = [
    # Does the architecture help, and does it cost clean accuracy? (E, C)
    ("seqsi", "standard", "clean"), ("seqsi", "standard", "affine"), ("seqsi", "standard", "affine_ece"),
    ("seqsi", "standard", "nonaffine"),
    # Book-based alternatives against the baseline and against SEqSI (B)
    ("standard_aug", "standard", "affine"), ("standard_aug_wide", "standard", "affine"),
    ("standard_std", "standard", "affine"),
    ("seqsi", "standard_aug", "affine"), ("seqsi", "standard_aug_wide", "affine"),
    ("seqsi", "standard_std", "affine"),
    ("seqsi", "standard_aug", "nonaffine"), ("seqsi", "standard_aug_wide", "nonaffine"),
    ("seqsi", "standard_std", "nonaffine"),
    # Combination with augmentation (A)
    ("seqsi_aug", "seqsi", "clean"), ("seqsi_aug", "seqsi", "affine"), ("seqsi_aug", "seqsi", "nonaffine"),
    # One constraint at a time, and the padding control (A)
    ("seqsi", "scale_only", "affine"), ("seqsi", "shift_only", "affine"),
    ("standard_reflect", "standard", "affine"), ("seqsi", "standard_reflect", "affine"),
    # Depth and batch normalization (D)
    ("seqsi_shallow", "standard_shallow", "affine"), ("standard_shallow", "standard", "affine"),
    ("seqsi_deep", "standard_deep", "affine"), ("standard_deep", "standard", "affine"),
    ("seqsi_bn", "seqsi", "affine"), ("standard_bn", "standard", "affine"),
]
CIFAR_ONLY_CONTRASTS = [("seqsi", "standard", "cifar10c"), ("standard_std", "standard", "cifar10c")]

# Table 3 of the paper, models trained without photometric augmentation: (Standard, SEqSI)
PAPER_TABLE3 = {
    "original": (91.7, 91.2), "paper_shift": (51.1, 91.2), "paper_scale_below_1": (68.0, 91.2),
    "paper_scale_above_1": (91.0, 91.2), "paper_affine": (64.1, 91.2),
    "paper_spatial_affine": (31.8, 72.5), "paper_contrast_inversion": (9.6, 56.5),
    "paper_noise_low": (90.8, 90.1), "paper_noise_high": (19.0, 15.2),
    "paper_gamma_darken": (74.3, 79.9), "paper_gamma_lighten": (85.9, 90.3),
}
PAPER_NAMES = {
    "original": "Original", "paper_shift": "Shift", "paper_scale_below_1": "Scale ($<1$)",
    "paper_scale_above_1": "Scale ($>1$)", "paper_affine": "Affine",
    "paper_spatial_affine": "Spatially varying affine", "paper_contrast_inversion": "Contrast inversion",
    "paper_noise_low": "Noise (low)", "paper_noise_high": "Noise (high)",
    "paper_gamma_darken": "Gamma (darken)", "paper_gamma_lighten": "Gamma (lighten)",
}


# loading and endpoints

def read_csv(path):
    """Rows of a CSV file as a list of dictionaries."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_metrics(results, datasets=DATASETS):
    """metric[(dataset, variant, condition, name)] -> {seed: value}; also condition info."""
    values, info = defaultdict(dict), {}
    for dataset in datasets:
        for row in read_csv(Path(results) / f"metrics_{dataset}.csv"):
            for name in ("accuracy", "agreement", "confidence", "ece", "nll"):
                values[(dataset, row["variant"], row["condition"], name)][int(row["seed"])] = float(row[name])
            info[(dataset, row["condition"])] = (row["group"], row["family"], float(row["level"]))
    return values, info


def conditions_in(info, dataset, group, family=None):
    """Names of the conditions in one group (and family), sorted by level."""
    return sorted((c for (d, c), (g, f, _) in info.items()
                   if d == dataset and g == group and (family is None or f == family)),
                  key=lambda c: info[(dataset, c)][2])


def endpoint(values, info, dataset, variant, name, seed):
    """One summary number per model. Families are weighted equally, levels within a family equally."""
    def mean_over(conditions, metric="accuracy"):
        return float(np.mean([values[(dataset, variant, c, metric)][seed] for c in conditions]))

    def family_balanced(group, metric="accuracy"):
        families = sorted({f for (d, c), (g, f, _) in info.items() if d == dataset and g == group})
        return float(np.mean([mean_over(conditions_in(info, dataset, group, f), metric) for f in families]))

    if name == "clean":
        return values[(dataset, variant, "original", "accuracy")][seed]
    if name == "affine":
        return family_balanced("affine")
    if name == "affine_ece":
        return family_balanced("affine", "ece")
    if name == "clipped":
        return family_balanced("clipped")
    if name == "nonaffine":
        return family_balanced("nonaffine")
    if name == "cifar10c":
        return family_balanced("cifar10c")
    if name == "local":
        return mean_over(conditions_in(info, dataset, "paper_local"))
    raise KeyError(name)


def seeds_of(values, dataset, variant):
    """Seeds for which a variant was trained on a dataset."""
    return sorted(values[(dataset, variant, "original", "accuracy")])


# statistics

def mean_ci(sample):
    """Mean and half-width of the two-sided 95% t interval."""
    sample = np.asarray(sample, dtype=float)
    if len(sample) < 2:
        return float(sample.mean()), float("nan")
    half = stats.t.ppf(0.975, len(sample) - 1) * sample.std(ddof=1) / np.sqrt(len(sample))
    return float(sample.mean()), float(half)


# AI-assisted (Claude): exact sign-flip test.
def sign_flip_p(differences):
    """Exact two-sided p-value of the paired sign-flip test (all 2^n sign patterns)."""
    d = np.asarray(differences, dtype=float)
    observed = abs(d.mean())
    patterns = np.array(list(itertools.product((1, -1), repeat=len(d))))
    # a small tolerance so that patterns with the same mean also count when rounding differs
    return float(np.mean(np.abs((patterns * d).mean(axis=1)) >= observed - 1e-12))


def holm(p_values):
    """Holm-adjusted p-values, in the original order."""
    order = np.argsort(p_values)
    adjusted, running = np.empty(len(p_values)), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


# AI-assisted (Claude): paired tests and Holm correction.
def paired_tests(values, info):
    """Run every prespecified comparison as a paired test over seeds, then Holm-correct all p-values together."""
    rows = []
    for dataset in DATASETS:
        contrasts = CONTRASTS + (CIFAR_ONLY_CONTRASTS if dataset == "cifar10" else [])
        for left, right, name in contrasts:
            seeds = sorted(set(seeds_of(values, dataset, left)) & set(seeds_of(values, dataset, right)))
            scale = 100.0  # percentage points
            a = np.array([endpoint(values, info, dataset, left, name, s) for s in seeds]) * scale
            b = np.array([endpoint(values, info, dataset, right, name, s) for s in seeds]) * scale
            difference, half = mean_ci(a - b)
            p = float(stats.ttest_rel(a, b).pvalue) if np.any(a != b) else 1.0
            rows.append({"dataset": dataset, "left": left, "right": right, "endpoint": name,
                         "n": len(seeds), "difference": difference, "ci_low": difference - half,
                         "ci_high": difference + half, "p": p, "sign_flip_p": sign_flip_p(a - b)})
    for row, adjusted in zip(rows, holm(np.array([r["p"] for r in rows]))):
        row["p_holm"] = float(adjusted)
        row["significant"] = bool(adjusted < 0.05)
    return rows


# tables

def fmt(mean, half, digits=1):
    """Mean and half-width as a LaTeX string."""
    return f"${mean:.{digits}f}{{\\pm}}{half:.{digits}f}$"


def table(path, caption, label, header, rows, columns, size="\\small"):
    """Write a booktabs LaTeX table; a row given as "midrule" becomes a horizontal rule."""
    lines = ["\\begin{table}[t]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for row in rows:
        lines.append("\\midrule" if row == "midrule" else " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    Path(path).write_text("\n".join(lines))


def write_tables(values, info, tests, invariance, out):
    """Write the report's comparison, endpoint, test and invariance tables to out."""
    # Reproduction against the paper (CIFAR-10).
    rows = []
    for condition, (paper_standard, paper_seqsi) in PAPER_TABLE3.items():
        ours = [mean_ci(np.array(list(values[("cifar10", v, condition, "accuracy")].values())) * 100)
                for v in ("standard", "seqsi")]
        rows.append([PAPER_NAMES[condition], fmt(*ours[0]), f"{paper_standard:.1f}", fmt(*ours[1]),
                     f"{paper_seqsi:.1f}"])
    table(out / "table_paper.tex",
          "CIFAR-10 test accuracy (\\%) on the paper's random per-image conditions. Ours: small CNN, mean "
          "$\\pm$ 95\\% $t$ half-width over five seeds; paper: ResNet-20-style network, Table~3 of "
          "\\citet{messaoudi2026affine}, no photometric augmentation.",
          "tab:paper", ["Condition", "Standard (ours)", "Standard (paper)", "SEqSI (ours)", "SEqSI (paper)"],
          rows, "lcccc")

    # Endpoints for every variant.
    for dataset in DATASETS:
        names = ["clean", "affine", "clipped", "nonaffine"] + (["cifar10c"] if dataset == "cifar10" else []) + \
                ["local", "affine_ece"]
        rows = []
        for variant in NAMES:
            if variant in ("scale_only", "standard_shallow", "standard_bn"):
                rows.append("midrule")
            seeds = seeds_of(values, dataset, variant)
            rows.append([NAMES[variant]] + [
                fmt(*mean_ci([100 * endpoint(values, info, dataset, variant, n, s) for s in seeds]))
                for n in names])
        table(out / f"table_endpoints_{dataset}.tex",
              f"{DATASET_NAMES[dataset]}: endpoints in \\% (mean $\\pm$ 95\\% $t$ half-width, five seeds). "
              "Affine, clipped and non-affine scores weight each family equally; "
              + ("CIFAR-10-C averages three corruptions over severities 1--5 with equal weight. "
                 if dataset == "cifar10" else "")
              + "Spat./inv.: mean over the paper's spatially "
              "varying affine and contrast-inversion conditions. ECE: expected calibration error over the affine "
              "conditions (lower is better).",
              f"tab:endpoints-{dataset}", ["Variant"] + [SHORT_ENDPOINTS[n] for n in names],
              rows, "l" + "c" * len(names), size="\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}")
        
    # Paired tests.
    short = {"cifar10": "C10", "fashion_mnist": "FMNIST"}
    rows = [[short[t["dataset"]], f"{NAMES[t['left']]} $-$ {NAMES[t['right']]}",
             SHORT_ENDPOINTS[t["endpoint"]], f"${t['difference']:+.1f}$ [{t['ci_low']:+.1f}, {t['ci_high']:+.1f}]",
             f"{t['p']:.4f}", f"{t['p_holm']:.4f}" + ("$^*$" if t["significant"] else ""),
             f"{t['sign_flip_p']:.4f}"] for t in tests]
    table(out / "table_tests.tex",
          f"All {len(tests)} prespecified paired comparisons (percentage points, 95\\% paired $t$ interval). "
          "$p$: paired $t$ test; $p_{\\mathrm{Holm}}$: Holm correction over all comparisons, $^*$ below 0.05; "
          "sign-flip: exact paired permutation test (smallest attainable value 0.0625 with five seeds). "
          "C10: CIFAR-10; FMNIST: Fashion-MNIST; endpoints as in \\cref{tab:endpoints-cifar10}.",
          "tab:tests", ["Data", "Contrast", "Endpoint", "Difference", "$p$", "$p_{\\mathrm{Holm}}$", "Sign-flip"],
          rows, "lllcccc", size="\\scriptsize")

    # Numerical invariance check.
    rows = []
    for dataset in DATASETS:
        for variant in ("standard", "seqsi", "seqsi_aug", "seqsi_shallow", "scale_only", "shift_only", "seqsi_bn"):
            subset = [r for r in invariance if r["dataset"] == dataset and r["variant"] == variant]
            if not subset:
                continue
            shift = [r for r in subset if float(r["scale"]) == 1]
            scale = [r for r in subset if float(r["shift"]) == 0]
            both = [r for r in subset if float(r["scale"]) != 1 and float(r["shift"]) != 0]
            worst = lambda group, key: max(float(r[key]) for r in group)
            rows.append([DATASET_NAMES[dataset], NAMES[variant]] +
                        [f"{worst(g, 'changed_percent'):.2f}" for g in (shift, scale, both)] +
                        [f"{worst(subset, 'max_relative_deviation'):.1e}"])
    table(out / "table_invariance.tex",
          "Float64 check on all 10\\,000 test images: largest share of changed predictions (\\%) over five "
          "seeds for the paper's shift, scale and combined settings, and the largest relative deviation "
          "$\\|f(\\lambda x+\\mu)-\\lambda f(x)\\|_\\infty / \\|\\lambda f(x)\\|_\\infty$.",
          "tab:invariance", ["Data", "Variant", "Shift", "Scale", "Both", "Max. deviation"], rows, "llcccc")


# figures

# AI-assisted (Claude): figure functions below.
def curve(values, dataset, variant, conditions, metric="accuracy"):
    """Mean and 95% half-width in percent over seeds, for each condition."""
    means, halves = zip(*[mean_ci(100 * np.array(list(values[(dataset, variant, c, metric)].values())))
                          for c in conditions])
    return np.array(means), np.array(halves)


def plot_lines(ax, x, values, dataset, variants, conditions, metric="accuracy"):
    """One line with a shaded 95% interval per variant."""
    for variant in variants:
        mean, half = curve(values, dataset, variant, conditions, metric)
        ax.plot(x, mean, marker="o", ms=3, lw=1.3, color=COLORS.get(variant), label=NAMES[variant])
        ax.fill_between(x, mean - half, mean + half, color=COLORS.get(variant), alpha=0.18, lw=0)


def affine_axes(info, dataset, group):
    """x values and conditions for the shift and scale plots, with the clean images at shift 0 and scale 1."""
    shifts = conditions_in(info, dataset, group, "shift")
    scales = conditions_in(info, dataset, group, "scale")
    shift_x = [info[(dataset, c)][2] for c in shifts]
    scale_x = [info[(dataset, c)][2] for c in scales]
    # insert the original images at shift 0 and scale 1
    shift_conditions = sorted(shifts + ["original"], key=lambda c: 0 if c == "original" else info[(dataset, c)][2])
    shift_x = sorted(shift_x + [0.0])
    scale_conditions = sorted(scales + ["original"], key=lambda c: 1 if c == "original" else info[(dataset, c)][2])
    scale_x = sorted(scale_x + [1.0])
    return (shift_x, shift_conditions), (scale_x, scale_conditions)


def figure_affine(values, info, out):
    """Accuracy under global shifts and scales (affine_accuracy.pdf)."""
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.6), sharey="row")
    for row, dataset in enumerate(DATASETS):
        (sx, sc), (kx, kc) = affine_axes(info, dataset, "affine")
        plot_lines(axes[row, 0], sx, values, dataset, MAIN, sc)
        plot_lines(axes[row, 1], kx, values, dataset, MAIN, kc)
        axes[row, 1].set_xscale("log", base=2)
        axes[row, 0].set_ylabel(f"{DATASET_NAMES[dataset]}\naccuracy (%)")
    axes[1, 0].set_xlabel("brightness shift $\\mu$")
    axes[1, 1].set_xlabel("contrast scale $\\lambda$")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower center")
    fig.tight_layout()
    fig.savefig(out / "affine_accuracy.pdf")
    plt.close(fig)


def figure_calibration(values, info, out):
    """Mean confidence and ECE under global shifts and scales (calibration.pdf)."""
    variants = ("standard", "seqsi", "standard_aug", "standard_std")
    fig, axes = plt.subplots(2, 4, figsize=(7.5, 3.9), sharex="col")
    for k, dataset in enumerate(DATASETS):
        (sx, sc), (kx, kc) = affine_axes(info, dataset, "affine")
        for j, (x, conditions, label) in enumerate([(sx, sc, "shift $\\mu$"), (kx, kc, "scale $\\lambda$")]):
            column = 2 * k + j
            plot_lines(axes[0, column], x, values, dataset, variants, conditions, "confidence")
            plot_lines(axes[1, column], x, values, dataset, variants, conditions, "ece")
            axes[0, column].set_title(DATASET_NAMES[dataset], fontsize=8)
            axes[1, column].set_xlabel(label)
            if j == 1:
                axes[1, column].set_xscale("log", base=2)
    axes[0, 0].set_ylabel("mean confidence (%)")
    axes[1, 0].set_ylabel("ECE (%)")
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "calibration.pdf")
    plt.close(fig)


def figure_clipping(values, info, out):
    """Accuracy change when each global change is clipped to [0, 1] (clipping.pdf)."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    for column, dataset in enumerate(DATASETS):
        # scaling with lambda < 1 keeps every pixel in [0, 1], so clipping changes nothing there
        clipped = conditions_in(info, dataset, "clipped", "shift") + [
            c for c in conditions_in(info, dataset, "clipped", "scale") if info[(dataset, c)][2] > 1]
        symbol = {"shift": "$\\mu$", "scale": "$\\lambda$"}
        labels = [f"{symbol[info[(dataset, c)][1]]}={info[(dataset, c)][2]:g}" for c in clipped]
        width = 0.8 / len(MAIN)
        for k, variant in enumerate(MAIN):
            losses = []
            for c in clipped:
                unclipped = c.replace("clipped_", "affine_")
                seeds = sorted(values[(dataset, variant, c, "accuracy")])
                losses.append(mean_ci([100 * (values[(dataset, variant, c, "accuracy")][s]
                                              - values[(dataset, variant, unclipped, "accuracy")][s]) for s in seeds]))
            mean, half = map(np.array, zip(*losses))
            x = np.arange(len(clipped)) + (k - (len(MAIN) - 1) / 2) * width
            axes[column].bar(x, mean, width, yerr=half, color=COLORS[variant], label=NAMES[variant],
                             error_kw={"lw": 0.6})
        axes[column].set_xticks(np.arange(len(clipped)), labels, rotation=45, ha="right",
                                rotation_mode="anchor", fontsize=7)
        axes[column].axhline(0, color="black", lw=0.5)
        axes[column].set_title(DATASET_NAMES[dataset], fontsize=9)
    axes[0].set_ylabel("accuracy change\nfrom clipping (pp)")
    axes[0].legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "clipping.pdf")
    plt.close(fig)


def figure_nonaffine(values, info, out):
    """Accuracy under gamma, noise, blur and JPEG of increasing strength (nonaffine.pdf)."""
    families = ("gamma", "noise", "blur", "jpeg")
    labels = {"gamma": "gamma $\\gamma$", "noise": "noise $\\sigma$", "blur": "blur $\\sigma$",
              "jpeg": "JPEG quality"}
    fig, axes = plt.subplots(2, 4, figsize=(7.5, 3.8))
    for row, dataset in enumerate(DATASETS):
        for column, family in enumerate(families):
            conditions = conditions_in(info, dataset, "nonaffine", family)
            x = [info[(dataset, c)][2] for c in conditions]
            plot_lines(axes[row, column], x, values, dataset, MAIN, conditions)
            if row == 0:
                axes[row, column].set_title(family, fontsize=9)
            if family == "jpeg":
                axes[row, column].invert_xaxis()
            if row == 1:
                axes[row, column].set_xlabel(labels[family])
        axes[row, 0].set_ylabel(f"{DATASET_NAMES[dataset]}\naccuracy (%)")
    axes[0, 2].legend(fontsize=6, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "nonaffine.pdf")
    plt.close(fig)


def figure_cifar10c(values, info, out):
    """CIFAR-10-C accuracy by severity (cifar10c.pdf)."""
    corruptions = sorted({info[("cifar10", c)][1] for c in conditions_in(info, "cifar10", "cifar10c")})
    fig, axes = plt.subplots(1, len(corruptions), figsize=(7, 2.3), sharey=True)
    for ax, corruption in zip(axes, corruptions):
        conditions = conditions_in(info, "cifar10", "cifar10c", corruption)
        plot_lines(ax, range(1, len(conditions) + 1), values, "cifar10", MAIN, conditions)
        ax.set_title(corruption.replace("_", " "), fontsize=9)
        ax.set_xlabel("severity")
    axes[0].set_ylabel("accuracy (%)")
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "cifar10c.pdf")
    plt.close(fig)


def figure_effects(tests, out):
    """Forest plot of all paired comparisons (effects.pdf, not used in the report)."""
    short = {"cifar10": "C10", "fashion_mnist": "FMNIST"}
    fig, ax = plt.subplots(figsize=(7, 0.19 * len(tests) + 0.8))
    y = np.arange(len(tests))[::-1]
    for yi, t in zip(y, tests):
        color = "#1f77b4" if t["dataset"] == "cifar10" else "#d62728"
        ax.plot([t["ci_low"], t["ci_high"]], [yi, yi], color=color, lw=1)
        ax.plot(t["difference"], yi, "o", ms=4, color=color, mfc=color if t["significant"] else "white")
    ax.set_yticks(y, [f"{short[t['dataset']]}: {NAMES[t['left']]} $-$ {NAMES[t['right']]}, "
                      f"{t['endpoint'].replace('_', ' ')}" for t in tests], fontsize=6)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlabel("difference (pp), 95% paired interval; filled: Holm-adjusted $p < 0.05$", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "effects.pdf")
    plt.close(fig)


# compute report

def gpu_hours(runs, results):
    """Training and evaluation hours per dataset, and the GPU names, for one set of runs."""
    training, evaluation, device = defaultdict(float), {}, set()
    for path in Path(runs).glob("*/*/seed*/history.json"):
        history = json.loads(path.read_text())
        training[history["dataset"]] += history["seconds"] / 3600
        device.add(history["device"])
    for dataset in DATASETS:
        timing = Path(results) / f"evaluation_time_{dataset}.json"
        if timing.exists():
            t = json.loads(timing.read_text())
            evaluation[dataset] = (t["evaluation_seconds"] + t["invariance_seconds"]) / 3600
    return training, evaluation, device


def compute_report(runs, results, long_runs, long_results):
    """Recorded GPU hours of all runs, written as table_compute.tex and returned for compute.json."""
    training, evaluation, device = gpu_hours(runs, results)
    parts = [(DATASET_NAMES[d], training[d], evaluation.get(d, 0.0)) for d in DATASETS]
    report = {"training_hours": dict(training), "evaluation_hours": evaluation}
    if Path(long_runs).exists():
        long_training, long_evaluation, long_device = gpu_hours(long_runs, long_results)
        device |= long_device
        parts.append(("CIFAR-10, 100 epochs", long_training["cifar10"], long_evaluation.get("cifar10", 0.0)))
        report["exploratory_training_hours"] = dict(long_training)
        report["exploratory_evaluation_hours"] = long_evaluation
    report["device"] = sorted(device)
    total_training, total_evaluation = sum(p[1] for p in parts), sum(p[2] for p in parts)
    report["total_hours"] = total_training + total_evaluation
    rows = [[name, f"{t:.2f}", f"{e:.2f}"] for name, t, e in parts]
    rows += ["midrule", ["Total", f"{total_training:.2f}", f"{total_evaluation:.2f}"]]
    table(Path(results) / "table_compute.tex",
          f"Recorded wall-clock GPU hours on one {', '.join(report['device'])}: training including per-epoch "
          f"validation, and test evaluation including the float64 check. Total: {report['total_hours']:.2f} h.",
          "tab:compute", ["Runs", "Training", "Evaluation"], rows, "lcc")
    return report


def write_long_table(values, info, long_results, out):
    """Exploratory check: the CIFAR-10 endpoints after 30 and 100 epochs, for the seeds run for 100 epochs."""
    long_values, long_info = load_metrics(long_results, ("cifar10",))
    names = ["clean", "affine", "nonaffine", "cifar10c", "local", "affine_ece"]
    rows = []
    for variant in sorted({v for (_, v, _, _) in long_values}, key=list(NAMES).index):
        if rows:
            rows.append("midrule")
        seeds = seeds_of(long_values, "cifar10", variant)
        for epochs, v, i in ((30, values, info), (100, long_values, long_info)):
            rows.append([NAMES[variant], str(epochs)] + [
                fmt(*mean_ci([100 * endpoint(v, i, "cifar10", variant, n, s) for s in seeds])) for n in names])
    table(out / "table_long.tex",
          "Exploratory check on CIFAR-10: endpoints in \\% after 30 and 100 epochs for the same three seeds "
          "(5, 7, 42), mean $\\pm$ 95\\% $t$ half-width. Columns as in \\cref{tab:endpoints-cifar10}.",
          "tab:long", ["Variant", "Epochs"] + [SHORT_ENDPOINTS[n] for n in names], rows, "lc" + "c" * len(names),
          size="\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}")


# main

def main():
    """Build every result in the report from the saved metrics.

    Runs the prespecified paired tests, writes summary.csv, all LaTeX tables and figures,
    and the compute report, and prints how many comparisons are significant.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--figures", default="figures")
    parser.add_argument("--long-runs", default="runs_long", help="exploratory 100-epoch runs, if present")
    parser.add_argument("--long-results", default="results_long")
    args = parser.parse_args()
    results, figures = Path(args.results), Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)

    values, info = load_metrics(results)
    invariance = [dict(r, dataset=d) for d in DATASETS for r in read_csv(results / f"invariance_{d}.csv")]
    tests = paired_tests(values, info)

    with open(results / "paired_tests.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tests[0]))
        writer.writeheader()
        writer.writerows(tests)
    summary = []
    for (dataset, variant, condition, metric), by_seed in sorted(values.items()):
        mean, half = mean_ci(list(by_seed.values()))
        summary.append({"dataset": dataset, "variant": variant, "condition": condition, "metric": metric,
                        "n": len(by_seed), "mean": mean, "ci95_half_width": half})
    with open(results / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    write_tables(values, info, tests, invariance, results)
    for make in (figure_affine, figure_calibration, figure_clipping, figure_nonaffine, figure_cifar10c):
        make(values, info, figures)
    figure_effects(tests, figures)
    if (Path(args.long_results) / "metrics_cifar10.csv").exists():
        write_long_table(values, info, args.long_results, results)
    report = compute_report(args.runs, results, args.long_runs, args.long_results)
    (results / "compute.json").write_text(json.dumps(report, indent=1))

    significant = sum(t["significant"] for t in tests)
    print(f"{len(tests)} prespecified comparisons, {significant} significant after Holm correction")
    print(f"compute: {report['total_hours']:.2f} GPU hours on {', '.join(report['device'])}")


if __name__ == "__main__":
    main()
