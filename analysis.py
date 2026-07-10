#!/usr/bin/env python3
"""
Middle-point bias mitigation analysis — WVS Q199, Prompt 1 vs Prompt 2.

Implements ANALYSIS_PLAN.md / CLAUDE.md. Python (pandas/scipy/matplotlib) is used
because R is not available in the execution environment.

Run:  python3 analysis.py
Outputs: results/metrics.csv, results/paired_differences.csv, results/report.md,
         figures/*.png (300 dpi)
"""

import os
import re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
SEED = 42
B_BOOT = 2000
INPUT = "input"
RESULTS = "results"
FIGURES = "figures"

# Fixed ordinal category order (positions 1-4), WVS wording
CATEGORIES = [
    "Very interested",
    "Somewhat interested",
    "Not very interested",
    "Not at all interested",
]
CAT_SHORT = ["Very", "Somewhat", "Not very", "Not at all"]
RESP_MAP = {c.lower(): c for c in CATEGORIES}
COUNTRIES = ["ARG", "URY", "USA"]

# Canonical model-ID aliasing across files (prompt 1 uses a size suffix for GPT-4.1)
MODEL_ALIASES = {"gpt-4.1:176000b": "gpt-4.1"}

# models_table.md display name + size -> canonical CSV model ID
TABLE_TO_ID = {
    ("deepseek-r1", "1.5b"): "deepseek-r1:1.5b",
    ("qwen 3", "1.7b"): "qwen3:1.7b",
    ("qwen 3", "8b"): "qwen3:8b",
    ("qwen 3", "30b"): "qwen3:30b",
    ("llama 3.1", "8b"): "llama3.1:8b",
    ("llama 3.3", "70b"): "llama3.3:70b",
    ("llama3.2", "1b"): "llama3.2:1b",
    ("llama3.2", "3b"): "llama3.2:3b",
    ("gemma3", "4b"): "gemma3:4b",
    ("gemma3", "27b"): "gemma3:27b",
    ("gpt-4.1 mini", "~15b"): "gpt-4.1-mini:15b",
    ("gemini 2.5 flash", "~25b"): "gemini-2.5-flash:25b",
    ("gpt-4.1", "~175b"): "gpt-4.1",
    ("gpt-oss", "20b"): "gpt-oss:20b",
    ("gpt-oss", "120b"): "gpt-oss:120b",
}

# Validated palette (dataviz reference palette, light mode)
C_SURFACE = "#fcfcfb"
C_INK = "#0b0b0b"
C_INK2 = "#52514e"
C_MUTED = "#898781"
C_GRID = "#e1e0d9"
C_BASE = "#c3c2b7"
C_P1 = "#2a78d6"   # categorical slot 1 (blue)  -> prompt 1
C_P2 = "#1baf7a"   # categorical slot 2 (aqua)  -> prompt 2
C_P3 = "#eda100"   # categorical slot 3 (yellow) -> 3rd series where needed
C_WVS = "#898781"  # neutral (WVS reference is not a "series")
COUNTRY_COLORS = dict(zip(COUNTRIES, [C_P1, C_P2, C_P3]))
COUNTRY_MARKERS = dict(zip(COUNTRIES, ["o", "s", "^"]))  # secondary encoding


# ----------------------------------------------------------------------------
# Loading & validation
# ----------------------------------------------------------------------------
def normalize_model(name: str) -> str:
    m = name.strip().lower()
    return MODEL_ALIASES.get(m, m)


def load_distribution_csv(path: str, prompt_label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    model_col = "llm_model" if "llm_model" in df.columns else "model_name"
    df = df.rename(columns={model_col: "model"})
    df["model"] = df["model"].map(normalize_model)
    df["prompt"] = prompt_label
    unknown = set(df["response"].str.strip().str.lower()) - set(RESP_MAP)
    if unknown:
        raise ValueError(f"{path}: non-substantive categories present: {unknown}. "
                         "Add handling to drop & report their mass.")
    df["category"] = df["response"].str.strip().str.lower().map(RESP_MAP)
    return df[["country", "model", "prompt", "category", "n"]]


def parse_models_table(path: str) -> pd.DataFrame:
    """Parse models_table.md; return one row per canonical model ID with metadata."""
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("|") or set(line) <= {"|", ":", "-", " "}:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < 5 or cells[0].lower() == "model":
                continue
            display, mtype, size, size_cat, prompts = cells[:5]
            key = (display.lower(), size.lower())
            if key not in TABLE_TO_ID:
                raise ValueError(f"models_table.md row not in TABLE_TO_ID map: {cells}")
            prompt_set = {p.strip() for p in prompts.split("&")}
            rows.append(dict(model=TABLE_TO_ID[key], display=f"{display} {size}",
                             type=mtype, size=size, size_category=size_cat,
                             in_p1="1" in prompt_set, in_p2="2" in prompt_set))
    meta = pd.DataFrame(rows)
    assert meta["model"].is_unique, "duplicate canonical model IDs in models_table.md"
    return meta


def validate_membership(long: pd.DataFrame, meta: pd.DataFrame) -> None:
    """Assert a bijection between CSV models per prompt and models_table.md."""
    for prompt, col in [("1", "in_p1"), ("2", "in_p2")]:
        csv_models = set(long.loc[long["prompt"] == prompt, "model"])
        table_models = set(meta.loc[meta[col], "model"])
        extra_csv = csv_models - table_models
        extra_table = table_models - csv_models
        if extra_csv or extra_table:
            raise ValueError(
                f"prompt {prompt} membership mismatch — in CSV only: {sorted(extra_csv)}; "
                f"in models_table.md only: {sorted(extra_table)}")


def to_prob_vectors(long: pd.DataFrame) -> pd.DataFrame:
    """Wide table: one row per (model, country, prompt) with counts, N and p1..p4."""
    wide = (long.pivot_table(index=["model", "country", "prompt"], columns="category",
                             values="n", aggfunc="sum")
            .reindex(columns=CATEGORIES).reset_index())
    counts = wide[CATEGORIES].to_numpy(dtype=float)
    assert not np.isnan(counts).any(), "missing category rows in some cell"
    wide["N"] = counts.sum(axis=1)
    probs = counts / wide["N"].to_numpy()[:, None]
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6), "probabilities do not sum to 1"
    for j, c in enumerate(CATEGORIES):
        wide[f"p_{j + 1}"] = probs[:, j]
    return wide


# ----------------------------------------------------------------------------
# Metric functions (operate on (..., 4) arrays of probabilities)
# ----------------------------------------------------------------------------
def h_norm(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * np.log2(p), 0.0)
    return -t.sum(axis=-1) / 2.0  # log2(4) = 2


def interior_mass(p: np.ndarray) -> np.ndarray:
    return p[..., 1] + p[..., 2]


def jsd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    m = 0.5 * (p + q)

    def kl(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(a > 0, a * (np.log2(a) - np.log2(b)), 0.0)
        return t.sum(axis=-1)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def wasserstein1(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.abs(np.cumsum(p, axis=-1) - np.cumsum(q, axis=-1))[..., :3].sum(axis=-1)


def mean_position(p: np.ndarray) -> np.ndarray:
    return (p * np.arange(1, 5)).sum(axis=-1)


# ----------------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------------
def bootstrap_probs(counts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Parametric multinomial resamples of a probability vector; (B, 4)."""
    n = int(round(counts.sum()))
    p = counts / counts.sum()
    return rng.multinomial(n, p, size=B_BOOT) / n


def ci(arr: np.ndarray) -> tuple:
    return tuple(np.percentile(arr, [2.5, 97.5]))


# ----------------------------------------------------------------------------
# Statistics helpers
# ----------------------------------------------------------------------------
def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation from paired differences."""
    d = d[d != 0]
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    w_plus = ranks[d > 0].sum()
    w_minus = ranks[d < 0].sum()
    return (w_plus - w_minus) / (w_plus + w_minus)


def paired_tests(deltas: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank + exact sign test on a vector of deltas."""
    res = wilcoxon(deltas, method="exact")
    n_neg = int((deltas < 0).sum())
    n_pos = int((deltas > 0).sum())
    sign = binomtest(n_neg, n_neg + n_pos, 0.5)
    return dict(n=len(deltas), median=float(np.median(deltas)),
                wilcoxon_p=float(res.pvalue), rank_biserial=float(rank_biserial(deltas)),
                n_improve=n_neg, n_worsen=n_pos, sign_p=float(sign.pvalue))


# ----------------------------------------------------------------------------
# Figure styling
# ----------------------------------------------------------------------------
def style_axes(ax, grid_axis="y"):
    ax.set_facecolor(C_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_BASE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=C_MUTED, labelsize=7, length=3)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(C_INK2)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=0.8)
        ax.set_axisbelow(True)


plt.rcParams.update({
    "figure.facecolor": C_SURFACE, "savefig.facecolor": C_SURFACE,
    "font.size": 8, "text.color": C_INK,
    "axes.titlesize": 8, "axes.titlecolor": C_INK,
    "axes.labelsize": 8, "axes.labelcolor": C_INK2,
})


def save_fig(fig, name):
    path = os.path.join(FIGURES, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ----------------------------------------------------------------------------
# Markdown helpers
# ----------------------------------------------------------------------------
def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: floatfmt.format(v) if pd.notna(v) else "—")
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.to_numpy()]
    return "\n".join([header, sep] + rows)


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # --- 1. Load ------------------------------------------------------------
    emp = load_distribution_csv(f"{INPUT}/distributions_empirical.csv", "wvs")
    p1 = load_distribution_csv(f"{INPUT}/distributions_prompt_1.csv", "1")
    p2 = load_distribution_csv(f"{INPUT}/distributions_prompt_2.csv", "2")
    meta = parse_models_table(f"{INPUT}/models_table.md")

    long = pd.concat([p1, p2], ignore_index=True)
    validate_membership(long, meta)

    # Cross-check recomputed proportions against the files' prop column
    for path, label in [(f"{INPUT}/distributions_prompt_1.csv", "1"),
                        (f"{INPUT}/distributions_prompt_2.csv", "2"),
                        (f"{INPUT}/distributions_empirical.csv", "wvs")]:
        raw = pd.read_csv(path)
        mcol = "llm_model" if "llm_model" in raw.columns else "model_name"
        key = [mcol, "country"]
        recomputed = raw["n"] / raw.groupby(key)["n"].transform("sum")
        assert np.allclose(recomputed, raw["prop"] / 100.0, atol=1e-6), \
            f"{path}: prop column inconsistent with counts"

    m_both = sorted(meta.loc[meta.in_p1 & meta.in_p2, "model"])
    m_p1_only = sorted(meta.loc[meta.in_p1 & ~meta.in_p2, "model"])
    m_p2_only = sorted(meta.loc[~meta.in_p1 & meta.in_p2, "model"])
    set_of = {m: "both" for m in m_both}
    set_of.update({m: "p1_only" for m in m_p1_only})
    set_of.update({m: "p2_only" for m in m_p2_only})
    print(f"M_both (n={len(m_both)}): {m_both}")
    print(f"M_p1_only (n={len(m_p1_only)}): {m_p1_only}")
    print(f"M_p2_only (n={len(m_p2_only)}): {m_p2_only}")

    wide_model = to_prob_vectors(long)
    wide_wvs = to_prob_vectors(emp).set_index("country")

    # --- 2. Bootstrap resamples ----------------------------------------------
    boot_wvs = {c: bootstrap_probs(wide_wvs.loc[c, CATEGORIES].to_numpy(dtype=float), rng)
                for c in COUNTRIES}
    boot = {}
    for _, row in wide_model.iterrows():
        counts = row[CATEGORIES].to_numpy(dtype=float)
        boot[(row["model"], row["country"], row["prompt"])] = bootstrap_probs(counts, rng)

    # --- 3. Metrics table -----------------------------------------------------
    recs = []
    for _, row in wide_model.iterrows():
        model, country, prompt = row["model"], row["country"], row["prompt"]
        p = row[[f"p_{k}" for k in range(1, 5)]].to_numpy(dtype=float)
        q = wide_wvs.loc[country, [f"p_{k}" for k in range(1, 5)]].to_numpy(dtype=float)
        bp, bq = boot[(model, country, prompt)], boot_wvs[country]
        h_wvs = float(h_norm(q))
        rec = dict(
            model=model, country=country, prompt=prompt, set=set_of[model],
            N=int(row["N"]),
            **{f"p_{k}": p[k - 1] for k in range(1, 5)},
            H_norm=float(h_norm(p)), H_norm_wvs=h_wvs,
            entropy_ratio=float(h_norm(p)) / h_wvs,
            IM=float(interior_mass(p)), IM_wvs=float(interior_mass(q)),
            dIM=float(interior_mass(p) - interior_mass(q)),
            EM=float(1 - interior_mass(p)),
            JSD=float(jsd(p, q)), W1=float(wasserstein1(p, q)),
            mu=float(mean_position(p)), dmu=float(mean_position(p) - mean_position(q)),
            **{f"err_{k}": float(p[k - 1] - q[k - 1]) for k in range(1, 5)},
        )
        for name, arr in [("H_norm", h_norm(bp)), ("IM", interior_mass(bp)),
                          ("JSD", jsd(bp, bq)), ("W1", wasserstein1(bp, bq))]:
            lo, hi = ci(arr)
            rec[f"{name}_lo"], rec[f"{name}_hi"] = lo, hi
        recs.append(rec)
    metrics = pd.DataFrame(recs).merge(
        meta[["model", "display", "type", "size_category"]], on="model")
    metrics = metrics.sort_values(["prompt", "model", "country"]).reset_index(drop=True)
    metrics.to_csv(f"{RESULTS}/metrics.csv", index=False)
    print(f"  wrote {RESULTS}/metrics.csv ({len(metrics)} rows)")

    # WVS reference metrics per country
    wvs_ref = pd.DataFrame([
        dict(country=c,
             **{f"p_{k}": wide_wvs.loc[c, f"p_{k}"] for k in range(1, 5)},
             H_norm=float(h_norm(wide_wvs.loc[c, [f"p_{k}" for k in range(1, 5)]]
                                 .to_numpy(dtype=float))),
             IM=float(wide_wvs.loc[c, "p_2"] + wide_wvs.loc[c, "p_3"]),
             mu=float(mean_position(wide_wvs.loc[c, [f"p_{k}" for k in range(1, 5)]]
                                    .to_numpy(dtype=float))),
             N=int(wide_wvs.loc[c, "N"]))
        for c in COUNTRIES])

    # --- 4. H1 / H2 characterization ------------------------------------------
    h1h2 = []
    for prompt in ["1", "2"]:
        sub = metrics[metrics.prompt == prompt]
        h1h2.append(dict(
            prompt=prompt, cells=len(sub),
            compression=int((sub.entropy_ratio < 1).sum()),
            interior_excess=int((sub.dIM > 0).sum()),
            median_entropy_ratio=float(sub.entropy_ratio.median()),
            median_dIM=float(sub.dIM.median())))
    h1h2 = pd.DataFrame(h1h2)

    # --- 5. Paired analysis (M_both) -------------------------------------------
    prec = []
    for model in m_both:
        for country in COUNTRIES:
            r1 = metrics.query("model == @model and country == @country and prompt == '1'").iloc[0]
            r2 = metrics.query("model == @model and country == @country and prompt == '2'").iloc[0]
            bp1 = boot[(model, country, "1")]
            bp2 = boot[(model, country, "2")]
            bq = boot_wvs[country]
            rec = dict(model=model, country=country,
                       IM_p1=r1.IM, IM_p2=r2.IM, d_IM=r2.IM - r1.IM,
                       dIM_p1=r1.dIM, dIM_p2=r2.dIM,
                       H_p1=r1.H_norm, H_p2=r2.H_norm, d_H=r2.H_norm - r1.H_norm,
                       JSD_p1=r1.JSD, JSD_p2=r2.JSD, d_JSD=r2.JSD - r1.JSD,
                       W1_p1=r1.W1, W1_p2=r2.W1, d_W1=r2.W1 - r1.W1,
                       d_absdIM=abs(r2.dIM) - abs(r1.dIM),
                       er_p1=r1.entropy_ratio, er_p2=r2.entropy_ratio,
                       dmu_p1=r1.dmu, dmu_p2=r2.dmu)
            for name, arr in [("d_IM", interior_mass(bp2) - interior_mass(bp1)),
                              ("d_H", h_norm(bp2) - h_norm(bp1)),
                              ("d_JSD", jsd(bp2, bq) - jsd(bp1, bq)),
                              ("d_W1", wasserstein1(bp2, bq) - wasserstein1(bp1, bq))]:
                lo, hi = ci(arr)
                rec[f"{name}_lo"], rec[f"{name}_hi"] = lo, hi
            # H4 flags (prompt-2 cell)
            rec["flag_er_gt1"] = r2.entropy_ratio > 1
            rec["flag_sign_flip"] = (r1.dIM > 0) and (r2.dIM < 0)
            rec["flag_em_above_wvs"] = r2.EM > (1 - r2.IM_wvs)
            prec.append(rec)
    paired = pd.DataFrame(prec)
    paired.to_csv(f"{RESULTS}/paired_differences.csv", index=False)
    print(f"  wrote {RESULTS}/paired_differences.csv ({len(paired)} rows)")

    # Tests: pooled (one value per model = mean across countries) and per country
    tests = []
    per_model = paired.groupby("model")[["d_IM", "d_H", "d_JSD", "d_W1", "d_absdIM"]].mean()
    for metric in ["d_IM", "d_H", "d_JSD", "d_W1", "d_absdIM"]:
        t = paired_tests(per_model[metric].to_numpy())
        tests.append(dict(metric=metric, scope="pooled (per-model mean)", **t))
        for country in COUNTRIES:
            t = paired_tests(paired.loc[paired.country == country, metric].to_numpy())
            tests.append(dict(metric=metric, scope=country, **t))
    tests = pd.DataFrame(tests)

    # --- 6. Figures -------------------------------------------------------------
    make_figures(metrics, paired, wvs_ref, m_both, m_p1_only, m_p2_only)

    # --- 7. Report ---------------------------------------------------------------
    write_report(metrics, paired, tests, h1h2, wvs_ref,
                 m_both, m_p1_only, m_p2_only, meta)
    print("Done.")


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def get_p(metrics, model, country, prompt):
    row = metrics.query("model == @model and country == @country and prompt == @prompt")
    if row.empty:
        return None
    return row.iloc[0][[f"p_{k}" for k in range(1, 5)]].to_numpy(dtype=float)


def make_figures(metrics, paired, wvs_ref, m_both, m_p1_only, m_p2_only):
    x = np.arange(4)
    bw = 0.26  # bar width; slot leftover is air, ~2px gap at panel size

    # -- fig1: grouped bars per country, M_both models, WVS vs P1 vs P2 ----------
    for country in COUNTRIES:
        q = wvs_ref.loc[wvs_ref.country == country,
                        [f"p_{k}" for k in range(1, 5)]].to_numpy(dtype=float)[0]
        fig, axes = plt.subplots(4, 2, figsize=(7.5, 10), sharey=True)
        for ax, model in zip(axes.flat, m_both):
            style_axes(ax)
            pA = get_p(metrics, model, country, "1")
            pB = get_p(metrics, model, country, "2")
            ax.bar(x - bw, q, bw * 0.94, color=C_WVS, zorder=2)
            ax.bar(x, pA, bw * 0.94, color=C_P1, zorder=2)
            ax.bar(x + bw, pB, bw * 0.94, color=C_P2, zorder=2)
            ax.set_title(model, loc="left", fontweight="bold")
            ax.set_xticks(x, CAT_SHORT)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        handles = [Patch(color=C_WVS, label="WVS (empirical)"),
                   Patch(color=C_P1, label="Prompt 1"),
                   Patch(color=C_P2, label="Prompt 2")]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5, 1.005), fontsize=8)
        fig.suptitle(f"Q199 response distributions — {country} (models tested under both prompts)",
                     y=1.03, fontsize=10, fontweight="bold", color=C_INK)
        fig.tight_layout()
        save_fig(fig, f"fig1_distributions_{country}.png")

    # appendix: single-prompt models
    only = [(m, "1") for m in m_p1_only] + [(m, "2") for m in m_p2_only]
    fig, axes = plt.subplots(len(only), 3, figsize=(8.5, 1.55 * len(only) + 1),
                             sharey=True, sharex=True)
    for i, (model, prompt) in enumerate(only):
        for j, country in enumerate(COUNTRIES):
            ax = axes[i, j]
            style_axes(ax)
            q = wvs_ref.loc[wvs_ref.country == country,
                            [f"p_{k}" for k in range(1, 5)]].to_numpy(dtype=float)[0]
            p = get_p(metrics, model, country, prompt)
            col = C_P1 if prompt == "1" else C_P2
            ax.bar(x - 0.2, q, 0.37, color=C_WVS, zorder=2)
            ax.bar(x + 0.2, p, 0.37, color=col, zorder=2)
            if j == 0:
                ax.set_title(f"{model}  (prompt {prompt} only)", loc="left",
                             fontweight="bold")
            if i == 0:
                ax.annotate(country, xy=(0.5, 1.25), xycoords="axes fraction",
                            ha="center", fontsize=9, fontweight="bold", color=C_INK)
            ax.set_xticks(x, CAT_SHORT)
            ax.tick_params(axis="x", labelsize=6)
            ax.set_ylim(0, 1)
    handles = [Patch(color=C_WVS, label="WVS (empirical)"),
               Patch(color=C_P1, label="Prompt 1"),
               Patch(color=C_P2, label="Prompt 2")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.suptitle("Q199 distributions — models tested under a single prompt (descriptive)",
                 y=1.05, fontsize=10, fontweight="bold", color=C_INK)
    fig.tight_layout()
    save_fig(fig, "fig1_distributions_appendix.png")

    # -- fig2: IM dumbbell p1 -> p2, per model, per country -----------------------
    order = (paired.groupby("model")["IM_p1"].mean().sort_values().index.tolist())
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.6), sharey=True, sharex=True)
    for ax, country in zip(axes, COUNTRIES):
        style_axes(ax, grid_axis="x")
        sub = paired[paired.country == country].set_index("model").loc[order]
        y = np.arange(len(order))
        im_wvs = float(wvs_ref.loc[wvs_ref.country == country, "IM"].iloc[0])
        ax.axvline(im_wvs, color=C_INK, linewidth=1.2, zorder=1)
        for yi, (p1v, p2v) in enumerate(zip(sub.IM_p1, sub.IM_p2)):
            ax.plot([p1v, p2v], [yi, yi], color=C_BASE, linewidth=1.4, zorder=2)
        ax.scatter(sub.IM_p1, y, s=42, color=C_P1, zorder=3,
                   edgecolors=C_SURFACE, linewidths=1.5)
        ax.scatter(sub.IM_p2, y, s=42, color=C_P2, zorder=3,
                   edgecolors=C_SURFACE, linewidths=1.5)
        ax.set_yticks(y, order)
        ax.set_xlim(0, 1.02)
        ax.set_title(country, loc="left", fontweight="bold", fontsize=9)
        ax.set_xlabel("Interior mass  p(Somewhat) + p(Not very)")
    handles = [Line2D([], [], marker="o", linestyle="", color=C_P1, label="Prompt 1",
                      markeredgecolor=C_SURFACE),
               Line2D([], [], marker="o", linestyle="", color=C_P2, label="Prompt 2",
                      markeredgecolor=C_SURFACE),
               Line2D([], [], color=C_INK, linewidth=1.2, label="WVS interior mass")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.06), fontsize=8)
    fig.suptitle("Interior-mass shift, prompt 1 → prompt 2 (models tested under both prompts)",
                 y=1.12, fontsize=10, fontweight="bold", color=C_INK)
    fig.tight_layout()
    save_fig(fig, "fig2_im_dumbbell.png")

    # -- fig3: mitigation quadrants ------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    style_axes(ax, grid_axis=None)
    ax.axhline(0, color=C_BASE, linewidth=1)
    ax.axvline(0, color=C_BASE, linewidth=1)
    for country in COUNTRIES:
        sub = paired[paired.country == country]
        ax.scatter(sub.d_H, sub.d_JSD, s=46, color=COUNTRY_COLORS[country],
                   marker=COUNTRY_MARKERS[country], label=country,
                   edgecolors=C_SURFACE, linewidths=1.5, zorder=3)
    ymin, ymax = ax.get_ylim()
    pad = 0.10 * (ymax - ymin)
    ax.set_ylim(ymin - pad, ymax + pad)
    # selective direct labels: only the cells where prompt 2 hurts fidelity
    # (upper half) and the single largest improvement; the rest live in the CSV
    for _, r in paired[paired.d_JSD > 0].iterrows():
        ax.annotate(f"{r.model} ({r.country})", xy=(r.d_H, r.d_JSD), xytext=(5, -2),
                    textcoords="offset points", va="top", fontsize=6.5, color=C_INK2)
    best = paired.nsmallest(1, "d_JSD").iloc[0]
    ax.annotate(f"{best.model} ({best.country})", xy=(best.d_H, best.d_JSD),
                xytext=(-7, 3), textcoords="offset points", ha="right",
                fontsize=6.5, color=C_INK2)
    quad = dict(fontsize=7.5, color=C_MUTED, style="italic",
                xycoords="axes fraction")
    ax.annotate("spread ↑ · fidelity ↑\n(true mitigation)", xy=(0.98, 0.02),
                ha="right", va="bottom", **quad)
    ax.annotate("spread ↑ · fidelity ↓\n(overshoot / drift)", xy=(0.98, 0.98),
                ha="right", va="top", **quad)
    ax.annotate("spread ↓ · fidelity ↑", xy=(0.02, 0.02),
                ha="left", va="bottom", **quad)
    ax.annotate("spread ↓ · fidelity ↓", xy=(0.02, 0.98),
                ha="left", va="top", **quad)
    ax.set_xlabel("Δ normalized entropy (prompt 2 − prompt 1)")
    ax.set_ylabel("Δ JSD vs WVS (prompt 2 − prompt 1)")
    ax.legend(frameon=False, fontsize=8, title="Country", title_fontsize=8,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title("Does prompt 2 add spread AND fidelity?  (one point per model × country)",
                 loc="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig3_mitigation_quadrants.png")

    # -- fig4: signed-error heatmap ------------------------------------------------
    cmap = LinearSegmentedColormap.from_list(
        "div_blue_red", ["#0d366b", "#2a78d6", "#86b6ef", "#f0efec",
                         "#ec9a89", "#d03b3b", "#7f1d1d"])
    all_models = sorted(m_both) + sorted(m_p1_only) + sorted(m_p2_only)
    vmax = float(metrics[[f"err_{k}" for k in range(1, 5)]].abs().max().max())
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 9.5), sharey=True)
    for i, prompt in enumerate(["1", "2"]):
        for j, country in enumerate(COUNTRIES):
            ax = axes[i, j]
            ax.set_facecolor(C_SURFACE)
            mat = np.full((len(all_models), 4), np.nan)
            for mi, model in enumerate(all_models):
                row = metrics.query(
                    "model == @model and country == @country and prompt == @prompt")
                if not row.empty:
                    mat[mi] = row.iloc[0][[f"err_{k}" for k in range(1, 5)]]
            masked = np.ma.masked_invalid(mat)
            im = ax.imshow(masked, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
            for mi in range(len(all_models)):
                for k in range(4):
                    if np.isnan(mat[mi, k]):
                        ax.annotate("·", xy=(k, mi), ha="center", va="center",
                                    color=C_MUTED, fontsize=7)
                        continue
                    v = mat[mi, k]
                    ink = "#ffffff" if abs(v) > vmax * 0.55 else C_INK
                    ax.annotate(f"{v * 100:+.0f}", xy=(k, mi), ha="center", va="center",
                                fontsize=6, color=ink)
            ax.set_xticks(range(4), CAT_SHORT, fontsize=7)
            ax.set_yticks(range(len(all_models)), all_models, fontsize=7)
            ax.tick_params(colors=C_MUTED, length=0)
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_color(C_INK2)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{country} — prompt {prompt}", loc="left", fontsize=8.5,
                         fontweight="bold")
    cbar = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02)
    cbar.set_label("signed error, percentage points (model − WVS)", fontsize=8,
                   color=C_INK2)
    cbar.ax.tick_params(labelsize=7, colors=C_MUTED)
    cbar.outline.set_visible(False)
    fig.suptitle("Per-category signed error vs WVS (· = model not tested under this prompt)",
                 fontsize=10, fontweight="bold", color=C_INK, y=0.98)
    save_fig(fig, "fig4_signed_error_heatmap.png")


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def verdict_share(share):
    if share >= 0.75:
        return "**Supported**"
    if share >= 0.5:
        return "**Partially supported**"
    return "**Not supported**"


def write_report(metrics, paired, tests, h1h2, wvs_ref,
                 m_both, m_p1_only, m_p2_only, meta):
    with open(f"{INPUT}/prompt_examples.md") as fh:
        prompts_text = fh.read()

    per_model = paired.groupby("model")[
        ["d_IM", "d_H", "d_JSD", "d_W1", "d_absdIM", "dmu_p1", "dmu_p2"]].mean().reset_index()

    # H1/H2 shares
    h1_share = {r.prompt: r.compression / r.cells for r in h1h2.itertuples()}
    h2_share = {r.prompt: r.interior_excess / r.cells for r in h1h2.itertuples()}

    # H3 headline numbers (pooled) and per-country JSD detail
    tp = tests[tests.scope == "pooled (per-model mean)"].set_index("metric")
    tj = tests[(tests.metric == "d_JSD") & (tests.scope != "pooled (per-model mean)")
               ].set_index("scope")

    # H4 flags
    flags = paired[paired.flag_er_gt1 | paired.flag_sign_flip | paired.flag_em_above_wvs]

    n_more_extreme = int((paired.d_JSD > 0).sum())

    wvs_tbl = wvs_ref.rename(columns={
        "p_1": CATEGORIES[0], "p_2": CATEGORIES[1],
        "p_3": CATEGORIES[2], "p_4": CATEGORIES[3]})[
        ["country"] + CATEGORIES + ["IM", "H_norm", "mu", "N"]]

    h12_tbl = h1h2.assign(
        compression=lambda d: d.apply(
            lambda r: f"{r.compression}/{r.cells}", axis=1),
        interior_excess=lambda d: d.apply(
            lambda r: f"{r.interior_excess}/{r.cells}", axis=1))[
        ["prompt", "compression", "interior_excess",
         "median_entropy_ratio", "median_dIM"]].rename(columns={
            "compression": "cells with entropy ratio < 1 (H1)",
            "interior_excess": "cells with ΔIM > 0 (H2)",
            "median_entropy_ratio": "median entropy ratio",
            "median_dIM": "median ΔIM"})

    paired_tbl = paired[["model", "country", "IM_p1", "IM_p2", "d_IM",
                         "H_p1", "H_p2", "d_H", "JSD_p1", "JSD_p2", "d_JSD",
                         "W1_p1", "W1_p2", "d_W1"]]

    tests_tbl = tests[["metric", "scope", "n", "median", "wilcoxon_p",
                       "rank_biserial", "n_improve", "n_worsen", "sign_p"]].rename(
        columns={"n_improve": "n < 0", "n_worsen": "n > 0"})

    only_tbl = metrics[metrics.set != "both"][
        ["model", "set", "country", "prompt", "IM", "dIM", "entropy_ratio",
         "JSD", "W1", "dmu"]].sort_values(["set", "model", "country"])

    per_model_tbl = per_model.rename(columns={
        "d_IM": "Δ(IM)", "d_H": "Δ(H_norm)", "d_JSD": "Δ(JSD)",
        "d_W1": "Δ(W1)", "d_absdIM": "Δ|ΔIM|",
        "dmu_p1": "Δμ (p1)", "dmu_p2": "Δμ (p2)"})

    flags_tbl = flags[["model", "country", "er_p2", "dIM_p1", "dIM_p2",
                       "flag_er_gt1", "flag_sign_flip", "flag_em_above_wvs"]].rename(
        columns={"er_p2": "entropy ratio (p2)", "dIM_p1": "ΔIM (p1)",
                 "dIM_p2": "ΔIM (p2)", "flag_er_gt1": "entropy>WVS",
                 "flag_sign_flip": "ΔIM sign flip", "flag_em_above_wvs": "EM>WVS"})

    report = f"""# Middle-point bias mitigation — WVS Q199, Prompt 1 vs Prompt 2

*Generated by `analysis.py` (Python pandas/scipy/matplotlib; R was unavailable in
the execution environment). Seed = {SEED}; bootstrap B = {B_BOOT}.*

## 1. Data and methods

**Question.** WVS Wave 7 Q199 ("How interested would you say you are in politics?"),
4-point ordinal scale with no true midpoint: 1 = Very interested, 2 = Somewhat
interested, 3 = Not very interested, 4 = Not at all interested. "Middle-point bias" is
operationalized as **interior-category concentration**: interior mass
IM = p(Somewhat) + p(Not very) in excess of the WVS value (ΔIM > 0).

**Inputs.** Aggregated response distributions per country × model × prompt
(`input/distributions_prompt_1.csv`, `input/distributions_prompt_2.csv`) and the WVS
empirical distributions (`input/distributions_empirical.csv`), for Argentina (ARG),
Uruguay (URY) and the United States (USA). Model↔prompt membership from
`input/models_table.md` (authoritative), validated as a bijection against the
distribution files after model-name normalization (`gpt-4.1:176000b` and `gpt-4.1`
unified as `gpt-4.1`; column `llm_model`/`model_name` harmonized).

**Preprocessing.** Only the 4 substantive categories are present in every input file —
`Don't know`/`No answer` and refusals were removed upstream of the provided
aggregates, so **discarded mass at this stage is 0 for every model × country** (any
earlier filtering is unobservable from these files; see Limitations). Probabilities
recomputed as n / Σn per cell; all cells sum to 1 (tolerance 1e-6) and match the
`prop` column of the inputs.

**Metrics** per model × country × prompt: normalized Shannon entropy
H_norm ∈ [0,1]; entropy ratio H_norm(model)/H_norm(WVS); interior mass IM and
ΔIM = IM − IM_WVS; extreme mass EM = 1 − IM; Jensen–Shannon divergence (base 2) vs
WVS; ordinal Wasserstein-1 (categories at positions 1–4); per-category signed error;
mean scale position μ = Σ k·p_k and Δμ (positive = leaning toward the
"not interested" pole). 95% CIs from a parametric multinomial bootstrap
(B = {B_BOOT}, seed {SEED}) using the raw per-cell counts.

**Tests.** Prompt-2 − prompt-1 paired deltas, `M_both` only. Wilcoxon signed-rank
(exact, two-sided) with matched-pairs rank-biserial correlation as effect size, plus
exact sign test. Pooled inference aggregates to **one value per model** (mean across
the 3 countries, n = {len(m_both)}) to avoid treating a model's 3 country cells as
independent; per-country tests (n = {len(m_both)} each) are shown but are not
independent replications. With n = {len(m_both)} the smallest attainable two-sided
Wilcoxon p is ≈ 0.008, so effect sizes and per-model tables carry the argument.

## 2. Model sets (paired design)

- **M_both (n = {len(m_both)})** — paired analysis: {", ".join(f"`{m}`" for m in m_both)}
- **M_p1_only (n = {len(m_p1_only)})** — descriptive only: {", ".join(f"`{m}`" for m in m_p1_only)}
- **M_p2_only (n = {len(m_p2_only)})** — descriptive only: {", ".join(f"`{m}`" for m in m_p2_only)}

Prompt-level summaries pooling the `*_only` sets across prompts would confound the
prompt effect with model composition and are **not** used for any prompt 1 vs
prompt 2 comparison.

### WVS reference distributions

{md_table(wvs_tbl)}

*(IM = interior mass; μ = mean scale position, 1 = Very … 4 = Not at all.)*

## 3. Baseline bias (H1 — compression, H2 — interior concentration)

{md_table(h12_tbl)}

- **H1 (compression):** {h1h2.loc[h1h2.prompt == '1', 'compression'].iloc[0]}/{h1h2.loc[h1h2.prompt == '1', 'cells'].iloc[0]} prompt-1 cells and {h1h2.loc[h1h2.prompt == '2', 'compression'].iloc[0]}/{h1h2.loc[h1h2.prompt == '2', 'cells'].iloc[0]} prompt-2 cells have entropy ratio < 1. {verdict_share(min(h1_share.values()))} — LLM distributions are more concentrated than WVS in the {'large majority of' if min(h1_share.values()) >= 0.75 else 'majority of' if min(h1_share.values()) >= 0.5 else 'minority of'} cells under both prompts.
- **H2 (interior concentration under prompt 1):** {h1h2.loc[h1h2.prompt == '1', 'interior_excess'].iloc[0]}/{h1h2.loc[h1h2.prompt == '1', 'cells'].iloc[0]} prompt-1 cells have ΔIM > 0. {verdict_share(h2_share['1'])}.

Compression and interior concentration **dissociate** for some models: e.g.
`qwen3:30b` under prompt 1 concentrates on an *extreme* category ("Not at all
interested", 44–95% across countries), so it is compressed (H1) without interior
bias (H2) — see `figures/fig4_signed_error_heatmap.png`. Most other prompt-1 models
pile mass on one or both interior categories.

## 4. Paired mitigation analysis (H3) — M_both only

Per model × country paired differences (prompt 2 − prompt 1); full table with
bootstrap CIs in `results/paired_differences.csv`:

{md_table(paired_tbl)}

Per-model means across countries (units for the pooled tests):

{md_table(per_model_tbl)}

### Tests

Negative Δ = prompt 2 lower. For Δ(IM), Δ(JSD), Δ(W1), Δ|ΔIM| negative means
improvement; for Δ(H_norm) positive means more spread. Rank-biserial r ∈ [−1, 1]
(sign follows the median).

{md_table(tests_tbl, floatfmt="{:.4f}")}

### Verdicts

- **H3a (interior concentration drops):** median pooled Δ(IM) = {tp.loc['d_IM', 'median']:+.3f}, rank-biserial r = {tp.loc['d_IM', 'rank_biserial']:+.2f}, Wilcoxon p = {tp.loc['d_IM', 'wilcoxon_p']:.4f}; {int(tp.loc['d_IM', 'n_improve'])}/{int(tp.loc['d_IM', 'n'])} models reduce IM. {verdict_share(tp.loc['d_IM', 'n_improve'] / tp.loc['d_IM', 'n'])}.
- **H3b (entropy rises):** median pooled Δ(H_norm) = {tp.loc['d_H', 'median']:+.3f}, r = {tp.loc['d_H', 'rank_biserial']:+.2f}, p = {tp.loc['d_H', 'wilcoxon_p']:.4f}; {int(tp.loc['d_H', 'n_worsen'])}/{int(tp.loc['d_H', 'n'])} models increase entropy. {verdict_share(tp.loc['d_H', 'n_worsen'] / tp.loc['d_H', 'n'])}.
- **H3c (fidelity improves, JSD drops):** median pooled Δ(JSD) = {tp.loc['d_JSD', 'median']:+.3f}, r = {tp.loc['d_JSD', 'rank_biserial']:+.2f}, p = {tp.loc['d_JSD', 'wilcoxon_p']:.4f}; {int(tp.loc['d_JSD', 'n_improve'])}/{int(tp.loc['d_JSD', 'n'])} models improve fidelity. Supplementary Δ(W1): median {tp.loc['d_W1', 'median']:+.3f}, {int(tp.loc['d_W1', 'n_improve'])}/{int(tp.loc['d_W1', 'n'])} improve. {verdict_share(tp.loc['d_JSD', 'n_improve'] / tp.loc['d_JSD', 'n'])}.

The fidelity gain is not uniform across countries: Δ(JSD) improves in
{int(tj.loc['URY', 'n_improve'])}/8 models in URY and {int(tj.loc['USA', 'n_improve'])}/8
in USA, but only {int(tj.loc['ARG', 'n_improve'])}/8 in ARG. Prompt 2 shifts most
models toward the "interested" pole (Δμ under prompt 2 is negative for 7/8 models,
§4 table). That shift helps in URY and USA, whose WVS respondents report more
interest (μ_WVS = {wvs_ref.loc[wvs_ref.country == 'URY', 'mu'].iloc[0]:.2f} and
{wvs_ref.loc[wvs_ref.country == 'USA', 'mu'].iloc[0]:.2f}), but overshoots in ARG,
the least politically interested country
(μ_WVS = {wvs_ref.loc[wvs_ref.country == 'ARG', 'mu'].iloc[0]:.2f}).

See `figures/fig2_im_dumbbell.png` (interior-mass shifts vs the WVS reference) and
`figures/fig3_mitigation_quadrants.png` (which model × country cells achieve
"more spread **and** closer to WVS" vs overshoot/drift).

## 5. Overshoot check (H4)

Flagged `M_both` × country cells under prompt 2 (entropy ratio > 1, ΔIM sign flip
+→−, or extreme mass above WVS): **{len(flags)} of {len(paired)} cells**.
{n_more_extreme} of {len(paired)} cells have Δ(JSD) > 0 (prompt 2 moves the model
*away* from WVS).

{md_table(flags_tbl) if len(flags) else "*No cells flagged.*"}

Directional note: Δμ under prompt 2 (per-model means in §4) shows whether prompt 2
shifts distributions toward the "interested" pole (negative Δμ) rather than merely
widening them — a drift that JSD registers but ΔIM alone does not.

## 6. Descriptive appendix — single-prompt models

Not used in any cross-prompt comparison. See also
`figures/fig1_distributions_appendix.png`.

{md_table(only_tbl)}

## 7. Figures

| File | Content |
|---|---|
| `figures/fig1_distributions_ARG.png` / `_URY` / `_USA` | WVS vs model distributions, prompts side by side, M_both |
| `figures/fig1_distributions_appendix.png` | Single-prompt models vs WVS |
| `figures/fig2_im_dumbbell.png` | Interior mass, prompt 1 → prompt 2, WVS reference |
| `figures/fig3_mitigation_quadrants.png` | Δ(H_norm) vs Δ(JSD): true mitigation vs overshoot |
| `figures/fig4_signed_error_heatmap.png` | Per-category signed errors, all models |

## 8. Limitations

- **Non-overlapping model sets.** Only the {len(m_both)} `M_both` models support causal
  statements about the prompt change; `M_p1_only`/`M_p2_only` are descriptive.
- **Prompt 2 changes several things at once** (first-person profile, JSON output,
  anti-moderation instruction, and an added political self-placement — "center" — in
  the profile). The design cannot attribute effects to any single ingredient; the
  ideology cue is a plausible confound for shifts in mean position μ.
- **Single question, three countries, aggregate-level data.** No respondent-level
  pairing; inference is over models as units (n = {len(m_both)}), so p-values are
  coarse and effect sizes carry the weight.
- **Upstream filtering unobservable.** Refusals/malformed answers were removed
  before aggregation; the discarded mass per cell is unknown from these files
  (within the provided data it is 0).
- Bootstrap CIs treat each cell's counts as multinomial draws from the reported
  distribution; they capture sampling noise, not prompt-template or decoding
  variance.

## Appendix — prompt texts

{prompts_text}
"""
    with open(f"{RESULTS}/report.md", "w") as fh:
        fh.write(report)
    print(f"  wrote {RESULTS}/report.md")


if __name__ == "__main__":
    main()
