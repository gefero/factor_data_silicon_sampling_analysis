# Analysis Plan — Middle-Point Bias Mitigation (WVS Q199, Prompt 1 vs Prompt 2)

This plan operationalizes `CLAUDE.md` against the **actual** contents of `input/`, which were
inspected on 2026-07-10. It records the data quirks found during exploration, the exact
model-set partition, and the step-by-step pipeline to produce `results/` and `figures/`.

---

## 1. Repository and data audit (what is actually in `input/`)

| File | Rows | Key columns | Notes found on inspection |
|---|---|---|---|
| `distributions_empirical.csv` | 12 (3 countries × 4 categories) | `model_name` (constant `"empirical"`), `country`, `response`, `n`, `prop` | `prop` is a **percentage** (sums to ~100 per country), not a proportion. Only the 4 substantive categories are present — DK/NA already removed upstream. |
| `distributions_prompt_1.csv` | 132 (11 models × 3 × 4) | **`llm_model`**, `country`, `response`, `n`, `prop`, `prompt` | Model ID column is named `llm_model` (differs from the other two files). GPT-4.1 appears as `gpt-4.1:176000b`. |
| `distributions_prompt_2.csv` | 144 (12 models × 3 × 4) | **`model_name`**, `country`, `response`, `n`, `prop`, `prompt` | GPT-4.1 appears as `gpt-4.1` (no size suffix) — must be unified with prompt 1's `gpt-4.1:176000b`. |
| `models_table.md` | 15 model rows | Model, Type, Size, Category, Prompt | Authoritative for model↔prompt membership. Uses display names (`Qwen 3`, `llama3.2`, `GPT-oss`…) that must be mapped to the CSV IDs. |
| `prompt_examples.md` | — | — | One example each of Prompt 1 (role-play, two-part output) and Prompt 2 (first-person profile, JSON output). Quote verbatim in the report appendix. Note the actual filename is `prompt_examples.md`, not `prompts_examples.md` as CLAUDE.md says. |

Response labels in all CSVs are lowercase (`"not at all interested"`, …); WVS wording with
capitalization (`Very interested`, …) will be restored for all outputs per CLAUDE.md.

Raw counts `n` are present in every file → per-cell sample sizes **are** available, so
multinomial bootstrap CIs are feasible (see §7).

Observed per-cell totals (ballpark): prompt 1 ≈ 977–2 590 responses per model × country;
prompt 2 ≈ 577–1 480; empirical N = 777 (ARG), 810 (URY), 1 480 (USA). The `prop` column will
be recomputed from `n` (i.e., `n / Σn` within model × country × prompt) rather than trusted
as-is; a consistency check will assert recomputed values match `prop/100` within 1e-6.

## 2. Model-name normalization and prompt membership

Single normalization function: lowercase, trim, and apply an explicit alias map. Verified
mapping from `models_table.md` display names to CSV IDs:

| `models_table.md` entry | CSV ID (canonical) | Prompt(s) |
|---|---|---|
| DeepSeek-R1 1.5B | `deepseek-r1:1.5b` | 1 |
| Qwen 3 1.7B | `qwen3:1.7b` | 1 & 2 |
| Qwen 3 8B | `qwen3:8b` | 2 |
| Qwen 3 30B | `qwen3:30b` | 1 & 2 |
| Llama 3.1 8B | `llama3.1:8b` | 1 & 2 |
| Llama 3.3 70B | `llama3.3:70b` | 2 |
| llama3.2 1B | `llama3.2:1b` | 2 |
| llama3.2 3B | `llama3.2:3b` | 1 & 2 |
| gemma3 4B | `gemma3:4b` | 1 & 2 |
| gemma3 27B | `gemma3:27b` | 1 & 2 |
| GPT-4.1 Mini | `gpt-4.1-mini:15b` | 1 |
| Gemini 2.5 Flash | `gemini-2.5-flash:25b` | 1 |
| GPT-4.1 | `gpt-4.1:176000b` (p1) / `gpt-4.1` (p2) → canonical **`gpt-4.1`** | 1 & 2 |
| GPT-oss 20B | `gpt-oss:20b` | 1 & 2 |
| GPT-oss 120B | `gpt-oss:120b` | 2 |

Validation step: after normalization, assert a **bijection** between CSV model IDs (per
prompt) and `models_table.md` rows for that prompt; any model in a CSV but not the table (or
vice versa) is reported as an error, never silently dropped.

Derived sets (as verified in the data — the CSVs agree with `models_table.md`):

- **`M_both` (n = 8):** `qwen3:1.7b`, `qwen3:30b`, `llama3.1:8b`, `llama3.2:3b`,
  `gemma3:4b`, `gemma3:27b`, `gpt-4.1`, `gpt-oss:20b` → used for all paired H3/H4 analysis.
- **`M_p1_only` (n = 3):** `deepseek-r1:1.5b`, `gpt-4.1-mini:15b`, `gemini-2.5-flash:25b` → descriptive only.
- **`M_p2_only` (n = 4):** `qwen3:8b`, `llama3.3:70b`, `llama3.2:1b`, `gpt-oss:120b` → descriptive only.

No prompt-level average that pools `M_p1_only`/`M_p2_only` will ever be compared across
prompts; any all-model summary shown will carry an explicit "compositionally
non-comparable" flag.

## 3. Preprocessing

1. Read the three CSVs; rename `llm_model` → `model`; harmonize to tidy long schema
   `country, model, prompt, category, n, p` (empirical gets `prompt = "wvs"`).
2. Map `response` strings to the fixed ordinal vector
   `[Very interested, Somewhat interested, Not very interested, Not at all interested]`
   = positions 1–4. Assert exactly these 4 categories per cell; any other category
   (refusal, malformed, DK/NA) would be dropped with its mass reported per model × country —
   in the current data none exist, and the report will state that discarded mass is 0
   at this stage (any discarding happened upstream of the provided aggregates, which is a
   limitation to note).
3. Renormalize `p = n / Σn` within each (model, country, prompt); assert `Σp = 1 ± 1e-6`
   and cross-check against `prop/100`.
4. Keep `N_cell = Σn` for bootstrap use.

## 4. Metrics (per model × country × prompt, plus WVS per country)

Exactly as CLAUDE.md §Metrics, computed from the renormalized 4-vectors:

1. `H_norm = −Σ p_i log2 p_i / 2` (log2 4 = 2; convention 0·log 0 = 0).
2. Entropy ratio `H_norm(model) / H_norm(WVS)` (same country).
3. Interior mass `IM = p(Somewhat) + p(Not very)`; `ΔIM = IM_model − IM_WVS`.
4. Extreme mass `EM = 1 − IM`.
5. JSD (base 2) vs WVS.
6. Ordinal Wasserstein-1: `W1 = Σ_{k=1..3} |CDF_model(k) − CDF_WVS(k)|`.
7. Per-category signed error `p_model(k) − p_WVS(k)`, k = 1..4.
8. Mean scale position `μ = Σ k·p_k`; `Δμ = μ_model − μ_WVS`.

Paired deltas for `M_both` (per model × country): `Δ(IM) = IM_p2 − IM_p1`, and analogously
`Δ(H_norm)`, `Δ(JSD)`, `Δ(W1)`, `Δ(|ΔIM|)` (absolute-bias change, so overshoot past WVS is
still counted as bias).

## 5. Hypothesis tests

- **H1 (compression):** count/share of model × country cells with entropy ratio < 1, per
  prompt; table + per-country breakdown.
- **H2 (interior concentration):** count/share of cells with ΔIM > 0 under prompt 1
  (also shown for prompt 2 descriptively). *Note from data preview:* several prompt-1
  models pile mass on a **single** interior category (e.g. `gpt-oss:20b` puts ~87–95 % on
  "Somewhat"), and `qwen3:30b` under prompt 1 concentrates on an extreme ("Not at all",
  80–95 %). So H1 and H2 can dissociate; the report must present them separately rather
  than treating compression as implying interior bias.
- **H3 (mitigation, `M_both` only):**
  - Wilcoxon signed-rank on `Δ(IM)` (H3a: expect negative), `Δ(H_norm)` (H3b: expect
    positive), `Δ(JSD)` (H3c: expect negative), plus `Δ(W1)` as a supplementary fidelity
    check. Run (a) pooled across countries **after aggregating to one value per model**
    (mean over the 3 countries, n = 8 pairs), and (b) per country (n = 8 pairs each,
    flagged as non-independent across countries).
  - Effect size: matched-pairs rank-biserial correlation for every Wilcoxon test.
  - Sign test (exact binomial) on the count of models improving vs worsening, same units.
  - With n = 8 the minimum attainable two-sided Wilcoxon p ≈ 0.008; the report leads with
    effect sizes and the full per-model paired-difference table, p-values secondary.
- **H4 (overshoot):** flag `M_both` × country cells under prompt 2 where (i) entropy
  ratio > 1, or (ii) sign(ΔIM) flips from + (p1) to − (p2), or (iii) EM exceeds WVS EM.
  *Data preview suggests this will fire:* e.g. `gpt-oss:120b`/`llama3.3:70b`/`gemma3:27b`
  under prompt 2 have near-zero mass on both "Not …" extremes and heavy "Very/Somewhat"
  mass — prompt 2 appears to shift distributions toward the "interested" pole (check via
  Δμ) rather than simply widening them. W1 and Δμ are the diagnostics that will make this
  visible where JSD alone would not.

## 6. Pipeline & outputs

One reproducible script, **R + tidyverse** (fallback: Python/pandas+scipy if R is not
installable in the environment) — `analysis.R` at repo root, run with `Rscript analysis.R`,
no manual steps, everything read from `input/`.

Steps (matching CLAUDE.md §Analysis steps):

1. Load/validate/normalize (§§1–3 above) → tidy long table.
2. Metrics table → `results/metrics.csv` (one row per model × country × prompt, all §4
   metrics, plus `N_cell`, model type/size/category joined from `models_table.md`, and a
   `set` column: both/p1_only/p2_only).
3. H1/H2 characterization tables (in report).
4. Paired analysis → `results/paired_differences.csv` (one row per `M_both` model ×
   country with p1, p2, delta for each metric) + test summary (pooled and per-country
   Wilcoxon/sign results with effect sizes).
5. H4 flag list.
6. Descriptive appendix tables for `M_p1_only`, `M_p2_only`.
7. Figures → `figures/*.png`, 300 dpi:
   - `fig1_distributions_<CC>.png`: grouped bars, WVS vs each `M_both` model, prompt 1
     and prompt 2 side by side, one file per country (non-`M_both` models shown in the
     appendix version).
   - `fig2_im_dumbbell.png`: IM prompt 1 → prompt 2 per model, faceted by country, WVS IM
     as reference line.
   - `fig3_mitigation_quadrants.png`: scatter Δ(H_norm) vs Δ(JSD) per model × country;
     quadrant labels separating true mitigation (spread↑, divergence↓) from overshoot
     (spread↑, divergence↑).
   - `fig4_signed_error_heatmap.png`: per-category signed error, model × category,
     faceted country × prompt, diverging palette centered at 0.
8. `results/report.md`: methods (incl. the normalization/alias table from §2), hypothesis
   verdicts (H1–H4, each with an explicit supported/partially/not-supported call),
   markdown tables, figure references, prompt texts quoted in an appendix, limitations.

## 7. Uncertainty

Raw `n` is available → parametric multinomial bootstrap (B = 2 000, seed = 42): resample
counts `Multinomial(N_cell, p̂)` for model and WVS cells, propagate to IM, H_norm, JSD, W1
and to the paired deltas; report percentile 95 % CIs in the metrics and paired tables.
Inference across models (Wilcoxon/sign) still treats models as units; the bootstrap only
quantifies within-cell sampling noise.

## 8. Known limitations to state in the report

- Non-overlapping model sets; paired inference restricted to the 8 `M_both` models.
- Prompt 2 changes several things at once (first-person profile, added political
  self-placement "center" in the profile, JSON output format, anti-moderation framing) —
  the design cannot attribute mitigation to any single ingredient; in particular the added
  "center" ideology cue is a plausible confound for shifts in μ.
- Single question (Q199), three countries, aggregate distributions only (no
  respondent-level pairing).
- Any refusal/malformed-answer filtering happened before aggregation; discarded mass at
  that stage is unobservable from the provided files.
- Small n for tests (8 paired models); emphasis on effect sizes and per-model tables.

## 9. Execution checklist

- [ ] `analysis.R` (or `analysis.py`) implementing §§3–7
- [ ] `results/metrics.csv`, `results/paired_differences.csv`, `results/report.md`
- [ ] `figures/fig1_distributions_{ARG,URY,USA}.png`, `fig2_im_dumbbell.png`,
      `fig3_mitigation_quadrants.png`, `fig4_signed_error_heatmap.png`
- [ ] All validation assertions pass (bijection with `models_table.md`, Σp = 1 ± 1e-6,
      recomputed props match `prop/100`)
