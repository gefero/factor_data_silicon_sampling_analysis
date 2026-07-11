# Reading the results: the logic and interpretation of each metric

This document is a companion to `results/report.md`. The main report states the
verdicts; this one explains **why each metric was derived, what it can and cannot
see, and how to read its values**, using the actual numbers produced by
`analysis.py` / `analysis.R` (`results/metrics.csv`, `results/paired_differences.csv`).

## 0. What is being measured

Each observation is a **probability distribution over 4 ordered categories** —
how a model (or the real WVS sample) allocates answers to Q199 ("How interested
would you say you are in politics?"): *Very interested* (1), *Somewhat interested*
(2), *Not very interested* (3), *Not at all interested* (4).

A single number cannot describe how a model's distribution differs from the WVS
one, because it can fail in three distinct ways at once:

1. **Too concentrated** — piling mass on few categories (a *spread* problem);
2. **In the wrong place** — favoring interior or one side of the scale
   (a *location* problem);
3. **Far from the target overall** — regardless of the failure shape
   (a *fidelity* problem).

Each metric below isolates one of these aspects. The WVS reference values every
model is compared against:

| country | Very | Somewhat | Not very | Not at all | IM | H_norm | μ |
|---|---|---|---|---|---|---|---|
| ARG | 0.097 | 0.324 | 0.309 | 0.270 | 0.633 | 0.943 | 2.753 |
| URY | 0.221 | 0.284 | 0.177 | 0.319 | 0.460 | 0.982 | 2.593 |
| USA | 0.234 | 0.449 | 0.224 | 0.093 | 0.673 | 0.906 | 2.176 |

Real populations are heterogeneous: the WVS distributions are broad (H_norm
0.91–0.98, close to the maximum of 1) and each country has its own lean — the
USA toward "interested" (μ = 2.18), Argentina toward "not interested" (μ = 2.75).
A model that answers like *one plausible person, every time* will fail these
comparisons even if that person is realistic; matching a **population** requires
reproducing its internal diversity.

---

## 1. Spread: normalized Shannon entropy `H_norm`

**Definition.** `H_norm = −Σ pᵢ log₂ pᵢ / log₂ 4` ∈ [0, 1].

**Logic.** Entropy measures how evenly probability is spread. Dividing by
`log₂ 4 = 2` (the entropy of a uniform distribution over 4 categories) anchors
the scale: **1** = perfectly uniform (¼ each), **0** = everyone gives the same
answer. It is the natural statistic for the *homogenization* worry about silicon
sampling: prompted personas collapsing onto a modal answer.

**How to read it.** Values near the WVS level (≈ 0.9) mean population-like
diversity; values below ~0.5 mean most simulated respondents give one of at most
two answers.

**In these results.** The signature failure under prompt 1: `gpt-oss:20b` in the
USA puts 95.1% of answers on "Somewhat interested", giving H_norm = 0.16 against
a WVS 0.91; `gemma3:4b` in Argentina puts 93.1% on "Not very interested"
(H_norm = 0.20). These are near-deterministic answering machines, not simulated
populations.

**What it cannot see.** Entropy is *permutation-invariant*: it does not know the
categories are ordered or which ones the mass is on. A model could be maximally
diverse and still be completely wrong about *where* the mass sits. That is why
H_norm is never interpreted alone.

## 2. Spread relative to the target: entropy ratio

**Definition.** `H_norm(model) / H_norm(WVS)`, same country.

**Logic.** WVS diversity differs by country (URY 0.982 vs USA 0.906), so raw
H_norm values are not comparable across countries. The ratio re-expresses spread
as a fraction of the *observed human* spread: **< 1** = compressed relative to
the real population (hypothesis H1), **≈ 1** = human-like spread, **> 1** =
*more* diverse than humans — which is also an error, and is one of the H4
overshoot flags.

**In these results.** Under prompt 1 every one of the 33 model × country cells
is below 1 (median 0.50 — models express about half the human diversity). Prompt
2 lifts the median to 0.72 but 33/36 cells remain below 1. The instructive
exception is `llama3.2:1b` under prompt 2: ratios of 1.01 (ARG), 0.99 (URY),
1.09 (USA) — essentially human-level spread, with the USA cell slightly
*over*-dispersed.

## 3. Location: interior mass `IM` and its excess `ΔIM`

**Definition.** `IM = p(Somewhat) + p(Not very)`; `ΔIM = IM_model − IM_WVS`.

**Logic.** This is the study's operationalization of **middle-point bias**. Q199
has no neutral midpoint to hide in, so "moderation" manifests as choosing the two
*interior* options and avoiding the committed extremes ("Very", "Not at all").
IM captures exactly that. Subtracting the WVS interior mass matters because real
populations also put substantial mass in the interior (0.46–0.67): the bias claim
is not "models choose interior options" but "models choose them **more than
people do**", i.e. ΔIM > 0 (hypothesis H2).

**How to read it.** ΔIM is in probability units: `gpt-4.1-mini` in Uruguay has
IM = 0.99 vs WVS 0.46, so ΔIM = +0.53 — 53 percentage points of respondents that
should have chosen an extreme answer were moved to the interior.

**In these results.** 29/33 prompt-1 cells have ΔIM > 0 (median +0.32). The four
exceptions all belong to two models and are diagnostic: `qwen3:30b` avoids the
interior *by concentrating on an extreme* ("Not at all interested": 94.9% in ARG,
ΔIM = −0.58) — compressed (H1) without interior bias (H2). Compression and
interior bias are related but distinct failures, and IM is what separates them.

**What it cannot see.** ΔIM ≈ 0 does not mean the distribution is right — the
mass can be in the interior in the right *amount* but on the wrong *side* (see
Δμ below, and `deepseek-r1:1.5b` in §5).

## 4. Extreme mass `EM`

**Definition.** `EM = p(Very) + p(Not at all) = 1 − IM`.

**Logic.** Algebraically redundant with IM, kept because the H4 overshoot check
and the mitigation story read more naturally in this direction: a *successful*
anti-moderation prompt should restore extreme answers up to — but not beyond —
the WVS level. `EM_model > EM_WVS` under prompt 2 is an overcorrection flag.
In these results it fires only for `qwen3:30b` (all three countries).

## 5. Direction along the scale: mean position `μ` and `Δμ`

**Definition.** `μ = Σ k·p_k` for k = 1..4; `Δμ = μ_model − μ_WVS`. Higher μ =
closer to "Not at all interested".

**Logic.** The scale is ordered, so a distribution has a *direction*, not just a
shape. μ is the center of gravity; Δμ says whether the model paints the country
as more politically disengaged (Δμ > 0) or more engaged (Δμ < 0) than it is —
independently of how spread out or interior-heavy the answers are.

**In these results.** Δμ is what exposes the *mechanism* behind prompt 2's
gains: under prompt 2, 7 of the 8 paired models have negative mean Δμ — the
prompt does not merely widen distributions, it slides them toward the
"interested" pole (e.g. `gpt-oss:20b`: Δμ goes from −0.44 under prompt 1 to
−0.78 under prompt 2). That drift is invisible to IM (both interior categories
count the same) and underweighted by JSD, but it decides where mitigation works:
it helps in the USA and Uruguay, whose populations really are more interested,
and hurts in Argentina, the least interested country (μ_WVS = 2.75). It is also
a warning about a confound: prompt 2's persona includes an added "center"
political self-placement, a plausible cause of exactly this kind of shift.

It also catches errors ΔIM misses: `deepseek-r1:1.5b` in the USA has a
near-perfect interior mass (ΔIM = +0.03) yet Δμ = +0.38 — the interior total is
right, but the model swapped "Somewhat" toward "Not at all" answers, portraying
Americans as substantially less interested than they report.

## 6. Overall fidelity, shape-sensitive: Jensen–Shannon divergence `JSD`

**Definition.** `JSD(p, q) = ½·KL(p‖m) + ½·KL(q‖m)` with `m = (p+q)/2`, base-2
logs; ranges 0 (identical) to 1 (disjoint supports).

**Logic.** A symmetric, always-finite measure of "how different are these two
distributions overall". It is the *scorekeeper* for hypothesis H3c, which is the
crux of the mitigation question: an anti-moderation prompt could raise entropy
(H3b ✓) and cut interior mass (H3a ✓) while moving *away* from the real
population — more spread is only progress if divergence from the target also
drops. Requiring Δ(JSD) < 0 is what separates "true mitigation" from "different
distortion" (the quadrants of `figures/fig3_mitigation_quadrants.png`).

**How to read magnitudes here.** In these results JSD ≈ 0.02–0.06 is an
excellent match (`llama3.2:1b`, prompt 2), ≈ 0.15–0.25 a visible distortion,
and ≥ 0.35 severe (`gpt-4.1-mini` URY: 0.39; `qwen3:30b` ARG prompt 1: 0.41).

**What it cannot see.** JSD treats categories as unordered labels: moving 10% of
mass from "Very" to "Somewhat" (adjacent) costs the same as moving it to "Not at
all" (opposite end). Distance along the scale needs W1.

## 7. Overall fidelity, order-sensitive: Wasserstein-1 `W1`

**Definition.** `W1 = Σₖ |CDF_model(k) − CDF_WVS(k)|`, k = 1..3 (the CDFs agree
at k = 4 by construction). Range 0–3; units are "category steps per respondent".

**Logic.** The earth-mover's reading: the average number of scale positions each
answer would have to move to turn the model's distribution into the WVS one. It
complements JSD exactly where JSD is blind — errors that displace mass *along*
the ordinal scale.

**A useful identity.** W1 ≥ |Δμ| always, with **equality when the shift is
one-directional** (the model's CDF sits entirely on one side of the WVS CDF).
That happens in 28 of the 69 cells here — e.g. `gemini-2.5-flash` in Argentina
(W1 = 0.92 = |Δμ|): *every* displaced answer moved toward "interested". When
W1 ≫ |Δμ| the errors are two-sided: `qwen3:1.7b` in Uruguay under prompt 1 has
W1 = 0.61 but Δμ ≈ −0.01 — big opposite displacements that cancel in the mean.

**Where it earns its place.** `gpt-4.1` in Uruguay: prompt 2 leaves JSD
essentially unchanged (Δ(JSD) = −0.03, bootstrap CI [−0.07, +0.01] — a wash)
while W1 nearly doubles (0.50 → 0.95, Δ(W1) = +0.45). The categorical shape got
no worse, but the distribution slid far toward "Very interested" — a directional
error only the ordinal metric prices correctly. This is why H3c is checked with
both: JSD for shape, W1 for displacement.

## 8. Diagnosis at category level: per-category signed errors

**Definition.** `p_model(k) − p_WVS(k)` for each of the 4 categories.

**Logic.** All metrics above are summaries; the four signed errors are the
disaggregated evidence, answering *which categories* are over- and under-filled.
They are the content of `figures/fig4_signed_error_heatmap.png`, where the
prompt-1 panels show the bias as a visual pattern: red interior columns, blue
extreme columns, for almost every model — and make the exceptions (`qwen3:30b`'s
dark-red "Not at all" column) immediately visible. Under prompt 2 the pattern
rotates rather than disappears: the deficit concentrates on "Not at all
interested" (≈ −25 to −32 pp in ARG/URY for most models), the residual signature
of the drift described in §5.

---

## 9. The paired deltas: why every comparison is within-model

For the 8 models tested under both prompts (`M_both`), each metric M yields a
paired difference `Δ(M) = M(prompt 2) − M(prompt 1)`, same model, same country.
The prompt-1 and prompt-2 model rosters differ (3 models are prompt-1-only, 4
prompt-2-only), so comparing *prompt-level averages over all models* would mix
the prompt effect with a change of cast. Pairing removes the model's own
baseline: whatever is idiosyncratic to `gemma3:4b` appears in both terms and
cancels.

Reading the signs:

| Delta | Improvement is | Hypothesis | Pooled result (median over 8 models) |
|---|---|---|---|
| Δ(IM) | negative (less interior excess) | H3a | −0.21, 7/8 models |
| Δ(H_norm) | positive (more spread) | H3b | +0.20, 6/8 models |
| Δ(JSD) | negative (closer to WVS) | H3c | −0.09, 6/8 models |
| Δ(W1) | negative (less displacement) | H3c-supplementary | −0.10, 5/8 models |
| Δ\|ΔIM\| | negative (smaller interior *bias*, either sign) | — | −0.21, 8/8 models |

The last row deserves a note: for `qwen3:30b`, Δ(IM) is *positive* (+0.09) yet
that is an improvement — the model started with too *little* interior mass
(ΔIM = −0.58 in ARG) and prompt 2 moved it toward the WVS level. `Δ|ΔIM|`
measures distance from the target regardless of side, and it is the one delta on
which **all 8 models improve** — the cleanest single statement of the mitigation
result (exact Wilcoxon p = 0.008, the smallest value attainable at n = 8).

## 10. The inferential layer: what the tests and intervals mean

**Why models are the units.** A model's three country cells share one set of
weights and one prompting pipeline; they are three looks at the same system, not
independent draws. Pooled tests therefore first average each model's deltas
across countries, leaving **n = 8 paired observations**. Per-country tables are
shown for pattern-reading (they reveal the ARG/URY/USA asymmetry) but are not
independent replications.

**Wilcoxon signed-rank (exact, two-sided).** Nonparametric test that the paired
deltas are symmetric around zero — appropriate because n = 8 supports no
normality assumption and the deltas are bounded. With 8 pairs the attainable
p-values are coarse (minimum ≈ 0.008), which is why the report leans on effect
sizes and per-model tables rather than significance language.

**Matched-pairs rank-biserial correlation `r`.** The effect size companion:
`r = (W⁺ − W⁻)/(W⁺ + W⁻)`, the signed proportion of rank mass on each side.
r = −1 means every model improved (Δ|ΔIM|: r = −1.00); r = −0.89 for Δ(IM) means
the one worsening model (`qwen3:30b`) carried the smallest ranks. Values near ±1
say the direction is nearly unanimous even when p ≈ 0.05.

**Sign test.** A cruder robustness check that ignores magnitudes entirely and
counts directions (binomial against 0.5). 7/8 gives p = 0.070 — with n = 8 even
near-unanimity is not "significant", which calibrates how much weight p-values
can carry here at all.

**Bootstrap CIs (parametric multinomial, B = 2000, seed 42).** Each cell
aggregates 577–2596 individual responses, so the reported proportions carry
sampling noise. The bootstrap redraws counts from `Multinomial(N, p̂)` for both
the model cell and the WVS cell and propagates them through every metric. The
CIs answer a different question from the Wilcoxon tests: *is this individual
cell's value distinguishable from noise?* Example: `gemma3:27b` in Argentina has
Δ(JSD) = +0.13, CI [+0.09, +0.17] — that fidelity **worsening** is real, not
resampling noise; its USA Δ(JSD) = −0.01, CI [−0.03, +0.01], is a wash. What the
bootstrap does **not** capture: prompt-template variation, decoding settings, or
any upstream filtering of malformed answers — inference about *prompts in
general* still rests on the 8 models as units.

## 11. Putting it together: four archetypes in the data

The metrics are designed to be read jointly. Four real cases show the
combinations that matter:

| Case | H_ratio | ΔIM | Δμ | JSD | Reading |
|---|---|---|---|---|---|
| `gpt-oss:20b`, USA, p1 | 0.18 | +0.29 | −0.19 | 0.25 | Classic middle-point bias: collapsed onto "Somewhat" |
| `qwen3:30b`, ARG, p1 | 0.17 | −0.58 | +1.13* | 0.41 | Compression **without** interior bias: collapsed onto an extreme |
| `llama3.2:1b`, USA, p2 | 1.09 | −0.13 | +0.51 | 0.06 | Human-like spread, low divergence — the closest match in the study — but still a directional lean |
| `gemma3:27b`, ARG, p2 | 0.41 | +0.21 | −0.73* | 0.33 | Prompt-2 overshoot: interior mass fell, but the distribution slid past WVS toward "interested" and fidelity *worsened* |

\* per-model mean across countries for Δμ where noted in §4 of the main report;
other values are the cell's own.

The one-line summary of the whole design: **H_norm asks "is there a population
here at all?", ΔIM asks "is the moderation bias present?", Δμ asks "which way
does it lean?", and JSD/W1 ask "did any of this actually bring the model closer
to the humans?"** A mitigation claim needs the right answer on all four — which
is exactly what H3a–H3c, checked jointly, enforce.
