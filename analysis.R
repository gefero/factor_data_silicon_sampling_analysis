#!/usr/bin/env Rscript
# Middle-point bias mitigation analysis — WVS Q199, Prompt 1 vs Prompt 2.
#
# R replication of analysis.py (same pipeline, metrics, tests, figures and
# report structure). Deterministic quantities (metrics, paired deltas, test
# statistics) reproduce analysis.py exactly; bootstrap CIs use the same design
# (parametric multinomial, B = 2000, seed = 42) but R's RNG, so they differ
# from the Python CIs only by resampling noise.
#
# Run:  Rscript analysis.R
# Outputs: results/metrics.csv, results/paired_differences.csv,
#          results/report.md, figures/*.png (300 dpi)

# This script and its outputs are UTF-8. Under a plain "C" locale R escapes
# non-ASCII on output (report text becomes "<ce><94>", plot glyphs break), so
# switch LC_CTYPE to a UTF-8 locale if the session didn't start with one.
if (!grepl("UTF-8", Sys.getlocale("LC_CTYPE"), ignore.case = TRUE)) {
  for (loc in c("C.UTF-8", "C.utf8", "en_US.UTF-8")) {
    suppressWarnings(Sys.setlocale("LC_CTYPE", loc))
    if (grepl("UTF-8", Sys.getlocale("LC_CTYPE"), ignore.case = TRUE)) break
  }
}

suppressMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(purrr)
  library(stringr)
  library(tibble)
  library(ggplot2)
  library(glue)
})

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEED <- 42
B_BOOT <- 2000
INPUT <- "input"
RESULTS <- "results"
FIGURES <- "figures"

CATEGORIES <- c("Very interested", "Somewhat interested",
                "Not very interested", "Not at all interested")
CAT_SHORT <- c("Very", "Somewhat", "Not very", "Not at all")
COUNTRIES <- c("ARG", "URY", "USA")

MODEL_ALIASES <- c("gpt-4.1:176000b" = "gpt-4.1")

# models_table.md (display name, size) -> canonical CSV model ID
TABLE_TO_ID <- c(
  "deepseek-r1|1.5b"       = "deepseek-r1:1.5b",
  "qwen 3|1.7b"            = "qwen3:1.7b",
  "qwen 3|8b"              = "qwen3:8b",
  "qwen 3|30b"             = "qwen3:30b",
  "llama 3.1|8b"           = "llama3.1:8b",
  "llama 3.3|70b"          = "llama3.3:70b",
  "llama3.2|1b"            = "llama3.2:1b",
  "llama3.2|3b"            = "llama3.2:3b",
  "gemma3|4b"              = "gemma3:4b",
  "gemma3|27b"             = "gemma3:27b",
  "gpt-4.1 mini|~15b"      = "gpt-4.1-mini:15b",
  "gemini 2.5 flash|~25b"  = "gemini-2.5-flash:25b",
  "gpt-4.1|~175b"          = "gpt-4.1",
  "gpt-oss|20b"            = "gpt-oss:20b",
  "gpt-oss|120b"           = "gpt-oss:120b"
)

# Validated palette (dataviz reference palette, light mode)
C_SURFACE <- "#fcfcfb"; C_INK <- "#0b0b0b"; C_INK2 <- "#52514e"
C_MUTED <- "#898781"; C_GRID <- "#e1e0d9"; C_BASE <- "#c3c2b7"
C_P1 <- "#2a78d6"; C_P2 <- "#1baf7a"; C_P3 <- "#eda100"; C_WVS <- "#898781"
COUNTRY_COLORS <- setNames(c(C_P1, C_P2, C_P3), COUNTRIES)
COUNTRY_SHAPES <- setNames(c(16, 15, 17), COUNTRIES)   # secondary encoding

# ---------------------------------------------------------------------------
# Loading & validation
# ---------------------------------------------------------------------------
normalize_model <- function(x) {
  m <- str_to_lower(str_trim(x))
  ifelse(m %in% names(MODEL_ALIASES), MODEL_ALIASES[m], m)
}

load_distribution_csv <- function(path, prompt_label) {
  df <- read_csv(path, show_col_types = FALSE)
  model_col <- if ("llm_model" %in% names(df)) "llm_model" else "model_name"
  df <- rename(df, model = all_of(model_col))
  df$model <- normalize_model(df$model)
  resp <- str_to_lower(str_trim(df$response))
  unknown <- setdiff(unique(resp), str_to_lower(CATEGORIES))
  if (length(unknown) > 0)
    stop(glue("{path}: non-substantive categories present: ",
              "{paste(unknown, collapse = ', ')}. ",
              "Add handling to drop & report their mass."))
  df$category <- CATEGORIES[match(resp, str_to_lower(CATEGORIES))]
  df$prompt <- prompt_label
  select(df, country, model, prompt, category, n)
}

parse_models_table <- function(path) {
  lines <- readLines(path)
  rows <- list()
  for (line in lines) {
    line <- str_trim(line)
    if (!startsWith(line, "|")) next
    if (str_detect(line, "^[|: -]+$")) next        # separator row
    cells <- str_trim(str_split_1(str_remove_all(line, "^\\||\\|$"), "\\|"))
    if (length(cells) < 5 || str_to_lower(cells[1]) == "model") next
    key <- paste(str_to_lower(cells[1]), str_to_lower(cells[3]), sep = "|")
    if (!key %in% names(TABLE_TO_ID))
      stop(glue("models_table.md row not in TABLE_TO_ID map: {line}"))
    prompts <- str_trim(str_split_1(cells[5], "&"))
    rows[[length(rows) + 1]] <- tibble(
      model = unname(TABLE_TO_ID[key]),
      display = paste(cells[1], cells[3]),
      type = cells[2], size = cells[3], size_category = cells[4],
      in_p1 = "1" %in% prompts, in_p2 = "2" %in% prompts)
  }
  meta <- bind_rows(rows)
  stopifnot(!any(duplicated(meta$model)))
  meta
}

validate_membership <- function(long, meta) {
  for (pr in c("1", "2")) {
    csv_models <- unique(long$model[long$prompt == pr])
    table_models <- meta$model[if (pr == "1") meta$in_p1 else meta$in_p2]
    extra_csv <- setdiff(csv_models, table_models)
    extra_table <- setdiff(table_models, csv_models)
    if (length(extra_csv) > 0 || length(extra_table) > 0)
      stop(glue("prompt {pr} membership mismatch — in CSV only: ",
                "{paste(sort(extra_csv), collapse = ', ')}; in models_table.md ",
                "only: {paste(sort(extra_table), collapse = ', ')}"))
  }
}

to_prob_vectors <- function(long) {
  wide <- long |>
    group_by(model, country, prompt, category) |>
    summarise(n = sum(n), .groups = "drop") |>
    pivot_wider(names_from = category, values_from = n) |>
    select(model, country, prompt, all_of(CATEGORIES))
  counts <- as.matrix(wide[, CATEGORIES])
  stopifnot(!anyNA(counts))
  wide$N <- rowSums(counts)
  probs <- counts / wide$N
  stopifnot(all(abs(rowSums(probs) - 1) < 1e-6))
  for (k in 1:4) wide[[paste0("p_", k)]] <- probs[, k]
  wide
}

# ---------------------------------------------------------------------------
# Metric functions (operate on (B, 4) matrices of probabilities)
# ---------------------------------------------------------------------------
as_mat <- function(p) if (is.matrix(p)) p else matrix(p, nrow = 1)

h_norm <- function(p) {
  p <- as_mat(p)
  t <- ifelse(p > 0, p * log2(p), 0)
  -rowSums(t) / 2                       # log2(4) = 2
}

interior_mass <- function(p) { p <- as_mat(p); p[, 2] + p[, 3] }

jsd <- function(p, q) {
  p <- as_mat(p); q <- as_mat(q)
  m <- (p + q) / 2
  kl <- function(a, b) {
    t <- suppressWarnings(ifelse(a > 0, a * (log2(a) - log2(b)), 0))
    rowSums(t)
  }
  0.5 * kl(p, m) + 0.5 * kl(q, m)
}

wasserstein1 <- function(p, q) {
  p <- as_mat(p); q <- as_mat(q)
  cdf <- function(x) t(apply(x, 1, cumsum))
  rowSums(abs(cdf(p) - cdf(q))[, 1:3, drop = FALSE])
}

mean_position <- function(p) { p <- as_mat(p); as.vector(p %*% (1:4)) }

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
bootstrap_probs <- function(counts) {
  n <- round(sum(counts))
  t(rmultinom(B_BOOT, n, counts / sum(counts))) / n   # B x 4
}

ci <- function(x) unname(quantile(x, c(0.025, 0.975)))

# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
rank_biserial <- function(d) {
  d <- d[d != 0]
  r <- rank(abs(d))
  w_plus <- sum(r[d > 0]); w_minus <- sum(r[d < 0])
  (w_plus - w_minus) / (w_plus + w_minus)
}

paired_tests <- function(deltas) {
  res <- wilcox.test(deltas, exact = TRUE)
  n_neg <- sum(deltas < 0); n_pos <- sum(deltas > 0)
  sign <- binom.test(n_neg, n_neg + n_pos, 0.5)
  tibble(n = length(deltas), median = median(deltas),
         wilcoxon_p = res$p.value, rank_biserial = rank_biserial(deltas),
         n_improve = n_neg, n_worsen = n_pos, sign_p = sign$p.value)
}

# ---------------------------------------------------------------------------
# Figure styling
# ---------------------------------------------------------------------------
theme_viz <- function(grid = "y") {
  th <- theme_minimal(base_size = 8) +
    theme(
      plot.background = element_rect(fill = C_SURFACE, colour = NA),
      panel.background = element_rect(fill = C_SURFACE, colour = NA),
      panel.grid.minor = element_blank(),
      axis.text = element_text(colour = C_INK2, size = 6.5),
      axis.title = element_text(colour = C_INK2, size = 8),
      axis.line = element_line(colour = C_BASE, linewidth = 0.4),
      axis.ticks = element_line(colour = C_BASE, linewidth = 0.4),
      strip.text = element_text(colour = C_INK, face = "bold", size = 8,
                                hjust = 0),
      plot.title = element_text(colour = C_INK, face = "bold", size = 10),
      legend.position = "top",
      legend.title = element_blank(),
      legend.text = element_text(colour = C_INK2, size = 8),
      plot.title.position = "plot")
  grid_line <- element_line(colour = C_GRID, linewidth = 0.3)
  if (grid == "y") {
    th <- th + theme(panel.grid.major.y = grid_line,
                     panel.grid.major.x = element_blank())
  } else if (grid == "x") {
    th <- th + theme(panel.grid.major.x = grid_line,
                     panel.grid.major.y = element_blank())
  } else {
    th <- th + theme(panel.grid.major = element_blank())
  }
  th
}

save_fig <- function(plot, name, width, height) {
  path <- file.path(FIGURES, name)
  ggsave(path, plot, width = width, height = height, dpi = 300,
         bg = C_SURFACE)
  cat(glue("  wrote {path}"), "\n")
}

# ---------------------------------------------------------------------------
# Markdown helpers
# ---------------------------------------------------------------------------
md_table <- function(df, fmt = "%.3f") {
  df <- as.data.frame(df)
  for (c in names(df)) {
    if (is.double(df[[c]]))
      df[[c]] <- ifelse(is.na(df[[c]]), "—", sprintf(fmt, df[[c]]))
    else if (is.logical(df[[c]]))
      df[[c]] <- ifelse(df[[c]], "True", "False")
    else
      df[[c]] <- as.character(df[[c]])   # avoid apply()'s width-padding
  }
  header <- paste0("| ", paste(names(df), collapse = " | "), " |")
  sep <- paste0("|", paste(rep("---", ncol(df)), collapse = "|"), "|")
  rows <- apply(df, 1, function(r) paste0("| ", paste(r, collapse = " | "), " |"))
  paste(c(header, sep, rows), collapse = "\n")
}

# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
dir.create(RESULTS, showWarnings = FALSE)
dir.create(FIGURES, showWarnings = FALSE)
set.seed(SEED)

# --- 1. Load ---------------------------------------------------------------
emp <- load_distribution_csv(file.path(INPUT, "distributions_empirical.csv"), "wvs")
p1  <- load_distribution_csv(file.path(INPUT, "distributions_prompt_1.csv"), "1")
p2  <- load_distribution_csv(file.path(INPUT, "distributions_prompt_2.csv"), "2")
meta <- parse_models_table(file.path(INPUT, "models_table.md"))

long <- bind_rows(p1, p2)
validate_membership(long, meta)

# Cross-check recomputed proportions against the files' prop column
for (path in file.path(INPUT, c("distributions_prompt_1.csv",
                                "distributions_prompt_2.csv",
                                "distributions_empirical.csv"))) {
  raw <- read_csv(path, show_col_types = FALSE)
  mcol <- if ("llm_model" %in% names(raw)) "llm_model" else "model_name"
  raw <- raw |>
    group_by(.data[[mcol]], country) |>
    mutate(recomputed = n / sum(n)) |>
    ungroup()
  stopifnot(all(abs(raw$recomputed - raw$prop / 100) < 1e-6))
}

m_both <- sort(meta$model[meta$in_p1 & meta$in_p2])
m_p1_only <- sort(meta$model[meta$in_p1 & !meta$in_p2])
m_p2_only <- sort(meta$model[!meta$in_p1 & meta$in_p2])
set_of <- c(setNames(rep("both", length(m_both)), m_both),
            setNames(rep("p1_only", length(m_p1_only)), m_p1_only),
            setNames(rep("p2_only", length(m_p2_only)), m_p2_only))
cat(glue("M_both (n={length(m_both)}): {paste(m_both, collapse = ', ')}"), "\n")
cat(glue("M_p1_only (n={length(m_p1_only)}): {paste(m_p1_only, collapse = ', ')}"), "\n")
cat(glue("M_p2_only (n={length(m_p2_only)}): {paste(m_p2_only, collapse = ', ')}"), "\n")

wide_model <- to_prob_vectors(long)
wide_wvs <- to_prob_vectors(emp)
rownames_wvs <- wide_wvs$country
pcols <- paste0("p_", 1:4)
wvs_p <- as.matrix(wide_wvs[, pcols]); rownames(wvs_p) <- rownames_wvs
wvs_counts <- as.matrix(wide_wvs[, CATEGORIES]); rownames(wvs_counts) <- rownames_wvs
wvs_N <- setNames(wide_wvs$N, rownames_wvs)

# --- 2. Bootstrap resamples --------------------------------------------------
boot_wvs <- map(setNames(COUNTRIES, COUNTRIES),
                \(c) bootstrap_probs(wvs_counts[c, ]))
boot <- list()
for (i in seq_len(nrow(wide_model))) {
  r <- wide_model[i, ]
  boot[[paste(r$model, r$country, r$prompt, sep = "|")]] <-
    bootstrap_probs(as.numeric(r[, CATEGORIES]))
}

# --- 3. Metrics table ----------------------------------------------------------
metrics <- map_dfr(seq_len(nrow(wide_model)), function(i) {
  r <- wide_model[i, ]
  p <- as.numeric(r[, pcols])
  q <- wvs_p[r$country, ]
  bp <- boot[[paste(r$model, r$country, r$prompt, sep = "|")]]
  bq <- boot_wvs[[r$country]]
  h_wvs <- h_norm(q)
  rec <- tibble(
    model = r$model, country = r$country, prompt = r$prompt,
    set = unname(set_of[r$model]), N = as.integer(r$N),
    p_1 = p[1], p_2 = p[2], p_3 = p[3], p_4 = p[4],
    H_norm = h_norm(p), H_norm_wvs = h_wvs,
    entropy_ratio = h_norm(p) / h_wvs,
    IM = interior_mass(p), IM_wvs = interior_mass(q),
    dIM = interior_mass(p) - interior_mass(q),
    EM = 1 - interior_mass(p),
    JSD = jsd(p, q), W1 = wasserstein1(p, q),
    mu = mean_position(p), dmu = mean_position(p) - mean_position(q),
    err_1 = p[1] - q[1], err_2 = p[2] - q[2],
    err_3 = p[3] - q[3], err_4 = p[4] - q[4])
  for (m in list(c("H_norm", "h"), c("IM", "im"), c("JSD", "j"), c("W1", "w"))) {
    arr <- switch(m[2], h = h_norm(bp), im = interior_mass(bp),
                  j = jsd(bp, bq), w = wasserstein1(bp, bq))
    bounds <- ci(arr)
    rec[[paste0(m[1], "_lo")]] <- bounds[1]
    rec[[paste0(m[1], "_hi")]] <- bounds[2]
  }
  rec
}) |>
  left_join(meta[, c("model", "display", "type", "size_category")], by = "model") |>
  arrange(prompt, model, country)
write_csv(metrics, file.path(RESULTS, "metrics.csv"))
cat(glue("  wrote {RESULTS}/metrics.csv ({nrow(metrics)} rows)"), "\n")

# WVS reference metrics per country
wvs_ref <- map_dfr(COUNTRIES, \(c) tibble(
  country = c,
  p_1 = wvs_p[c, 1], p_2 = wvs_p[c, 2], p_3 = wvs_p[c, 3], p_4 = wvs_p[c, 4],
  H_norm = h_norm(wvs_p[c, ]), IM = wvs_p[c, 2] + wvs_p[c, 3],
  mu = mean_position(wvs_p[c, ]), N = as.integer(wvs_N[c])))

# --- 4. H1 / H2 characterization -------------------------------------------------
h1h2 <- map_dfr(c("1", "2"), function(pr) {
  sub <- filter(metrics, prompt == pr)
  tibble(prompt = pr, cells = nrow(sub),
         compression = sum(sub$entropy_ratio < 1),
         interior_excess = sum(sub$dIM > 0),
         median_entropy_ratio = median(sub$entropy_ratio),
         median_dIM = median(sub$dIM))
})

# --- 5. Paired analysis (M_both) -----------------------------------------------
paired <- map_dfr(m_both, function(model) map_dfr(COUNTRIES, function(country) {
  r1 <- filter(metrics, model == !!model, country == !!country, prompt == "1")
  r2 <- filter(metrics, model == !!model, country == !!country, prompt == "2")
  bp1 <- boot[[paste(model, country, "1", sep = "|")]]
  bp2 <- boot[[paste(model, country, "2", sep = "|")]]
  bq <- boot_wvs[[country]]
  rec <- tibble(
    model = model, country = country,
    IM_p1 = r1$IM, IM_p2 = r2$IM, d_IM = r2$IM - r1$IM,
    dIM_p1 = r1$dIM, dIM_p2 = r2$dIM,
    H_p1 = r1$H_norm, H_p2 = r2$H_norm, d_H = r2$H_norm - r1$H_norm,
    JSD_p1 = r1$JSD, JSD_p2 = r2$JSD, d_JSD = r2$JSD - r1$JSD,
    W1_p1 = r1$W1, W1_p2 = r2$W1, d_W1 = r2$W1 - r1$W1,
    d_absdIM = abs(r2$dIM) - abs(r1$dIM),
    er_p1 = r1$entropy_ratio, er_p2 = r2$entropy_ratio,
    dmu_p1 = r1$dmu, dmu_p2 = r2$dmu)
  deltas <- list(d_IM = interior_mass(bp2) - interior_mass(bp1),
                 d_H = h_norm(bp2) - h_norm(bp1),
                 d_JSD = jsd(bp2, bq) - jsd(bp1, bq),
                 d_W1 = wasserstein1(bp2, bq) - wasserstein1(bp1, bq))
  for (nm in names(deltas)) {
    bounds <- ci(deltas[[nm]])
    rec[[paste0(nm, "_lo")]] <- bounds[1]
    rec[[paste0(nm, "_hi")]] <- bounds[2]
  }
  rec$flag_er_gt1 <- r2$entropy_ratio > 1
  rec$flag_sign_flip <- (r1$dIM > 0) && (r2$dIM < 0)
  rec$flag_em_above_wvs <- r2$EM > (1 - r2$IM_wvs)
  rec
}))
write_csv(paired, file.path(RESULTS, "paired_differences.csv"))
cat(glue("  wrote {RESULTS}/paired_differences.csv ({nrow(paired)} rows)"), "\n")

# Tests: pooled (one value per model = mean across countries) and per country
delta_cols <- c("d_IM", "d_H", "d_JSD", "d_W1", "d_absdIM")
per_model <- paired |>
  group_by(model) |>
  summarise(across(all_of(c(delta_cols, "dmu_p1", "dmu_p2")), mean),
            .groups = "drop")
tests <- map_dfr(delta_cols, function(mcol) {
  bind_rows(
    paired_tests(per_model[[mcol]]) |>
      mutate(metric = mcol, scope = "pooled (per-model mean)", .before = 1),
    map_dfr(COUNTRIES, \(c) paired_tests(paired[[mcol]][paired$country == c]) |>
              mutate(metric = mcol, scope = c, .before = 1)))
})

# --- 6. Figures --------------------------------------------------------------
src_levels <- c("WVS (empirical)", "Prompt 1", "Prompt 2")
fill_scale <- scale_fill_manual(
  values = setNames(c(C_WVS, C_P1, C_P2), src_levels), limits = src_levels)

dist_long <- function(models, prompts) {
  map_dfr(models, function(m) map_dfr(COUNTRIES, function(c) {
    bind_rows(
      tibble(model = m, country = c, source = src_levels[1],
             category = CAT_SHORT, p = wvs_p[c, ]),
      map_dfr(prompts, function(pr) {
        row <- filter(metrics, model == m, country == c, prompt == pr)
        if (nrow(row) == 0) return(tibble())
        tibble(model = m, country = c, source = src_levels[as.integer(pr) + 1],
               category = CAT_SHORT, p = as.numeric(row[, pcols]))
      }))
  }))
}

# fig1: grouped bars per country, M_both models, WVS vs P1 vs P2
for (ctry in COUNTRIES) {
  d <- dist_long(m_both, c("1", "2")) |>
    filter(country == ctry) |>
    mutate(category = factor(category, CAT_SHORT),
           source = factor(source, src_levels))
  g <- ggplot(d, aes(category, p, fill = source)) +
    geom_col(position = position_dodge(width = 0.82), width = 0.75) +
    facet_wrap(~model, ncol = 2) +
    fill_scale +
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
    labs(title = glue("Q199 response distributions — {ctry} ",
                      "(models tested under both prompts)"),
         x = NULL, y = NULL) +
    theme_viz("y")
  save_fig(g, glue("fig1_distributions_{ctry}.png"), 7.5, 10)
}

# fig1 appendix: single-prompt models
only <- bind_rows(tibble(model = m_p1_only, pr = "1"),
                  tibble(model = m_p2_only, pr = "2"))
d_app <- map_dfr(seq_len(nrow(only)), function(i) {
  dist_long(only$model[i], only$pr[i]) |>
    mutate(label = glue("{only$model[i]}  (prompt {only$pr[i]} only)"))
}) |>
  mutate(category = factor(category, CAT_SHORT),
         source = factor(source, src_levels),
         label = factor(label, unique(label)))
g <- ggplot(d_app, aes(category, p, fill = source)) +
  geom_col(position = position_dodge(width = 0.82), width = 0.75) +
  facet_grid(label ~ country) +
  fill_scale +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  labs(title = "Q199 distributions — models tested under a single prompt (descriptive)",
       x = NULL, y = NULL) +
  theme_viz("y") +
  theme(strip.text.y = element_text(angle = 0, hjust = 0, size = 6.5))
save_fig(g, "fig1_distributions_appendix.png", 9.5, 11)

# fig2: IM dumbbell p1 -> p2, per model, per country
order_models <- per_model_order <- paired |>
  group_by(model) |>
  summarise(m = mean(IM_p1)) |>
  arrange(m) |>
  pull(model)
d2 <- paired |> mutate(model = factor(model, order_models))
g <- ggplot(d2) +
  geom_vline(data = wvs_ref, aes(xintercept = IM), colour = C_INK,
             linewidth = 0.45) +
  geom_segment(aes(x = IM_p1, xend = IM_p2, y = model, yend = model),
               colour = C_BASE, linewidth = 0.5) +
  geom_point(aes(IM_p1, model, colour = "Prompt 1"), size = 2.1,
             stroke = 0.9) +
  geom_point(aes(IM_p2, model, colour = "Prompt 2"), size = 2.1,
             stroke = 0.9) +
  facet_wrap(~country) +
  scale_colour_manual(values = c("Prompt 1" = C_P1, "Prompt 2" = C_P2)) +
  scale_x_continuous(limits = c(0, 1.02)) +
  labs(title = paste("Interior-mass shift, prompt 1 → prompt 2",
                     "(models tested under both prompts)"),
       subtitle = "Black line: WVS interior mass",
       x = "Interior mass  p(Somewhat) + p(Not very)", y = NULL) +
  theme_viz("x") +
  theme(plot.subtitle = element_text(colour = C_INK2, size = 8))
save_fig(g, "fig2_im_dumbbell.png", 9.5, 3.8)

# fig3: mitigation quadrants
lab_drift <- filter(paired, d_JSD > 0)
lab_best <- slice_min(paired, d_JSD, n = 1)
quad <- function(x, y, hj, vj, txt)
  annotate("text", x = x, y = y, hjust = hj, vjust = vj, label = txt,
           fontface = "italic", colour = C_MUTED, size = 2.6)
g <- ggplot(paired, aes(d_H, d_JSD)) +
  geom_hline(yintercept = 0, colour = C_BASE, linewidth = 0.4) +
  geom_vline(xintercept = 0, colour = C_BASE, linewidth = 0.4) +
  geom_point(aes(colour = country, shape = country), size = 2.4) +
  geom_text(data = lab_drift, aes(label = glue("{model} ({country})")),
            hjust = 0, nudge_x = 0.012, nudge_y = -0.004,
            size = 2.3, colour = C_INK2) +
  geom_text(data = lab_best, aes(label = glue("{model} ({country})")),
            hjust = 1, nudge_x = -0.012, nudge_y = 0.004,
            size = 2.3, colour = C_INK2) +
  quad(Inf, -Inf, 1.05, -0.6, "spread ↑ · fidelity ↑ (true mitigation)") +
  quad(Inf, Inf, 1.05, 1.6, "spread ↑ · fidelity ↓ (overshoot / drift)") +
  quad(-Inf, -Inf, -0.05, -0.6, "spread ↓ · fidelity ↑") +
  quad(-Inf, Inf, -0.05, 1.6, "spread ↓ · fidelity ↓") +
  scale_colour_manual(values = COUNTRY_COLORS, name = "Country") +
  scale_shape_manual(values = COUNTRY_SHAPES, name = "Country") +
  scale_y_continuous(expand = expansion(mult = 0.12)) +
  labs(title = "Does prompt 2 add spread AND fidelity?  (one point per model × country)",
       x = "Δ normalized entropy (prompt 2 − prompt 1)",
       y = "Δ JSD vs WVS (prompt 2 − prompt 1)") +
  theme_viz("none") +
  theme(legend.position = "right", legend.title = element_text(colour = C_INK2))
save_fig(g, "fig3_mitigation_quadrants.png", 6.6, 5.4)

# fig4: signed-error heatmap
all_models <- c(sort(m_both), sort(m_p1_only), sort(m_p2_only))
err_long <- expand_grid(model = all_models, country = COUNTRIES,
                        prompt = c("1", "2"), k = 1:4) |>
  left_join(metrics |>
              select(model, country, prompt, starts_with("err_")) |>
              pivot_longer(starts_with("err_"), names_to = "k",
                           names_prefix = "err_", values_to = "err") |>
              mutate(k = as.integer(k)),
            by = c("model", "country", "prompt", "k")) |>
  mutate(category = factor(CAT_SHORT[k], CAT_SHORT),
         model = factor(model, rev(all_models)),
         facet = factor(glue("{country} — prompt {prompt}"),
                        levels = c(outer(COUNTRIES, c("1", "2"),
                                         \(c, p) glue("{c} — prompt {p}")))))
vmax <- max(abs(err_long$err), na.rm = TRUE)
div_cols <- c("#0d366b", "#2a78d6", "#86b6ef", "#f0efec",
              "#ec9a89", "#d03b3b", "#7f1d1d")
g <- ggplot(err_long, aes(category, model)) +
  geom_tile(aes(fill = err), colour = C_SURFACE, linewidth = 0.6) +
  geom_text(aes(label = ifelse(is.na(err), "·", sprintf("%+.0f", err * 100)),
                colour = !is.na(err) & abs(err) > vmax * 0.55),
            size = 1.9) +
  facet_wrap(~facet, nrow = 2) +
  scale_fill_gradientn(colours = div_cols, limits = c(-vmax, vmax),
                       na.value = C_SURFACE,
                       name = "signed error, percentage points (model − WVS)") +
  scale_colour_manual(values = c("TRUE" = "#ffffff", "FALSE" = C_INK),
                      guide = "none") +
  labs(title = "Per-category signed error vs WVS (· = model not tested under this prompt)",
       x = NULL, y = NULL) +
  theme_viz("none") +
  theme(legend.position = "right", legend.direction = "vertical",
        legend.title = element_text(colour = C_INK2, size = 7, angle = 90),
        axis.text = element_text(size = 6))
save_fig(g, "fig4_signed_error_heatmap.png", 10.5, 8.5)

# --- 7. Report -----------------------------------------------------------------
prompts_text <- paste(readLines(file.path(INPUT, "prompt_examples.md")),
                      collapse = "\n")

verdict_share <- function(share) {
  if (share >= 0.75) "**Supported**"
  else if (share >= 0.5) "**Partially supported**"
  else "**Not supported**"
}

h1_share <- setNames(h1h2$compression / h1h2$cells, h1h2$prompt)
h2_share <- setNames(h1h2$interior_excess / h1h2$cells, h1h2$prompt)
tp <- as.data.frame(filter(tests, scope == "pooled (per-model mean)"))
rownames(tp) <- tp$metric
tj <- as.data.frame(filter(tests, metric == "d_JSD",
                           scope != "pooled (per-model mean)"))
rownames(tj) <- tj$scope
flags <- filter(paired, flag_er_gt1 | flag_sign_flip | flag_em_above_wvs)
n_more_extreme <- sum(paired$d_JSD > 0)

wvs_tbl <- wvs_ref |>
  rename(!!CATEGORIES[1] := p_1, !!CATEGORIES[2] := p_2,
         !!CATEGORIES[3] := p_3, !!CATEGORIES[4] := p_4) |>
  select(country, all_of(CATEGORIES), IM, H_norm, mu, N)

h12_tbl <- h1h2 |>
  transmute(prompt,
            `cells with entropy ratio < 1 (H1)` = glue("{compression}/{cells}"),
            `cells with ΔIM > 0 (H2)` = glue("{interior_excess}/{cells}"),
            `median entropy ratio` = median_entropy_ratio,
            `median ΔIM` = median_dIM)

paired_tbl <- select(paired, model, country, IM_p1, IM_p2, d_IM,
                     H_p1, H_p2, d_H, JSD_p1, JSD_p2, d_JSD,
                     W1_p1, W1_p2, d_W1)

tests_tbl <- tests |>
  select(metric, scope, n, median, wilcoxon_p, rank_biserial,
         `n < 0` = n_improve, `n > 0` = n_worsen, sign_p)

only_tbl <- metrics |>
  filter(set != "both") |>
  select(model, set, country, prompt, IM, dIM, entropy_ratio, JSD, W1, dmu) |>
  arrange(set, model, country)

per_model_tbl <- per_model |>
  select(model, `Δ(IM)` = d_IM, `Δ(H_norm)` = d_H, `Δ(JSD)` = d_JSD,
         `Δ(W1)` = d_W1, `Δ|ΔIM|` = d_absdIM,
         `Δμ (p1)` = dmu_p1, `Δμ (p2)` = dmu_p2)

flags_tbl <- flags |>
  select(model, country, `entropy ratio (p2)` = er_p2, `ΔIM (p1)` = dIM_p1,
         `ΔIM (p2)` = dIM_p2, `entropy>WVS` = flag_er_gt1,
         `ΔIM sign flip` = flag_sign_flip, `EM>WVS` = flag_em_above_wvs)

h1_min_share <- min(h1_share)
h1_qualifier <- if (h1_min_share >= 0.75) "large majority of" else
  if (h1_min_share >= 0.5) "majority of" else "minority of"
fmt3p <- function(x) sprintf("%+.3f", x)
fmt2p <- function(x) sprintf("%+.2f", x)
fmt4 <- function(x) sprintf("%.4f", x)
h1p1 <- filter(h1h2, prompt == "1"); h1p2 <- filter(h1h2, prompt == "2")

report <- glue('# Middle-point bias mitigation — WVS Q199, Prompt 1 vs Prompt 2

*Generated by `analysis.R` (R tidyverse replication of `analysis.py`).
Seed = {SEED}; bootstrap B = {B_BOOT}.*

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
`Don\'t know`/`No answer` and refusals were removed upstream of the provided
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
the 3 countries, n = {length(m_both)}) to avoid treating a model\'s 3 country cells as
independent; per-country tests (n = {length(m_both)} each) are shown but are not
independent replications. With n = {length(m_both)} the smallest attainable two-sided
Wilcoxon p is ≈ 0.008, so effect sizes and per-model tables carry the argument.

## 2. Model sets (paired design)

- **M_both (n = {length(m_both)})** — paired analysis: {paste0("`", m_both, "`", collapse = ", ")}
- **M_p1_only (n = {length(m_p1_only)})** — descriptive only: {paste0("`", m_p1_only, "`", collapse = ", ")}
- **M_p2_only (n = {length(m_p2_only)})** — descriptive only: {paste0("`", m_p2_only, "`", collapse = ", ")}

Prompt-level summaries pooling the `*_only` sets across prompts would confound the
prompt effect with model composition and are **not** used for any prompt 1 vs
prompt 2 comparison.

### WVS reference distributions

{md_table(wvs_tbl)}

*(IM = interior mass; μ = mean scale position, 1 = Very … 4 = Not at all.)*

## 3. Baseline bias (H1 — compression, H2 — interior concentration)

{md_table(h12_tbl)}

- **H1 (compression):** {h1p1$compression}/{h1p1$cells} prompt-1 cells and {h1p2$compression}/{h1p2$cells} prompt-2 cells have entropy ratio < 1. {verdict_share(h1_min_share)} — LLM distributions are more concentrated than WVS in the {h1_qualifier} cells under both prompts.
- **H2 (interior concentration under prompt 1):** {h1p1$interior_excess}/{h1p1$cells} prompt-1 cells have ΔIM > 0. {verdict_share(h2_share[["1"]])}.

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

{md_table(tests_tbl, fmt = "%.4f")}

### Verdicts

- **H3a (interior concentration drops):** median pooled Δ(IM) = {fmt3p(tp["d_IM", "median"])}, rank-biserial r = {fmt2p(tp["d_IM", "rank_biserial"])}, Wilcoxon p = {fmt4(tp["d_IM", "wilcoxon_p"])}; {tp["d_IM", "n_improve"]}/{tp["d_IM", "n"]} models reduce IM. {verdict_share(tp["d_IM", "n_improve"] / tp["d_IM", "n"])}.
- **H3b (entropy rises):** median pooled Δ(H_norm) = {fmt3p(tp["d_H", "median"])}, r = {fmt2p(tp["d_H", "rank_biserial"])}, p = {fmt4(tp["d_H", "wilcoxon_p"])}; {tp["d_H", "n_worsen"]}/{tp["d_H", "n"]} models increase entropy. {verdict_share(tp["d_H", "n_worsen"] / tp["d_H", "n"])}.
- **H3c (fidelity improves, JSD drops):** median pooled Δ(JSD) = {fmt3p(tp["d_JSD", "median"])}, r = {fmt2p(tp["d_JSD", "rank_biserial"])}, p = {fmt4(tp["d_JSD", "wilcoxon_p"])}; {tp["d_JSD", "n_improve"]}/{tp["d_JSD", "n"]} models improve fidelity. Supplementary Δ(W1): median {fmt3p(tp["d_W1", "median"])}, {tp["d_W1", "n_improve"]}/{tp["d_W1", "n"]} improve. {verdict_share(tp["d_JSD", "n_improve"] / tp["d_JSD", "n"])}.

The fidelity gain is not uniform across countries: Δ(JSD) improves in
{tj["URY", "n_improve"]}/8 models in URY and {tj["USA", "n_improve"]}/8
in USA, but only {tj["ARG", "n_improve"]}/8 in ARG. Prompt 2 shifts most
models toward the "interested" pole (Δμ under prompt 2 is negative for 7/8 models,
§4 table). That shift helps in URY and USA, whose WVS respondents report more
interest (μ_WVS = {sprintf("%.2f", wvs_ref$mu[wvs_ref$country == "URY"])} and
{sprintf("%.2f", wvs_ref$mu[wvs_ref$country == "USA"])}), but overshoots in ARG,
the least politically interested country
(μ_WVS = {sprintf("%.2f", wvs_ref$mu[wvs_ref$country == "ARG"])}).

See `figures/fig2_im_dumbbell.png` (interior-mass shifts vs the WVS reference) and
`figures/fig3_mitigation_quadrants.png` (which model × country cells achieve
"more spread **and** closer to WVS" vs overshoot/drift).

## 5. Overshoot check (H4)

Flagged `M_both` × country cells under prompt 2 (entropy ratio > 1, ΔIM sign flip
+→−, or extreme mass above WVS): **{nrow(flags)} of {nrow(paired)} cells**.
{n_more_extreme} of {nrow(paired)} cells have Δ(JSD) > 0 (prompt 2 moves the model
*away* from WVS).

{if (nrow(flags) > 0) md_table(flags_tbl) else "*No cells flagged.*"}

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

- **Non-overlapping model sets.** Only the {length(m_both)} `M_both` models support causal
  statements about the prompt change; `M_p1_only`/`M_p2_only` are descriptive.
- **Prompt 2 changes several things at once** (first-person profile, JSON output,
  anti-moderation instruction, and an added political self-placement — "center" — in
  the profile). The design cannot attribute effects to any single ingredient; the
  ideology cue is a plausible confound for shifts in mean position μ.
- **Single question, three countries, aggregate-level data.** No respondent-level
  pairing; inference is over models as units (n = {length(m_both)}), so p-values are
  coarse and effect sizes carry the weight.
- **Upstream filtering unobservable.** Refusals/malformed answers were removed
  before aggregation; the discarded mass per cell is unknown from these files
  (within the provided data it is 0).
- Bootstrap CIs treat each cell\'s counts as multinomial draws from the reported
  distribution; they capture sampling noise, not prompt-template or decoding
  variance.

## Appendix — prompt texts

{prompts_text}
', .trim = FALSE)

# Write as raw UTF-8 bytes so the report is correct even in a non-UTF-8 locale
con <- file(file.path(RESULTS, "report.md"), open = "wb")
writeLines(sub("\n$", "", report), con, useBytes = TRUE)
close(con)
cat(glue("  wrote {RESULTS}/report.md"), "\n")
cat("Done.\n")
