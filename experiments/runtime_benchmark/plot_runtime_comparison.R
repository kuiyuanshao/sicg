suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(grid)
})

script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
BENCH_DIR <- dirname(normalizePath(sub("^--file=", "", script_arg[[1]]), winslash = "/"))
args <- commandArgs(trailingOnly = TRUE)
OUT_PDF <- if (length(args) > 0L) args[[1]] else file.path(BENCH_DIR, "runtime_comparison.pdf")
OUT_PNG <- file.path(BENCH_DIR, "runtime_comparison_preview.png")

sicg_df <- read.csv(file.path(BENCH_DIR, "runtime_cpu_cuda_results.csv"), stringsAsFactors = FALSE)
dl_df   <- read.csv(file.path(BENCH_DIR, "runtime_dl_comparators_results.csv"), stringsAsFactors = FALSE)
r_df    <- read.csv(file.path(BENCH_DIR, "runtime_r_comparators_results.csv"), stringsAsFactors = FALSE)

setting_labels <- c(
  nutrition = "bold('(a) Dietary (' * italic('N') * ' = 10,000, ' * italic('d') * ' = 21)')",
  vccc      = "bold('(b) VCCC (' * italic('N') * ' = 1,518, ' * italic('d') * ' = 38)')",
  survival  = "bold('(c) Survival (' * italic('N') * ' = 20,000, ' * italic('d') * ' = 119)')"
)
setting_levels <- unname(setting_labels)

method_levels <- rev(c(
  "MICE-PMM", "MICE-RF", "MIXGB", "TabCSDI", "GAIN (m = 1)",
  "SICG-Boot"
))

get_val <- function(df, cond, col) {
  sub <- df[cond, , drop = FALSE]
  if (nrow(sub) == 0) return(NA_real_)
  as.numeric(sub[[col]][1])
}

fmt_sec <- function(x) {
  ifelse(
    !is.finite(x), "",
    ifelse(x < 10, sprintf("%.1f s", x),
    ifelse(x >= 1000, paste0(formatC(round(x), format = "d", big.mark = ","), " s"),
           sprintf("%.0f s", x)))
  )
}

rows <- list()
for (s in c("nutrition", "vccc", "survival")) {
  sl <- setting_labels[[s]]
  add_pair <- function(m_disp, base_s, acc_s, acc_type, base_note = "", acc_note = "") {
    rows[[length(rows) + 1]] <<- data.frame(
      setting = sl, method = m_disp, slot = "top",
      bar_type = "Baseline CPU", sec = base_s, note = base_note,
      stringsAsFactors = FALSE
    )
    rows[[length(rows) + 1]] <<- data.frame(
      setting = sl, method = m_disp, slot = "bot",
      bar_type = acc_type, sec = acc_s, note = acc_note,
      stringsAsFactors = FALSE
    )
  }

  add_pair(
    "MICE-PMM",
    get_val(r_df, r_df$setting == s & r_df$method == "mice_pmm" & r_df$mode == "cpu_1core" & r_df$status == "ok", "compute_s"),
    get_val(r_df, r_df$setting == s & r_df$method == "mice_pmm" & r_df$mode == "cpu_8core" & r_df$status == "ok", "compute_s"),
    "8-core cross-chain"
  )
  add_pair(
    "MICE-RF",
    get_val(r_df, r_df$setting == s & r_df$method == "mice_rf" & r_df$mode == "cpu_8t_official" & r_df$status == "ok", "compute_s"),
    get_val(r_df, r_df$setting == s & r_df$method == "mice_rf" & r_df$mode == "cpu_8core_chains" & r_df$status == "ok", "compute_s"),
    "8-core cross-chain"
  )
  add_pair(
    "MIXGB",
    get_val(r_df, r_df$setting == s & r_df$method == "mixgb_xgb172" & r_df$mode == "cpu_8t" & r_df$status == "ok", "compute_s"),
    get_val(r_df, r_df$setting == s & r_df$method == "mixgb_xgb172" & r_df$mode == "cuda" & r_df$status == "ok", "compute_s"),
    "CUDA GPU"
  )
  if (s == "survival") {
    add_pair("TabCSDI", NA_real_, NA_real_, "CUDA GPU", base_note = "Omitted", acc_note = "")
  } else {
    tb_cpu  <- get_val(dl_df, dl_df$setting == s & dl_df$method == "tabcsdi" & dl_df$device == "cpu", "total_s")
    tb_cuda <- get_val(dl_df, dl_df$setting == s & dl_df$method == "tabcsdi" & dl_df$device == "cuda", "total_s")
    add_pair("TabCSDI", tb_cpu, tb_cuda, "CUDA GPU",
             base_note = if (is.na(tb_cpu)) "CPU not timed" else "", acc_note = "")
  }
  add_pair(
    "GAIN (m = 1)",
    get_val(dl_df, dl_df$setting == s & dl_df$method == "gain" & dl_df$device == "cpu", "total_s"),
    get_val(dl_df, dl_df$setting == s & dl_df$method == "gain" & dl_df$device == "cuda", "total_s"),
    "CUDA GPU"
  )
  sicg_cpu <- get_val(sicg_df, sicg_df$setting == s & sicg_df$method == "bootstrap" & sicg_df$device == "cpu", "total_s")
  sicg_gpu <- get_val(sicg_df, sicg_df$setting == s & sicg_df$method == "bootstrap" & sicg_df$device == "cuda", "total_s")
  add_pair("SICG-Boot", sicg_cpu, sicg_gpu, "CUDA GPU",
           base_note = if (is.finite(sicg_cpu)) "" else "CPU not timed",
           acc_note = if (is.finite(sicg_gpu)) "" else "CUDA not timed")
}

bar_levels <- c(
  "Baseline CPU",
  "CUDA GPU",
  "8-core cross-chain"
)

bar_pal <- c(
  "Baseline CPU"       = "#98A6B8",
  "CUDA GPU"           = "#2A7B76",
  "8-core cross-chain" = "#B87333"
)

df <- bind_rows(rows) %>%
  mutate(
    setting  = factor(setting, levels = setting_levels),
    method   = factor(method, levels = method_levels),
    bar_type = factor(bar_type, levels = bar_levels),
    y_base   = as.numeric(method),
    y_center = ifelse(slot == "top", y_base + 0.175, y_base - 0.175),
    ymin     = y_center - 0.155,
    ymax     = y_center + 0.155,
    sec_lab  = fmt_sec(sec),
    lab_x    = ifelse(is.finite(sec), sec * 1.18, NA_real_),
    lab_face = ifelse(method == "SICG-Boot" & slot == "bot", "bold", "plain"),
    lab_col  = ifelse(method == "SICG-Boot" & slot == "bot", "#1D5E59", "#111827")
  )

bars_df <- df %>% filter(is.finite(sec))
notes_df <- df %>% filter(nzchar(note)) %>%
  mutate(
    note_y = ifelse(note %in% c("Omitted", "Not timed"), y_base, y_center),
    note_x = 1.4
  )

band_df <- data.frame(
  setting = factor(setting_levels, levels = setting_levels),
  ymin = 0.50, ymax = 1.50
)

div_y <- seq(1.5, 5.5, by = 1)

ref_labs <- data.frame(
  setting = factor(setting_levels[1], levels = setting_levels),
  x = c(60, 3600),
  lab = c("1 min", "1 h")
)

method_labels <- as.expression(lapply(method_levels, function(label) {
  if (label == "SICG-Boot") bquote(bold(.(label))) else label
}))

p <- ggplot() +
  geom_rect(
    data = band_df,
    aes(xmin = 1, xmax = 110000, ymin = ymin, ymax = ymax),
    fill = "#EEF4F8", colour = NA
  ) +
  geom_hline(yintercept = div_y, colour = "#ECEFF3", linewidth = 0.3) +
  geom_vline(xintercept = c(60, 3600), linetype = "dotted", colour = "#9CA3AF", linewidth = 0.4) +
  geom_text(
    data = ref_labs, aes(x = x, y = 6.60, label = lab),
    family = "serif", fontface = "italic", size = 2.65, colour = "#6B7280",
    hjust = -0.10, vjust = 1
  ) +
  geom_rect(
    data = bars_df,
    aes(xmin = 1, xmax = sec, ymin = ymin, ymax = ymax, fill = bar_type),
    colour = NA
  ) +
  geom_text(
    data = bars_df,
    aes(x = lab_x, y = y_center, label = sec_lab, fontface = lab_face, colour = I(lab_col)),
    hjust = 0, family = "serif", size = 2.60
  ) +
  geom_text(
    data = notes_df,
    aes(x = note_x, y = note_y, label = note),
    hjust = 0, family = "serif", fontface = "italic", size = 2.60, colour = "#6B7280"
  ) +
  scale_fill_manual(name = NULL, values = bar_pal, drop = FALSE) +
  facet_wrap(~ setting, nrow = 1, labeller = label_parsed) +
  scale_x_log10(
    limits = c(1, 110000),
    breaks = c(1, 10, 100, 1000, 10000),
    labels = c("1", "10", "100", "1,000", "10,000"),
    expand = expansion(mult = c(0, 0.01))
  ) +
  scale_y_continuous(
    breaks = seq_along(method_levels),
    labels = method_labels,
    limits = c(0.45, 6.68),
    expand = expansion(mult = c(0, 0))
  ) +
  labs(
    x = expression("Wall-clock runtime per replicate in seconds (" * log[10] * " scale)"),
    y = NULL
  ) +
  theme_classic(base_size = 10.5, base_family = "serif") +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    panel.grid.major.x = element_line(colour = "#E5E7EB", linewidth = 0.35),
    axis.line = element_line(colour = "#374151", linewidth = 0.45),
    axis.ticks = element_line(colour = "#374151", linewidth = 0.4),
    panel.spacing.x = unit(1.15, "lines"),
    strip.background = element_blank(),
    strip.text = element_text(colour = "#000000", size = 10.0, hjust = 0, margin = margin(t = 2, b = 6)),
    axis.text.y = element_text(size = 9.4, colour = "#000000"),
    axis.text.x = element_text(size = 9.0, colour = "#000000", margin = margin(t = 4)),
    axis.title.x = element_text(size = 10.0, colour = "#000000", margin = margin(t = 6)),
    legend.position = "top",
    legend.direction = "horizontal",
    legend.text = element_text(size = 9.5, colour = "#000000", margin = margin(l = 3, r = 14)),
    legend.key.width = unit(1.15, "lines"),
    legend.key.height = unit(0.68, "lines"),
    legend.margin = margin(t = 0, b = 6),
    plot.margin = margin(4, 8, 4, 6)
  )

ggsave(OUT_PDF, p, width = 9.6, height = 4.15, device = grDevices::cairo_pdf)
ggsave(OUT_PNG, p, width = 9.6, height = 4.15, dpi = 220)

cat("Rendered grouped horizontal bar runtime figure:", OUT_PDF, "and", OUT_PNG, "\n")
