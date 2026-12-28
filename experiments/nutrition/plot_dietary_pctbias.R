suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
})

if (.Platform$OS.type == "windows") {
  try(grDevices::windowsFonts(Times = grDevices::windowsFont("Times New Roman")), silent = TRUE)
}

args <- commandArgs(trailingOnly = TRUE)
OUT_PDF <- if (length(args) > 0L) args[[1]] else "F:/sicg-tex/figures/dietary_pctbias.pdf"
dir.create(dirname(OUT_PDF), recursive = TRUE, showWarnings = FALSE)

ne <- new.env()
load("F:/sicg/experiments/nutrition/simulations/results/results_COMBINED.RData", envir = ne)
SBP <- ne$combined_resultCoeff_SBP
HTN <- ne$combined_resultCoeff_HTN

fig_methods <- c("CC", "MICE-PMM", "MICE-RF", "MIXGB", "TABCSDI", "GAIN", "RAKING", "SICG")
method_disp <- c(
  CC = "CC", "MICE-PMM" = "MICE-PMM", "MICE-RF" = "MICE-RF", MIXGB = "MIXGB",
  TABCSDI = "TabCSDI", GAIN = "GAIN", RAKING = "RAKING", SICG = "SICG-Boot"
)
mlev <- unname(method_disp[fig_methods])

design_disp <- c(
  SRS = "SRS", NEYMAN_ODS = "Neyman-ODS", NEYMAN_INF = "Neyman-IF",
  RS = "RS", WRS = "WRS", SFS = "SFS", ODS_TAIL = "ODS-Tail"
)
dlev <- unname(design_disp)

design_cols <- c(
  "SRS"        = "#1B4362",
  "Neyman-ODS" = "#4C7FA6",
  "Neyman-IF"  = "#2A7B76",
  "RS"         = "#D69E2E",
  "WRS"        = "#B86B25",
  "SFS"        = "#A64444",
  "ODS-Tail"   = "#6D597A"
)

true_sbp <- 27.4725275
true_htn <- 1.43901944

build_model <- function(cf, model_label, truth_val) {
  M  <- as.character(cf$Method)
  Dg <- toupper(as.character(cf$Design))
  ok <- M %in% fig_methods & Dg %in% names(design_disp)
  est <- suppressWarnings(as.numeric(cf$ln_na_true[ok]))
  data.frame(
    model  = model_label,
    method = unname(method_disp[M[ok]]),
    design = unname(design_disp[Dg[ok]]),
    pcterr = (est - truth_val) / truth_val * 100,
    stringsAsFactors = FALSE
  )
}

L <- bind_rows(
  build_model(SBP, "(a) Gaussian (systolic blood pressure)", true_sbp),
  build_model(HTN, "(b) Logistic (hypertension)", true_htn)
) %>% filter(is.finite(pcterr))

L$method <- factor(L$method, levels = mlev)
L$design <- factor(L$design, levels = dlev)
L$model  <- factor(L$model, levels = c("(a) Gaussian (systolic blood pressure)", "(b) Logistic (hypertension)"))

bstat <- function(x) {
  x <- x[is.finite(x)]
  if (length(x) < 2) rep(NA_real_, 5) else boxplot.stats(x)$stats
}

gd <- L %>%
  group_by(model, method, design) %>%
  summarise(s = list(bstat(pcterr)), .groups = "drop") %>%
  mutate(
    ymin  = pmax(-100, pmin(100, sapply(s, `[`, 1))),
    lower = pmax(-100, pmin(100, sapply(s, `[`, 2))),
    mid   = pmax(-100, pmin(100, sapply(s, `[`, 3))),
    upper = pmax(-100, pmin(100, sapply(s, `[`, 4))),
    ymax  = pmax(-100, pmin(100, sapply(s, `[`, 5)))
  ) %>%
  select(-s) %>%
  filter(!is.na(mid))

band_df <- data.frame(
  model = factor(c("(a) Gaussian (systolic blood pressure)", "(b) Logistic (hypertension)"),
                 levels = c("(a) Gaussian (systolic blood pressure)", "(b) Logistic (hypertension)")),
  xmin = 7.5, xmax = 8.5, ymin = -112, ymax = 112
)

method_labels <- as.expression(lapply(mlev, function(lbl) {
  if (lbl == "SICG-Boot") bquote(bold(.(lbl))) else lbl
}))

p <- ggplot(gd, aes(x = method, colour = design)) +
  geom_rect(
    data = band_df,
    aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
    fill = "#EEF4F8", colour = NA, inherit.aes = FALSE
  ) +
  geom_vline(xintercept = seq(1.5, 7.5, by = 1), colour = "#E5E7EB", linewidth = 0.35) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#374151", linewidth = 0.45) +
  geom_boxplot(
    aes(ymin = ymin, lower = lower, middle = mid, upper = upper, ymax = ymax),
    stat = "identity",
    fill = "white",
    linewidth = 0.48,
    width = 0.72,
    position = position_dodge2(padding = 0.14)
  ) +
  facet_wrap(~ model, ncol = 1) +
  scale_colour_manual(values = design_cols, name = NULL) +
  scale_x_discrete(labels = method_labels, expand = expansion(add = c(0.55, 0.55))) +
  scale_y_continuous(breaks = seq(-100, 100, by = 50), limits = c(-112, 112), expand = c(0, 0)) +
  coord_cartesian(ylim = c(-112, 112), clip = "on") +
  labs(x = NULL, y = "Replicate-level percentage error (%)") +
  guides(colour = guide_legend(nrow = 1, override.aes = list(fill = "white", linewidth = 0.55))) +
  theme_classic(base_size = 11, base_family = "serif") +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(colour = "#E5E7EB", linewidth = 0.35),
    axis.line = element_line(colour = "#374151", linewidth = 0.45),
    axis.ticks = element_line(colour = "#374151", linewidth = 0.4),
    strip.background = element_blank(),
    strip.text = element_text(face = "bold", colour = "#000000", size = 11.2, hjust = 0, margin = margin(t = 6, b = 5)),
    panel.spacing.y = unit(0.9, "lines"),
    axis.text.x = element_text(size = 9.8, colour = "#000000", margin = margin(t = 4)),
    axis.text.y = element_text(size = 9.6, colour = "#000000"),
    axis.title.y = element_text(size = 10.6, colour = "#000000", margin = margin(r = 8)),
    legend.position = "top",
    legend.direction = "horizontal",
    legend.text = element_text(size = 9.6, colour = "#000000", margin = margin(l = 2, r = 10)),
    legend.key.width = unit(1.0, "lines"),
    legend.key.height = unit(0.85, "lines"),
    legend.margin = margin(t = 0, b = 8),
    plot.margin = margin(6, 10, 6, 8)
  )

ggsave(OUT_PDF, p, width = 9.6, height = 5.15, device = grDevices::cairo_pdf)
cat("Written:", OUT_PDF, "\n")
