source("../../R/ablation_analysis.R")

sicg_ablation <- list(
  list(phase = 1, group = "Packing", parallel = TRUE, method = "UNPACK", outcome = "comparator", note = "Unpacked bootstrap"),
  list(phase = 1, group = "Packing", parallel = TRUE, method = "PACK", outcome = "reference", note = "Packed bootstrap"),
  list(phase = 2, group = "Packed imputation", parallel = TRUE, method = "PACK_SINGLE", outcome = "baseline", note = "Single fit"),
  list(phase = 2, group = "Packed imputation", parallel = TRUE, method = "DROPOUT", outcome = "comparator", note = "MC-dropout"),
  list(phase = 2, group = "Packed imputation", parallel = TRUE, method = "SWAG", outcome = "comparator", note = "SWAG")
)

print(ablation_table(sicg_ablation), row.names = FALSE)

architecture_cat <- c("hidden_dim", "layers", "batch_size", "scale_layer", "scale_hidden_dim",
                      "scale_lr", "discriminator_steps", "discriminator_dropout", "dropout")
architecture_cont <- c("lr", "weight_decay", "tau")
sicg_tuning <- list(
  unpack = list(cat = architecture_cat, cont = architecture_cont, important = "dropout"),
  pack = list(cat = c(architecture_cat, "pack"), cont = architecture_cont,
              important = c("lr", "discriminator_steps"), batch_step = 100),
  dropout = list(cont = "dropout", important = "dropout"),
  swag = list(cont = "lr", important = "lr")
)
for (profile in names(sicg_tuning)) {
  sicg_tuning[[profile]]$prefix <- file.path("tuning_results", profile)
  duration <- paste0(profile, "_epochs")
  sicg_tuning[[duration]] <- list(prefix = file.path("tuning_results", duration),
                                 cat = "epochs", important = "epochs")
}
tuning_results <- analyze_tuning_set(sicg_tuning)

study <- run_ablation_study("SICG", sicg_ablation, track_bm = FALSE)

res <- summarise_study("SICG", study$combined_file, study$active, ablation = sicg_ablation)
print(as.data.frame(res$summary))
