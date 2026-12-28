import argparse
import copy
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import yaml

_project_root = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
for _import_path in (_project_root, _project_root / "src"):
    if str(_import_path) not in sys.path:
        sys.path.insert(0, str(_import_path))

from sicg.sicg import SICG

DATA_INFO_SRS = {
    "cat_vars": [
        "idx", "usborn", "high_chol", "female",
        "bkg_pr", "bkg_o", "hypertension", "R", "W"
    ],
    "num_vars": [
        "id", "c_age", "c_bmi", "sbp",
        "ln_na_avg", "ln_k_avg", "ln_kcal_avg", "ln_protein_avg",
        "ln_na_true", "ln_k_true", "ln_kcal_true", "ln_protein_true",
    ],
    "phase2_vars": [
        "ln_na_true", "ln_k_true", "ln_kcal_true", "ln_protein_true"
    ],
    "phase1_vars": [
        "ln_na_avg", "ln_k_avg", "ln_kcal_avg", "ln_protein_avg"
    ],
}


def fit_sbp_na_coef(df: pd.DataFrame) -> float:
    na = df["ln_na_true"].to_numpy(dtype=np.float64)
    age = df["c_age"].to_numpy(dtype=np.float64)
    X = np.column_stack([
        np.ones(len(df), dtype=np.float64),
        na,
        age,
        df["c_bmi"].to_numpy(dtype=np.float64),
        df["high_chol"].to_numpy(dtype=np.float64),
        df["usborn"].to_numpy(dtype=np.float64),
        df["female"].to_numpy(dtype=np.float64),
        df["bkg_pr"].to_numpy(dtype=np.float64),
        df["bkg_o"].to_numpy(dtype=np.float64),
        na * age,
    ])
    y = df["sbp"].to_numpy(dtype=np.float64)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[1])


def evaluate_parquet(parquet_path: Path, raw_csv: Path) -> dict:
    imp_all = pd.read_parquet(parquet_path)
    raw = pd.read_csv(raw_csv)
    unval_mask = (raw["R"].to_numpy() == 0)

    sds = []
    betas = []
    for _, grp in imp_all.groupby("imp_id", sort=True):
        grp = grp.reset_index(drop=True)
        sds.append(float(grp.loc[unval_mask, "ln_na_true"].std(ddof=1)))
        betas.append(fit_sbp_na_coef(grp))

    ref_val_sd = float(raw.loc[~unval_mask, "ln_na_true"].std(ddof=1))
    return {
        "mean_imp_sd": float(np.mean(sds)),
        "B_sbp_na": float(np.var(betas, ddof=1)),
        "mean_beta_na": float(np.mean(betas)),
        "ref_val_sd": ref_val_sd,
    }


def main():
    parser = argparse.ArgumentParser(description="Dietary SRS reconstruction-loss experiment (Table S27).")
    parser.add_argument("--n_rep", type=int, default=10)
    parser.add_argument("--condition", type=str, default="all", choices=["all", "mse0", "mse1"])
    parser.add_argument("--summarize_only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ablation_dir = Path(__file__).resolve().parent
    config_path = ablation_dir / "bm_configs" / "config_bootstrap.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    out_root = ablation_dir / "simulations" / "NUTRI_RECON"
    out_root.mkdir(parents=True, exist_ok=True)
    srs_dir = _project_root / "experiments" / "nutrition" / "data" / "Sample" / "SRS"
    csv_files = sorted(srs_dir.glob("*.csv"))[: args.n_rep]
    if len(csv_files) < args.n_rep:
        raise FileNotFoundError(f"Expected at least {args.n_rep} SRS CSVs in {srs_dir}, found {len(csv_files)}")

    all_conditions = [("mse0", 0.0), ("mse1", 1.0)]
    run_conditions = all_conditions if args.condition == "all" else [c for c in all_conditions if c[0] == args.condition]

    if not args.summarize_only:
        for label, alpha in run_conditions:
            cond_dir = out_root / label
            cond_dir.mkdir(parents=True, exist_ok=True)
            cfg = copy.deepcopy(base_config)
            cfg["train"]["loss"]["loss_mse"] = float(alpha)

            for idx, csv_path in enumerate(csv_files, 1):
                digit = csv_path.stem
                pq_path = cond_dir / f"{digit}.parquet"

                if not pq_path.exists() or args.overwrite:
                    seed = 202600 + int(digit)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                    print(f"[{label}] ({idx}/{len(csv_files)}) rep {digit} (loss_mse={alpha}) -> {pq_path}", flush=True)
                    mod = SICG(cfg, DATA_INFO_SRS)
                    mod.fit(str(csv_path))
                    tmp = pq_path.with_suffix(".parquet.tmp")
                    mod.impute(save_path=str(tmp))
                    tmp.replace(pq_path)
                else:
                    print(f"[{label}] ({idx}/{len(csv_files)}) rep {digit} exists -> {pq_path}", flush=True)

    if args.condition != "all" and not args.summarize_only:
        return

    rows = []
    for label, alpha in all_conditions:
        cond_dir = out_root / label
        for csv_path in csv_files:
            digit = csv_path.stem
            pq_path = cond_dir / f"{digit}.parquet"
            if not pq_path.exists():
                raise FileNotFoundError(f"Missing parquet for summary: {pq_path}")
            metrics = evaluate_parquet(pq_path, csv_path)
            metrics.update({"condition": label, "loss_mse": alpha, "replicate": digit})
            rows.append(metrics)

    res_df = pd.DataFrame(rows)
    res_csv = ablation_dir / "simulations" / "results_SICG_RECON_NUTRI.csv"
    res_df.to_csv(res_csv, index=False)

    summary = (
        res_df.groupby(["condition", "loss_mse"], as_index=False)
        .agg(
            n_rep=("replicate", "count"),
            mean_imp_sd=("mean_imp_sd", "mean"),
            mean_B_sbp_na=("B_sbp_na", "mean"),
            median_B_sbp_na=("B_sbp_na", "median"),
            mean_beta_na=("mean_beta_na", "mean"),
            ref_val_sd=("ref_val_sd", "mean"),
        )
    )
    sum_csv = ablation_dir / "simulations" / "results_SICG_RECON_NUTRI_SUMMARY.csv"
    summary.to_csv(sum_csv, index=False)

    print("\n=== Reconstruction-Loss Summary (10 dietary SRS replicates, m=5) ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    sd0 = float(summary.loc[summary["condition"] == "mse0", "mean_imp_sd"].iloc[0])
    sd1 = float(summary.loc[summary["condition"] == "mse1", "mean_imp_sd"].iloc[0])
    b0 = float(summary.loc[summary["condition"] == "mse0", "mean_B_sbp_na"].iloc[0])
    b1 = float(summary.loc[summary["condition"] == "mse1", "mean_B_sbp_na"].iloc[0])
    mb0 = float(summary.loc[summary["condition"] == "mse0", "median_B_sbp_na"].iloc[0])
    mb1 = float(summary.loc[summary["condition"] == "mse1", "median_B_sbp_na"].iloc[0])
    print(f"SD change: {sd0:.4f} -> {sd1:.4f} ({(sd1 - sd0) / sd0 * 100:+.1f}%)", flush=True)
    print(f"Mean B change: {b0:.5f} -> {b1:.5f} ({(b1 - b0) / b0 * 100:+.1f}%)", flush=True)
    print(f"Median B change: {mb0:.5f} -> {mb1:.5f} ({(mb1 - mb0) / mb0 * 100:+.1f}%)", flush=True)


if __name__ == "__main__":
    main()
