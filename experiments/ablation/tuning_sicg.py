import argparse
import optuna
import pandas as pd
import sys
import os
import yaml

from pathlib import Path as _ProjectPath
import sys as _project_sys
_project_root = next(p for p in _ProjectPath(__file__).resolve().parents if (p / "pyproject.toml").is_file())
for _import_path in (_project_root, _project_root / "src"):
    if str(_import_path) not in _project_sys.path:
        _project_sys.path.insert(0, str(_import_path))
from optuna.trial import TrialState
from sicg.tuner import BivariateTuner

data_info = {
    "cat_vars": [
        "SEX", "RACE", "SMOKE", "EXER", "ALC", "INSURANCE", "REGION",
        "URBAN", "INCOME", "MARRIAGE", "HYPERTENSION", "EVENT",
        "rs10811661", "rs17584499", "rs7754840", "rs7756992", "rs9465871",
        "rs11708067", "rs17036101", "rs358806", "rs4402960", "rs4607103",
        "rs1111875", "rs4506565", "rs5015480", "rs5219", "rs9300039",
        "rs10811661_STAR", "rs7756992_STAR", "rs11708067_STAR", "rs17036101_STAR",
        "rs17584499_STAR", "rs1111875_STAR", "rs4402960_STAR", "rs4607103_STAR",
        "rs7754840_STAR", "rs9300039_STAR", "rs5015480_STAR", "rs9465871_STAR",
        "rs4506565_STAR", "rs5219_STAR", "rs358806_STAR",
        "SMOKE_STAR", "INCOME_STAR", "ALC_STAR", "EXER_STAR",
        "R",
        "W"
    ],
    "num_vars": [
        "ID", "AGE", "EDU", "HEIGHT", "BMI", "MED_Count",
        "Creatinine", "Urea", "Potassium", "Sodium", "Chloride",
        "Bicarbonate", "Calcium", "Magnesium", "Phosphate", "Triglyceride",
        "HDL", "LDL", "Hb", "HCT", "RBC", "WBC", "Platelet", "MCV", "RDW",
        "Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils", "Basophils",
        "Na_INTAKE", "K_INTAKE", "KCAL_INTAKE", "PROTEIN_INTAKE", "AST",
        "ALT", "ALP", "GGT", "Bilirubin", "Albumin", "Globulin", "Protein",
        "Glucose", "F_Glucose", "HbA1c", "Insulin", "Ferritin", "SBP",
        "Temperature", "HR", "SpO2", "WEIGHT", "eGFR", "T_I", "C",
        "HbA1c_STAR", "Creatinine_STAR", "eGFR_STAR", "WEIGHT_STAR",
        "BMI_STAR", "EDU_STAR", "Glucose_STAR", "F_Glucose_STAR", "Insulin_STAR",
        "Na_INTAKE_STAR", "K_INTAKE_STAR", "KCAL_INTAKE_STAR", "PROTEIN_INTAKE_STAR",
    ],
    "phase2_vars": [
        "rs10811661", "rs7756992", "rs11708067",
        "rs17036101", "rs17584499", "rs1111875",
        "rs4402960", "rs4607103", "rs7754840",
        "rs9300039", "rs5015480", "rs9465871",
        "rs4506565", "rs5219", "rs358806",
        "HbA1c", "Creatinine", "eGFR", "WEIGHT", "BMI",
        "SMOKE", "INCOME", "ALC", "EXER", "EDU",
        "Glucose", "F_Glucose", "Insulin", "Na_INTAKE", "K_INTAKE",
        "KCAL_INTAKE", "PROTEIN_INTAKE",
    ],
    "phase1_vars": [
        "rs10811661_STAR", "rs7756992_STAR", "rs11708067_STAR",
        "rs17036101_STAR", "rs17584499_STAR", "rs1111875_STAR",
        "rs4402960_STAR", "rs4607103_STAR", "rs7754840_STAR",
        "rs9300039_STAR", "rs5015480_STAR", "rs9465871_STAR",
        "rs4506565_STAR", "rs5219_STAR", "rs358806_STAR",
        "HbA1c_STAR", "Creatinine_STAR", "eGFR_STAR", "WEIGHT_STAR", "BMI_STAR",
        "SMOKE_STAR", "INCOME_STAR", "ALC_STAR", "EXER_STAR", "EDU_STAR",
        "Glucose_STAR", "F_Glucose_STAR", "Insulin_STAR", "Na_INTAKE_STAR", "K_INTAKE_STAR",
        "KCAL_INTAKE_STAR", "PROTEIN_INTAKE_STAR"
    ]
}

SEARCH_SPACE = {
    "lr": ("log_float", 1e-4, 5e-3),
    "hidden_dim": ("int_exp2", 6, 10),
    "layers": ("int", 1, 4),
    "weight_decay": ("log_float", 1e-6, 1e-3),
    "dropout": ("cat", [0.0, 0.25, 0.5]),
    "batch_size": ("int_step", 100, 500, 100),
    "scale_layer": ("int", 1, 2),
    "scale_hidden_dim": ("int", 1, 2),
    "scale_lr": ("int", 1, 3),
    "tau": ("float", 0.1, 0.5),
    "discriminator_steps": ("int", 1, 5),
    "discriminator_dropout": ("cat", [0.0, 0.25, 0.5]),
}

EPOCHS = {"epochs": ("cat", [2500, 5000, 10000, 15000, 20000])}
# Ten random draws could miss a length; 10000 is last because the tenth setting may stop early.
EPOCHS_ORDER = [2500, 5000, 10000, 15000, 20000, 2500, 5000, 15000, 20000, 10000]
SWAG_EPOCHS_ORDER = [5000, 10000, 15000, 20000, 5000, 10000, 15000, 20000, 20000, 10000]

CONFIG_PROFILES = {
    "unpack": {
        "yaml_file": "./tuning_configs/base_config_unpack.yaml",
        "output_csv": "./tuning_results/unpack_tuning_results.csv",
        "tuning_grid": SEARCH_SPACE,
    },
    "pack": {
        "yaml_file": "./tuning_configs/base_config_pack.yaml",
        "output_csv": "./tuning_results/pack_tuning_results.csv",
        "tuning_grid": {**SEARCH_SPACE, "pack": ("int", 2, 10)},
    },
    # Run the *_epochs profiles only after the first-round values are in result_configs.
    "unpack_epochs": {
        "yaml_file": "./result_configs/config_unpack.yaml",
        "output_csv": "./tuning_results/unpack_epochs_tuning_results.csv",
        "tuning_grid": EPOCHS,
        "order": {"epochs": EPOCHS_ORDER},
        "sample": {"m": 5, "mi_approx": "BOOTSTRAP"},
    },
    "pack_epochs": {
        "yaml_file": "./result_configs/config_pack.yaml",
        "output_csv": "./tuning_results/pack_epochs_tuning_results.csv",
        "tuning_grid": EPOCHS,
        "order": {"epochs": EPOCHS_ORDER},
        "sample": {"m": 5, "mi_approx": "BOOTSTRAP"},
    },
    "dropout": {
        "yaml_file": "./result_configs/config_dropout.yaml",
        "output_csv": "./tuning_results/dropout_tuning_results.csv",
        "tuning_grid": {
            "dropout": ("float", 0.1, 0.5),
        }
    },
    "dropout_epochs": {
        "yaml_file": "./result_configs/config_dropout.yaml",
        "output_csv": "./tuning_results/dropout_epochs_tuning_results.csv",
        "tuning_grid": EPOCHS,
        "order": {"epochs": EPOCHS_ORDER},
    },
    "swag": {
        "yaml_file": "./result_configs/config_swag.yaml",
        "output_csv": "./tuning_results/swag_tuning_results.csv",
        "tuning_grid": {
            "lr": ("log_float", 1e-3, 1e-2),
        }
    },
    "swag_epochs": {
        "yaml_file": "./result_configs/config_swag.yaml",
        "output_csv": "./tuning_results/swag_epochs_tuning_results.csv",
        "tuning_grid": {
            # SWAG needs at least 5000 epochs to collect its 50 snapshots.
            "epochs": ("cat", [5000, 10000, 15000, 20000]),
        },
        "order": {"epochs": SWAG_EPOCHS_ORDER},
    },
}

def queue_settings(output_csv, name, values):
    study = optuna.create_study(
        study_name="sicg",
        storage=f"sqlite:///{_ProjectPath(output_csv).with_suffix('.db').as_posix()}",
        load_if_exists=True,
        directions=["minimize", "minimize"],
    )
    left = list(values)
    for trial in study.trials:
        value = trial.params.get(name, trial.system_attrs.get("fixed_params", {}).get(name))
        if value in left and (trial.state in (TrialState.WAITING, TrialState.PRUNED) or "record" in trial.user_attrs):
            left.remove(value)
    for value in left:
        study.enqueue_trial({name: value})

def main():
    parser = argparse.ArgumentParser(description="Run tuner with selected configuration profile.")
    parser.add_argument(
        "--profile",
        type=str,
        default="unpack",
        choices=list(CONFIG_PROFILES.keys()),
        help="Choose the tuning profile to run."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="../survival/data/SampleE/SRS/0001.csv",
        help="Survival SampleE/SRS replicate used for tuning."
    )
    args = parser.parse_args()

    selected = CONFIG_PROFILES[args.profile]
    yaml_file = selected["yaml_file"]
    tuning_grid = selected["tuning_grid"]
    output_csv = selected["output_csv"]

    num_params = len(tuning_grid)
    total_trials = max(10, 7 * num_params)
    print(f"[Task] Starting Tuning using profile: {args.profile}")
    with open(yaml_file, "r") as f:
        base_config = yaml.safe_load(f)
    base_config["sample"].update(selected.get("sample", {}))

    df = pd.read_csv(args.data).loc[:, lambda d: ~d.columns.str.contains('^Unnamed')]
    tuner = BivariateTuner(df, base_config, tuning_grid, data_info, n_splits=3)
    for name, values in selected.get("order", {}).items():
        queue_settings(output_csv, name, values)
    tuner.tune(n_trials=total_trials, output_csv=output_csv)

if __name__ == "__main__":
    main()
