import optuna
import pandas as pd
import numpy as np
import copy
from pathlib import Path
from optuna.trial import TrialState
from sklearn.model_selection import KFold, train_test_split
import gc
import torch
import os
import contextlib
import sys
from .metric import Loss
from .sicg import SICG


class BivariateTuner:
    def __init__(self, data, base_config, param_grid, data_info, n_splits=1):
        self.base_config = base_config
        self.param_grid = param_grid
        self.data_info = data_info
        self.phase2_vars = data_info.get('phase2_vars', [])
        self.n_splits = n_splits

        self.loss_calc = Loss(data_info)
        cleaned_data = data.replace('nan', np.nan).replace('NaN', np.nan).replace('', np.nan)
        self.data = cleaned_data.dropna().reset_index(drop=True)
        num_vars = self.data_info.get('num_vars', [])
        for c in num_vars:
            if c in self.data.columns:
                try:
                    self.data[c] = pd.to_numeric(self.data[c], errors='raise')
                except (ValueError, TypeError):
                    self.data[c] = pd.factorize(self.data[c])[0]
        if self.n_splits > 1:
            self.kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
            self.splits = list(self.kf.split(self.data))
            self.fold_histories = {i: {'acc': [], 'dist': []} for i in range(self.n_splits - 1)}
        else:
            self.kf = None
            indices = np.arange(len(self.data))
            self.train_idx, self.val_idx = train_test_split(indices, test_size=0.20, random_state=42)
            self.splits = [(self.train_idx, self.val_idx)]
            self.fold_histories = {}

    def enforce_wgan_rules(self, config, p):
        if "pack" in p:
            batch_size = p.get("batch_size", config["train"]["batch_size"])
            batch_size -= batch_size % p["pack"]
            if "batch_size" in p:
                p["batch_size"] = batch_size

            config["train"]["batch_size"] = batch_size
        if "batch_size" in p:
            config["train"]["batch_size"] = p["batch_size"]
        if "scale_hidden_dim" in p:
            base_hidden_dim = p.get("hidden_dim", config["model"]["generator"]["hidden_dim"])
            config["model"]["generator"]["hidden_dim"] = base_hidden_dim * p["scale_hidden_dim"]
        if "scale_layer" in p:
            base_layers = p.get("layers", config["model"]["generator"]["layers"])
            config["model"]["generator"]["layers"] = base_layers * p["scale_layer"]
        if "lr" in p or "scale_lr" in p:
            base_lr = p.get("lr", config["train"].get("Adam", {}).get("lr_d", 0.0002))
            scale_lr = p.get("scale_lr", 1.0)
            lr_g = base_lr / scale_lr
            for optimizer in ["Adam", "SGD"]:
                if optimizer in config["train"]:
                    config["train"][optimizer]["lr_d"] = base_lr
                    config["train"][optimizer]["lr_g"] = lr_g

        return config

    def _smart_update(self, config_node, p):
        for key, value in config_node.items():
            if isinstance(value, dict):
                self._smart_update(value, p)
            elif key in p:
                config_node[key] = p[key]

    def _get_trial_config(self, trial):
        config = copy.deepcopy(self.base_config)
        flat_params = {}

        for param_name, params in self.param_grid.items():
            param_type = params[0]
            if param_type == "cat":
                choices = params[1]
                flat_params[param_name] = trial.suggest_categorical(param_name, choices)
            elif param_type == "int":
                low, high = params[1], params[2]
                flat_params[param_name] = trial.suggest_int(param_name, low, high)
            elif param_type == "float":
                low, high = params[1], params[2]
                flat_params[param_name] = trial.suggest_float(param_name, low, high)
            elif param_type == "log_float":
                low, high = params[1], params[2]
                flat_params[param_name] = trial.suggest_float(param_name, low, high, log=True)
            elif param_type == "int_exp2":
                low_exp, high_exp = params[1], params[2]
                flat_params[param_name] = int(2 ** trial.suggest_int(param_name, low_exp, high_exp))
            elif param_type == "int_step":
                low, high, step_val = params[1], params[2], params[3]
                flat_params[param_name] = trial.suggest_int(param_name, low, high, step=step_val)
            else:
                raise ValueError(f"Unknown parameter type: {param_type} for {param_name}")

        p = flat_params

        self._smart_update(config, p)
        config = self.enforce_wgan_rules(config, p)

        return config, flat_params

    def _update(self, d, target_key, target_val):
        for k, v in d.items():
            if k == target_key:
                d[k] = target_val
                return True
            elif isinstance(v, dict):
                if self._update(v, target_key, target_val):
                    return True
        return False

    def objective(self, trial):
        trial_config, flat_params = self._get_trial_config(trial)

        fold_total_losses = []
        fold_mse_losses = []
        fold_ce_losses = []
        fold_ed_losses = []

        for fold_idx, (train_idx, val_idx) in enumerate(self.splits):
            masked_data = self.data.copy()
            masked_data.loc[val_idx, self.phase2_vars] = np.nan

            model, out_of_memory = None, False
            with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                try:
                    model = SICG(trial_config, self.data_info)
                    model.fit(provided_data=masked_data)
                    imputed_data = model.impute()
                except torch.cuda.OutOfMemoryError:
                    out_of_memory = True

            del model
            gc.collect()
            torch.cuda.empty_cache()

            if out_of_memory:
                optuna.logging.get_logger("optuna").info(
                    f"Trial {trial.number} skipped: the networks do not fit in GPU memory."
                )
                raise optuna.exceptions.TrialPruned()

            true_val_data = self.data.iloc[val_idx]
            m_total, m_mse, m_ce, m_ed = [], [], [], []

            for fake_df in imputed_data:
                fake_val_data = fake_df.iloc[val_idx]
                loss_results = self.loss_calc.calculate_loss(true_val_data, fake_val_data)
                m_total.append(loss_results['total_loss'])
                m_mse.append(loss_results.get('weighted_mse', 0))
                m_ce.append(loss_results.get('weighted_ce', 0))
                m_ed.append(loss_results.get('weighted_ed', 0))

            fold_total_losses.append(m_total)
            fold_mse_losses.append(m_mse)
            fold_ce_losses.append(m_ce)
            fold_ed_losses.append(m_ed)

            current_fold_acc = float(np.mean(m_mse) + np.mean(m_ce))
            current_fold_dist = float(np.mean(m_ed))

            if self.n_splits > 1 and fold_idx < (self.n_splits - 1):
                self.fold_histories[fold_idx]['acc'].append(current_fold_acc)
                self.fold_histories[fold_idx]['dist'].append(current_fold_dist)
                trial.set_user_attr(f'fold_{fold_idx}', [current_fold_acc, current_fold_dist])

                if len(self.fold_histories[fold_idx]['acc']) >= max(10, int(self.n_trials * 0.25)):
                    threshold_acc = np.nanpercentile(self.fold_histories[fold_idx]['acc'], 75)
                    threshold_dist = np.nanpercentile(self.fold_histories[fold_idx]['dist'], 75)

                    if current_fold_acc > threshold_acc and current_fold_dist > threshold_dist:
                        logger = optuna.logging.get_logger("optuna")
                        logger.info(
                            f"Trial {trial.number} pruned at fold {fold_idx}. "
                            f"Both Acc ({current_fold_acc:.4f} > {threshold_acc:.4f}) "
                            f"AND Dist ({current_fold_dist:.4f} > {threshold_dist:.4f}) are in the worst 25%."
                        )
                        raise optuna.exceptions.TrialPruned()

        arr_total = np.array(fold_total_losses)
        arr_mse = np.array(fold_mse_losses)
        arr_ce = np.array(fold_ce_losses)
        arr_ed = np.array(fold_ed_losses)

        avg_data_loss = float(np.mean(arr_total))
        avg_mse = float(np.mean(arr_mse))
        avg_ce = float(np.mean(arr_ce))
        avg_ed = float(np.mean(arr_ed))

        m_specific_totals = np.round(np.mean(arr_total, axis=0), 4).tolist()
        m_specific_eds = np.round(np.mean(arr_ed, axis=0), 4).tolist()

        history_record = {
            'trial_number': trial.number,
            'avg_total_loss': avg_data_loss,
            'avg_mse': avg_mse,
            'avg_ce': avg_ce,
            'avg_ed': avg_ed,
            'm_replicate_total_losses': str(m_specific_totals),
            'm_replicate_eds': str(m_specific_eds),
            **flat_params
        }
        trial.set_user_attr('record', history_record)
        logger = optuna.logging.get_logger("optuna")
        logger.info(
            f"Trial {trial.number} Summary -> "
            f"Loss: {avg_data_loss:.4f} (MSE: {avg_mse:.4f}, CE: {avg_ce:.4f}, ED: {avg_ed:.4f})"
        )
        return avg_mse + avg_ce, avg_ed

    def tune(self, n_trials=50, output_csv='optuna_tuning_results.csv'):
        print(f"Starting Bivariate Tuning for {n_trials} trials...")
        self.n_trials = n_trials
        # Reruns resume from the .db file; delete it to start over.
        study = optuna.create_study(
            study_name='sicg',
            storage=f"sqlite:///{Path(output_csv).with_suffix('.db').as_posix()}",
            load_if_exists=True,
            directions=['minimize', 'minimize'],
        )
        for trial in study.trials:
            for fold_idx, history in self.fold_histories.items():
                if f'fold_{fold_idx}' in trial.user_attrs:
                    acc, dist = trial.user_attrs[f'fold_{fold_idx}']
                    history['acc'].append(acc)
                    history['dist'].append(dist)
        n_done = sum(t.state == TrialState.PRUNED or 'record' in t.user_attrs for t in study.trials)

        if torch.cuda.is_available():
            # Without a cap, Windows spills into system memory instead of raising the OOM that skips a setting.
            free, total = torch.cuda.mem_get_info()
            torch.cuda.set_per_process_memory_fraction(free / total)

        study.optimize(self.objective, n_trials=max(0, n_trials - n_done))
        history_df = pd.DataFrame([t.user_attrs['record'] for t in study.trials if 'record' in t.user_attrs])
        history_df.to_csv(output_csv, index=False)
        print(f"Tuning complete. Results saved to {output_csv}")

        try:
            print("Calculating parameter importance for both losses...")
            # The losses differ in scale, so importances are computed separately and averaged.
            importance_df = pd.DataFrame({
                'importance_data': optuna.importance.get_param_importances(study, target=lambda t: t.values[0]),
                'importance_dist': optuna.importance.get_param_importances(study, target=lambda t: t.values[1]),
            })
            importance_df.insert(0, 'importance', importance_df.mean(axis=1))
            importance_df = importance_df.sort_values('importance', ascending=False)
            importance_csv = output_csv.replace('.csv', '_importance.csv')
            importance_df.to_csv(importance_csv, index_label='parameter')
            print(f"Parameter importance successfully saved to {importance_csv}")
        except Exception as e:
            print(f"[Warning] Could not calculate parameter importance. Error: {e}")
