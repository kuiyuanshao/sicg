import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import OneHotEncoder


EPSILON = 1e-6


class DataTransformer:
    def __init__(self, data_info, config):
        self.data_info = data_info
        self.config = config

        self.df_raw = None
        self.df_transformed = None

        self.mins = {}
        self.num_models = {}
        self.cat_encoders = {}

        self.generated_columns = None
        self.dropped_constant_conditions = ()

    def _identify_constant_conditions(self, df):
        if not self.config['processing'].get('drop_constant_conditions', False):
            return ()
        p1_vars, p2_vars = self.data_info['phase1_vars'], self.data_info['phase2_vars']
        # Training sees validated rows only, so a column like R would shift the output on rows to impute.
        valid = df[p2_vars[0]].notna().to_numpy()
        if valid.all() or not valid.any():
            return ()
        cond_vars = [
            c for c in self.data_info['num_vars'] + self.data_info['cat_vars']
            if c in df.columns and c not in p1_vars and c not in p2_vars
        ]
        constant = (
            df.loc[valid, cond_vars].nunique(dropna=False).eq(1)
            & df.loc[~valid, cond_vars].nunique(dropna=False).eq(1)
        )
        return tuple(constant[constant].index)

    def fit(self, df):
        self.df_raw = df
        self.df_transformed = df.copy()
        self.dropped_constant_conditions = self._identify_constant_conditions(df)

        if self.config['processing']['log']:
            self._fit_apply_log()

        self._fit_zscore()
        self._fit_categorical()

        return self

    def transform(self):
        if self.df_transformed is None:
            raise RuntimeError("You must call fit(df) before calling transform()")

        numeric_part = self._transform_numeric()
        categorical_part = self._transform_categorical()

        combined_data = {**numeric_part, **categorical_part}
        out_df = pd.DataFrame(combined_data, index=self.df_transformed.index)
        self.generated_columns = out_df.columns.tolist()
        return out_df

    def inverse_transform(self, df):
        out_df = df.copy()
        out_df = self._inverse_categorical(out_df)
        out_df = self._inverse_numeric(out_df)

        if self.config['processing']['log']:
            out_df = self._inverse_log(out_df)

        return out_df

    @staticmethod
    def _robust_string(val):
        s = str(val)
        try:
            f = float(s)
            if f.is_integer():
                return str(int(f))
        except (ValueError, TypeError):
            pass
        return s.strip()

    def _fit_apply_log(self):
        p1_vars = self.data_info['phase1_vars']
        p2_vars = self.data_info['phase2_vars']
        processed = set()

        for p1, p2 in zip(p1_vars, p2_vars):
            if p1 in self.data_info['num_vars']:
                vals1 = self.df_transformed[p1].dropna().astype(np.float32)
                vals2 = self.df_transformed[p2].dropna().astype(np.float32)
                combined_min = np.min(np.concatenate([vals1, vals2]))

                shift = abs(combined_min) + 1.0 if combined_min <= 0 else 0.0
                self.mins[p1] = {'shift': shift}
                self.mins[p2] = {'shift': shift}

                self.df_transformed[p1] = np.log1p(vals1 + shift)
                self.df_transformed[p2] = np.log1p(vals2 + shift)
                processed.update([p1, p2])

        for num in self.data_info['num_vars']:
            if num not in processed and num not in self.dropped_constant_conditions:
                vals = self.df_transformed[num].astype(np.float32)
                shift = np.min(vals)
                shift = abs(shift) + 1.0 if shift <= 0 else 0.0
                self.mins[num] = {'shift': shift}
                self.df_transformed[num] = np.log1p(vals + shift)

    def _inverse_log(self, df):
        for col, params in self.mins.items():
            if col in df.columns:
                df[col] = np.expm1(df[col]) - params['shift']
        return df

    def _fit_zscore(self):
        for col in self.data_info['num_vars']:
            if col in self.dropped_constant_conditions:
                continue
            data = pd.to_numeric(self.df_transformed[col], errors='coerce').dropna().values
            self.num_models[col] = {'mean': float(np.mean(data)), 'std': float(np.std(data))}

    def _transform_numeric(self):
        collected = {}
        for col, model in self.num_models.items():
            vals = pd.to_numeric(self.df_transformed[col], errors='coerce').values.astype(np.float32)
            mask = ~np.isnan(vals)
            res_val = np.zeros(vals.shape, dtype=np.float32)
            res_val[mask] = (vals[mask] - model['mean']) / (model['std'] + EPSILON)
            collected[col] = res_val
        return collected

    def _inverse_numeric(self, out_df):
        for col, model in self.num_models.items():
            if col in out_df.columns:
                out_df[col] = out_df[col] * (model['std'] + EPSILON) + model['mean']
        return out_df

    def _fit_categorical(self):
        for col in self.data_info['cat_vars']:
            if col in self.df_transformed.columns and col not in self.dropped_constant_conditions:
                non_null_mask = self.df_transformed[col].notna()
                if non_null_mask.sum() == 0:
                    continue
                normalized_series = self.df_transformed.loc[non_null_mask, col].apply(self._robust_string)
                if self.df_transformed[col].dtype != 'object':
                    self.df_transformed[col] = self.df_transformed[col].astype('object')

                self.df_transformed.loc[non_null_mask, col] = normalized_series
                vals = normalized_series.unique().reshape(-1, 1)
                enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                enc.fit(vals)
                self.cat_encoders[col] = enc

    def _transform_categorical(self):
        collected = {}
        for col, enc in self.cat_encoders.items():
            if col not in self.df_transformed.columns: continue

            series = self.df_transformed[col]
            mask = series.notna().values

            cat_names = [f"{col}_{c}" for c in enc.categories_[0]]

            if mask.sum() > 0:
                raw_vals = series[mask].apply(self._robust_string).values.reshape(-1, 1)
                encoded = enc.transform(raw_vals)

                for i, name in enumerate(cat_names):
                    res = np.zeros(len(series), dtype=np.float32)
                    res[mask] = encoded[:, i]
                    collected[name] = res
            else:
                for name in cat_names:
                    collected[name] = np.zeros(len(series), dtype=np.float32)

        return collected

    def inverse_transform_p2(self, gen_array, p2_cols, phase2_vars):
        col_to_idx = {c: i for i, c in enumerate(p2_cols)}
        use_log = bool(self.config['processing']['log'])
        decoded = {}

        for var in phase2_vars:
            if var in self.cat_encoders:
                enc = self.cat_encoders[var]
                cats = enc.categories_[0]
                present_idxs = []
                present_cats = []
                for cat_val in cats:
                    cname = f"{var}_{cat_val}"
                    idx = col_to_idx.get(cname)
                    if idx is not None:
                        present_idxs.append(idx)
                        present_cats.append(cat_val)
                if not present_idxs:
                    continue
                logits = gen_array[:, present_idxs]
                indices = np.argmax(logits, axis=1)
                raw_dec = np.asarray(present_cats, dtype=object)[indices]
                try:
                    decoded[var] = pd.to_numeric(raw_dec)
                except (ValueError, TypeError):
                    decoded[var] = raw_dec
            elif var in col_to_idx:
                vals = gen_array[:, col_to_idx[var]].astype(np.float64, copy=True)
                if var in self.num_models:
                    model = self.num_models[var]
                    vals = vals * (model['std'] + EPSILON) + model['mean']
                if use_log and var in self.mins:
                    vals = np.expm1(vals) - self.mins[var]['shift']
                decoded[var] = vals

        return decoded

    def _inverse_categorical(self, out_df):
        cols_to_drop = []
        new_cols = {}
        for col, enc in self.cat_encoders.items():
            cat_names = [f"{col}_{c}" for c in enc.categories_[0]]
            present = [c for c in cat_names if c in out_df.columns]
            if not present:
                continue

            logits = out_df[present].values
            indices = np.argmax(logits, axis=1)
            decoded = enc.categories_[0][indices]

            try:
                new_cols[col] = pd.to_numeric(decoded)
            except (ValueError, TypeError):
                new_cols[col] = decoded

            cols_to_drop.extend(present)

        if cols_to_drop:
            out_df = out_df.drop(columns=cols_to_drop, errors='ignore')
        for col, values in new_cols.items():
            out_df[col] = values
        return out_df

    def get_dims(self):
        p1, p2, cond = [], [], []
        p1_b = set(self.data_info['phase1_vars'])
        p2_b = set(self.data_info['phase2_vars'])

        cols = self.generated_columns if self.generated_columns else []
        for col in cols:
            if "_" in col:
                parts = col.split('_')
                base = col
                for i in range(len(parts) - 1, 0, -1):
                    cand = "_".join(parts[:i])
                    if cand in self.data_info['cat_vars']:
                        base = cand
                        break
            else:
                base = col

            if base in p1_b:
                p1.append(col)
            elif base in p2_b:
                p2.append(col)
            else:
                cond.append(col)
        return p1, p2, cond


class ImputationDataset(Dataset):
    def __init__(self, data, p1_cols, p2_cols, cond_cols, weights=None):
        self.data = data
        self.p1_cols = p1_cols
        self.p2_cols = p2_cols
        self.cond_cols = cond_cols

        self.A = torch.FloatTensor(data[p1_cols].to_numpy().copy())
        self.X_raw = data[p2_cols].to_numpy().copy()
        self.M = torch.FloatTensor(1 - np.isnan(self.X_raw))
        self.X = torch.FloatTensor(np.nan_to_num(self.X_raw))
        self.C = torch.FloatTensor(data[cond_cols].to_numpy().copy())

        if weights is not None:
            self.weights = weights / torch.mean(weights)
        else:
            self.weights = torch.ones(len(data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            'A': self.A[idx],
            'X': self.X[idx],
            'M': self.M[idx],
            'C': self.C[idx],
            'W': self.weights[idx]
        }