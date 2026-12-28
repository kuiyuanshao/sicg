import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import randbits

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from tqdm import tqdm

warnings.filterwarnings("ignore", message=".*Attempting to run cuBLAS.*")
warnings.filterwarnings("ignore", message=".*'pin_memory' argument is set as true but not supported on MPS.*")

from .data_transformer import DataTransformer
from .networks import BatchedDiscriminator, BatchedGenerator, Discriminator, Generator
from .swag import SWAG
from .utils import gradient_penalty, gumbel_activation, recon_loss


def _detect_cgroup_cpus():
    v2 = Path("/sys/fs/cgroup/cpu.max")
    if v2.is_file():
        try:
            parts = v2.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                q, p = int(parts[0]), int(parts[1])
                if q > 0 and p > 0:
                    return max(1, q // p)
        except (OSError, ValueError):
            pass
    q_f = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    p_f = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q_f.is_file() and p_f.is_file():
        try:
            q = int(q_f.read_text(encoding="utf-8").strip())
            p = int(p_f.read_text(encoding="utf-8").strip())
            if q > 0 and p > 0:
                return max(1, q // p)
        except (OSError, ValueError):
            pass
    return None


def resolve_cpu_workers(m: int, n_jobs=None, reserve: int = 2) -> int:
    host_logical = os.cpu_count() or 1
    try:
        import psutil
        host_physical = psutil.cpu_count(logical=False) or torch.get_num_threads()
    except ImportError:
        host_physical = min(host_logical, max(1, torch.get_num_threads()))

    external_caps = []
    if hasattr(os, "sched_getaffinity"):
        try:
            aff = len(os.sched_getaffinity(0))
            if 0 < aff < host_logical:
                external_caps.append(aff)
        except OSError:
            pass
    cg = _detect_cgroup_cpus()
    if cg is not None:
        external_caps.append(cg)
    for var in ("SLURM_CPUS_PER_TASK", "PBS_NP", "NSLOTS", "LSB_DJOB_NUMPROC", "NCPUS"):
        val = os.environ.get(var, "").strip()
        if val.isdigit() and int(val) > 0:
            external_caps.append(int(val))

    constrained = len(external_caps) > 0
    avail = min([host_physical, *external_caps]) if constrained else host_physical

    if n_jobs is None:
        env_jobs = os.environ.get("SICG_NUM_WORKERS", "").strip()
        if env_jobs:
            try:
                n_jobs = int(env_jobs)
            except ValueError:
                n_jobs = None

    if n_jobs is not None:
        target = int(n_jobs) if int(n_jobs) > 0 else (avail + 1 + int(n_jobs))
    else:
        target = avail if constrained else (avail - int(reserve))

    return max(1, min(int(m), int(target)))


def _build_step_batches(pool: torch.Tensor, n_batches: int, bs: int, device: torch.device) -> torch.Tensor:
    # Matches DataLoader(shuffle=True, drop_last=True): no replacement within an epoch.
    if pool.ndim == 1:
        n_val = int(pool.shape[0])
        bpe = max(1, n_val // bs)
        usable = bpe * bs
        n_ep = (n_batches + bpe - 1) // bpe
        scores = torch.rand((n_ep, n_val), device=device)
        perms = scores.argsort(dim=-1)[:, :usable].reshape(-1)[: n_batches * bs]
        return pool[perms].reshape(n_batches, bs).contiguous()

    m_cnt, n_val = int(pool.shape[0]), int(pool.shape[1])
    bpe = max(1, n_val // bs)
    usable = bpe * bs
    n_ep = (n_batches + bpe - 1) // bpe
    scores = torch.rand((m_cnt, n_ep, n_val), device=device)
    perms = scores.argsort(dim=-1)[:, :, :usable].reshape(m_cnt, -1)[:, : n_batches * bs]
    gathered = torch.gather(pool, 1, perms)
    return gathered.reshape(m_cnt, n_batches, bs).permute(1, 0, 2).contiguous()


def _make_adam(params, lr, betas, weight_decay, device_type):
    if device_type == "cuda":
        try:
            return optim.Adam(params, lr=lr, betas=betas, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return optim.Adam(params, lr=lr, betas=betas, weight_decay=weight_decay)


def _cpu_bootstrap_worker(payload):
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = torch.device("cpu")
    config = payload["config"]
    p1_dim = int(payload["p1_dim"])
    p2_dim = int(payload["p2_dim"])
    cond_dim = int(payload["cond_dim"])
    layout = payload["layout"]

    O_p2 = torch.from_numpy(payload["O_p2"])
    X_p2 = torch.from_numpy(payload["X_p2"])

    cfg = config["train"]
    total_steps = int(cfg["epochs"])
    loss_cfg = cfg["loss"]
    d_steps = int(loss_cfg["discriminator_steps"])
    lambda_gp = float(loss_cfg["lambda_gp"])
    alpha_mse = float(loss_cfg["loss_mse"])
    tau = float(loss_cfg["tau"])
    noise_dim = int(config["model"]["generator"]["noise_dim"])

    tc = cfg["Adam"]
    lr_g = float(tc["lr_g"])
    lr_d = float(tc["lr_d"])
    betas_g = tuple(tc["betas_g"])
    betas_d = tuple(tc["betas_d"])
    wd = float(tc["weight_decay"])

    n_val = int(X_p2.shape[0])
    pack = int(config["model"]["discriminator"]["pack"])
    bs = min(int(cfg["batch_size"]), n_val)
    if pack > 1 and bs >= pack:
        bs -= bs % pack

    batches_per_step = d_steps + 1
    total_batches = total_steps * batches_per_step

    results = []
    for slot, local_boot_idx, seed in payload["tasks"]:
        torch.manual_seed(int(seed))
        t_idx = torch.from_numpy(local_boot_idx).long()
        all_batches = _build_step_batches(t_idx, total_batches, bs, device)

        G = Generator(config, p1_dim, p2_dim, cond_dim)
        D = Discriminator(config, p1_dim, p2_dim, cond_dim)
        opt_G = optim.Adam(G.parameters(), lr=lr_g, betas=betas_g, weight_decay=wd)
        opt_D = optim.Adam(D.parameters(), lr=lr_d, betas=betas_d, weight_decay=wd)
        d_params = tuple(D.parameters())

        G.train()
        D.train()

        b_cursor = 0
        for _ in range(total_steps):
            for p in d_params:
                p.requires_grad_(True)
            for _ in range(d_steps):
                idx = all_batches[b_cursor]
                b_cursor += 1
                O = O_p2[idx]
                X = X_p2[idx]

                opt_D.zero_grad(set_to_none=True)
                with torch.no_grad():
                    z = torch.randn((bs, noise_dim), device=device)
                    fake_raw = G.forward_obs(z, O)
                    fake_act = gumbel_activation(fake_raw, layout, tau, hard=False)
                    fake_d = torch.cat([fake_act, O], dim=1)
                true_d = torch.cat([X, O], dim=1)
                d_fake, d_real = D(torch.cat([fake_d, true_d], dim=0)).chunk(2, dim=0)
                d_loss = d_fake.mean() - d_real.mean()
                if lambda_gp > 0.0:
                    d_loss = d_loss + gradient_penalty(D, true_d, fake_d, lambda_gp)
                d_loss.backward()
                opt_D.step()

            for p in d_params:
                p.requires_grad_(False)
            idx_g = all_batches[b_cursor]
            b_cursor += 1
            O_g = O_p2[idx_g]
            X_g = X_p2[idx_g]

            opt_G.zero_grad(set_to_none=True)
            z_gen = torch.randn((bs, noise_dim), device=device)
            fake_p2 = G.forward_obs(z_gen, O_g)
            fake_act = gumbel_activation(fake_p2, layout, tau, hard=False)
            g_loss = -D(torch.cat([fake_act, O_g], dim=1)).mean()
            if alpha_mse > 0.0:
                g_loss = g_loss + recon_loss(fake_p2, X_g, layout=layout, alpha=alpha_mse)
            g_loss.backward()
            opt_G.step()

        results.append((int(slot), {k: v.detach().cpu() for k, v in G.state_dict().items()}))
    return results


class SICG:
    def __init__(self, config, data_info, device=None, n_jobs=None):
        self.config = config
        self.data_info = data_info
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        train_cfg = self.config.get('train', {})
        self.n_jobs = n_jobs if n_jobs is not None else train_cfg.get('n_jobs', None)
        self.cpu_reserve = int(train_cfg.get('cpu_reserve', 2))

        print(f"Active Device: {self.device}")
        self.generators = []
        self.swag_model = None

    def fit(self, file_path=None, provided_data=None):
        if provided_data is None:
            print(f"Loading data from {file_path}...")
            self.df_raw = pd.read_csv(file_path).reset_index(drop=True)
            self.df_raw = self.df_raw.loc[:, ~self.df_raw.columns.str.contains('^Unnamed')]
        else:
            self.df_raw = provided_data
        self.df_raw.columns = self.df_raw.columns.str.strip()

        p2_check_col = self.data_info['phase2_vars'][0]
        self.p2_indices = np.flatnonzero(self.df_raw[p2_check_col].notna().to_numpy()).tolist()
        print(f"Phase 2 Training Samples: {len(self.p2_indices)}")

        for c in self.data_info.get('num_vars', []):
            if c in self.df_raw.columns:
                try:
                    self.df_raw[c] = pd.to_numeric(self.df_raw[c], errors='raise')
                except (ValueError, TypeError):
                    self.df_raw[c] = pd.factorize(self.df_raw[c])[0]

        self.transformer = DataTransformer(self.data_info, self.config)
        self.transformer.fit(self.df_raw)
        if self.transformer.dropped_constant_conditions:
            print(f"Dropped constant conditions: {', '.join(self.transformer.dropped_constant_conditions)}")
        self.df_processed = self.transformer.transform()

        p1_raw, p2_raw, cond_raw = self.transformer.get_dims()
        self.p2_cols, self.layout = self._analyze_layout(p2_raw, self.data_info)
        self.p1_cols, _ = self._analyze_layout(p1_raw, self.data_info)
        self.cond_cols, _ = self._analyze_layout(cond_raw, self.data_info)

        all_final_cols = self.p1_cols + self.p2_cols + self.cond_cols
        missing = [c for c in all_final_cols if c not in self.df_processed.columns]
        if missing:
            print(f"Warning: Columns missing after transform: {missing[:5]}...")
            for c in missing:
                self.df_processed[c] = 0.0

        self.df_processed = self.df_processed[all_final_cols]

        n_total = len(self.df_processed)
        p1_arr = (
            self.df_processed[self.p1_cols].to_numpy(dtype=np.float32, copy=True)
            if self.p1_cols
            else np.empty((n_total, 0), dtype=np.float32)
        )
        cond_arr = (
            self.df_processed[self.cond_cols].to_numpy(dtype=np.float32, copy=True)
            if self.cond_cols
            else np.empty((n_total, 0), dtype=np.float32)
        )
        self.O_full_np = np.ascontiguousarray(np.concatenate([p1_arr, cond_arr], axis=1))
        self.O_p2_np = np.ascontiguousarray(self.O_full_np[self.p2_indices])
        x_p2_raw = self.df_processed.iloc[self.p2_indices][self.p2_cols].to_numpy(dtype=np.float32, copy=True)
        self.X_p2_np = np.ascontiguousarray(np.nan_to_num(x_p2_raw))

        self.O_p2 = torch.from_numpy(self.O_p2_np).to(self.device)
        self.X_p2 = torch.from_numpy(self.X_p2_np).to(self.device)

        self._train_loop()
        return self

    def _effective_batch_size(self, n_val: int) -> int:
        pack = int(self.config['model']['discriminator']['pack'])
        bs = min(int(self.config['train']['batch_size']), n_val)
        if pack > 1 and bs >= pack:
            bs -= bs % pack
        return bs

    def _train_loop(self):
        self.generators = []
        self.swag_model = None

        mi_approx = self.config['sample']['mi_approx']
        num_models = int(self.config['sample']['m']) if mi_approx == 'BOOTSTRAP' else 1

        if mi_approx == 'BOOTSTRAP' and num_models > 1:
            if self.device.type == 'cuda':
                print(f"\nTraining {num_models} Bootstrap Models (batched on {self.device})...")
                self._train_bootstrap_batched(num_models)
            elif self.device.type == 'cpu':
                n_workers = resolve_cpu_workers(
                    num_models, n_jobs=self.n_jobs, reserve=self.cpu_reserve
                )
                if n_workers >= 2:
                    dist = [len(c) for c in np.array_split(np.arange(num_models), n_workers)]
                    print(
                        f"\nTraining {num_models} Bootstrap Models on CPU "
                        f"({n_workers} workers, split={dist})...",
                        flush=True,
                    )
                    self._train_bootstrap_cpu_mp(num_models, n_workers)
                else:
                    print(f"\nTraining {num_models} Bootstrap Models (batched on {self.device})...")
                    self._train_bootstrap_batched(num_models)
            else:
                print(f"\nTraining {num_models} Bootstrap Models (batched on {self.device})...")
                self._train_bootstrap_batched(num_models)
        else:
            for k in range(num_models):
                self._train_single_model(model_idx=k, num_models=num_models, is_bootstrap=(mi_approx == 'BOOTSTRAP'))

    def _train_single_model(self, model_idx=0, num_models=1, is_bootstrap=False):
        cfg = self.config['train']
        total_steps = int(cfg['epochs'])
        mi_approx = self.config['sample']['mi_approx']
        loss_cfg = cfg['loss']
        d_steps = int(loss_cfg['discriminator_steps'])
        lambda_gp = float(loss_cfg['lambda_gp'])
        alpha_mse = float(loss_cfg['loss_mse'])
        tau = float(loss_cfg['tau'])
        noise_dim = int(self.config['model']['generator']['noise_dim'])

        print(f"\nTraining Model {model_idx + 1}/{num_models} ({mi_approx})")
        n_val = int(self.X_p2.shape[0])
        bs = self._effective_batch_size(n_val)
        if is_bootstrap:
            idx_np = np.random.choice(n_val, size=n_val, replace=True)
            pool = torch.from_numpy(idx_np).long().to(self.device)
        else:
            pool = torch.arange(n_val, dtype=torch.long, device=self.device)

        G, D = self._init_model_pair()
        opt_G, opt_D = self._init_optimizers(G, D)
        d_params = tuple(D.parameters())

        current_swag = None
        if mi_approx == 'SWAG':
            current_swag = SWAG(G, max_num_models=50, var_clamp=1e-30).to(self.device)
            swag_start = int(total_steps * 0.5)
            scheduler_G = optim.lr_scheduler.CosineAnnealingLR(
                opt_G, T_max=swag_start, eta_min=cfg['SGD']['lr_g'] * 0.25
            )
            scheduler_D = optim.lr_scheduler.CosineAnnealingLR(
                opt_D, T_max=swag_start, eta_min=cfg['SGD']['lr_d'] * 0.25
            )

        G.train()
        D.train()

        batches_per_step = d_steps + 1
        all_batches = _build_step_batches(pool, total_steps * batches_per_step, bs, self.device)
        show_pbar = sys.stderr.isatty()
        log_interval = max(1, min(100, total_steps // 10)) if show_pbar else 0
        pbar = tqdm(range(1, total_steps + 1), desc=f"Model {model_idx + 1}", colour='black', disable=not show_pbar)

        b_cursor = 0
        for step in pbar:
            for p in d_params:
                p.requires_grad_(True)
            for _ in range(d_steps):
                idx = all_batches[b_cursor]
                b_cursor += 1
                O = self.O_p2[idx]
                X = self.X_p2[idx]

                opt_D.zero_grad(set_to_none=True)
                with torch.no_grad():
                    z = torch.randn((bs, noise_dim), device=self.device)
                    fake_raw = G.forward_obs(z, O)
                    fake_act = gumbel_activation(fake_raw, self.layout, tau, hard=False)
                    fake_d = torch.cat([fake_act, O], dim=1)
                true_d = torch.cat([X, O], dim=1)
                d_fake, d_real = D(torch.cat([fake_d, true_d], dim=0)).chunk(2, dim=0)
                d_loss = d_fake.mean() - d_real.mean()
                if lambda_gp > 0.0:
                    d_loss = d_loss + gradient_penalty(D, true_d, fake_d, lambda_gp)
                d_loss.backward()
                opt_D.step()

            for p in d_params:
                p.requires_grad_(False)
            idx_g = all_batches[b_cursor]
            b_cursor += 1
            O_g = self.O_p2[idx_g]
            X_g = self.X_p2[idx_g]

            opt_G.zero_grad(set_to_none=True)
            z_gen = torch.randn((bs, noise_dim), device=self.device)
            fake_p2 = G.forward_obs(z_gen, O_g)
            fake_act = gumbel_activation(fake_p2, self.layout, tau, hard=False)
            g_adv = -D(torch.cat([fake_act, O_g], dim=1)).mean()
            if alpha_mse > 0.0:
                loss_recon = recon_loss(fake_p2, X_g, layout=self.layout, alpha=alpha_mse)
                g_loss = g_adv + loss_recon
            else:
                loss_recon = None
                g_loss = g_adv

            g_loss.backward()
            if mi_approx == 'SWAG':
                torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt_G.step()

            if log_interval and (step % log_interval == 0 or step == total_steps):
                pbar.set_postfix({
                    'D_Loss': f"{d_loss.item():.4f}",
                    'G_Adv': f"{g_adv.item():.4f}",
                    'Recon': f"{(loss_recon.item() if loss_recon is not None else 0.0):.4f}",
                })

            if mi_approx == 'SWAG':
                if step < swag_start:
                    scheduler_G.step()
                    scheduler_D.step()
                elif (step - swag_start) % 50 == 0:
                    current_swag.collect_model(G)

        for p in d_params:
            p.requires_grad_(True)
        if mi_approx == 'SWAG':
            self.swag_model = current_swag
        self.generators.append(G)

    def _train_bootstrap_batched(self, num_models: int):
        cfg = self.config['train']
        total_steps = int(cfg['epochs'])
        loss_cfg = cfg['loss']
        d_steps = int(loss_cfg['discriminator_steps'])
        lambda_gp = float(loss_cfg['lambda_gp'])
        alpha_mse = float(loss_cfg['loss_mse'])
        tau = float(loss_cfg['tau'])
        noise_dim = int(self.config['model']['generator']['noise_dim'])

        n_val = int(self.X_p2.shape[0])
        bs = self._effective_batch_size(n_val)
        M = int(num_models)

        p1_dim, p2_dim, cond_dim = len(self.p1_cols), len(self.p2_cols), len(self.cond_cols)
        G_list = [Generator(self.config, p1_dim, p2_dim, cond_dim).to(self.device) for _ in range(M)]
        D_list = [Discriminator(self.config, p1_dim, p2_dim, cond_dim).to(self.device) for _ in range(M)]

        batched_G = BatchedGenerator(G_list).to(self.device)
        batched_D = BatchedDiscriminator(D_list).to(self.device)
        batched_G.train()
        batched_D.train()

        tc = cfg['Adam']
        opt_G = _make_adam(
            batched_G.parameters(),
            lr=float(tc['lr_g']),
            betas=tuple(tc['betas_g']),
            weight_decay=float(tc['weight_decay']),
            device_type=self.device.type,
        )
        opt_D = _make_adam(
            batched_D.parameters(),
            lr=float(tc['lr_d']),
            betas=tuple(tc['betas_d']),
            weight_decay=float(tc['weight_decay']),
            device_type=self.device.type,
        )
        d_params = tuple(batched_D.parameters())

        boot_idx_np = np.stack(
            [np.random.choice(n_val, size=n_val, replace=True) for _ in range(M)],
            axis=0,
        )
        t_idx_pool = torch.from_numpy(boot_idx_np).long().to(self.device)

        batches_per_step = d_steps + 1
        chunk_steps = 500
        done_steps = 0
        while done_steps < total_steps:
            cur_steps = min(chunk_steps, total_steps - done_steps)
            chunk_batches = _build_step_batches(
                t_idx_pool, cur_steps * batches_per_step, bs, self.device
            )
            b_cursor = 0
            for _ in range(cur_steps):
                for p in d_params:
                    p.requires_grad_(True)
                for _ in range(d_steps):
                    idx = chunk_batches[b_cursor]
                    b_cursor += 1
                    flat_idx = idx.reshape(-1)
                    O = self.O_p2[flat_idx].reshape(M, bs, -1)
                    X = self.X_p2[flat_idx].reshape(M, bs, -1)

                    opt_D.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        z = torch.randn((M, bs, noise_dim), device=self.device)
                        fake_raw = batched_G.forward_obs(z, O)
                        fake_act = gumbel_activation(fake_raw, self.layout, tau, hard=False)
                        fake_d = torch.cat([fake_act, O], dim=-1)
                    true_d = torch.cat([X, O], dim=-1)
                    d_fake, d_real = batched_D(torch.cat([fake_d, true_d], dim=1)).chunk(2, dim=1)
                    d_loss = (d_fake.mean(dim=(1, 2)) - d_real.mean(dim=(1, 2))).sum()
                    if lambda_gp > 0.0:
                        d_loss = d_loss + gradient_penalty(batched_D, true_d, fake_d, lambda_gp)
                    d_loss.backward()
                    opt_D.step()

                for p in d_params:
                    p.requires_grad_(False)
                idx_g = chunk_batches[b_cursor]
                b_cursor += 1
                flat_g = idx_g.reshape(-1)
                O_g = self.O_p2[flat_g].reshape(M, bs, -1)
                X_g = self.X_p2[flat_g].reshape(M, bs, -1)

                opt_G.zero_grad(set_to_none=True)
                z_gen = torch.randn((M, bs, noise_dim), device=self.device)
                fake_p2 = batched_G.forward_obs(z_gen, O_g)
                fake_act = gumbel_activation(fake_p2, self.layout, tau, hard=False)
                g_loss = -batched_D(torch.cat([fake_act, O_g], dim=-1)).mean(dim=(1, 2)).sum()
                if alpha_mse > 0.0:
                    g_loss = g_loss + recon_loss(fake_p2, X_g, layout=self.layout, alpha=alpha_mse)
                g_loss.backward()
                opt_G.step()

            done_steps += cur_steps

        batched_G.unpack_to(G_list, num_batches_tracked=total_steps * batches_per_step)
        self.generators.extend(G_list)

    def _train_bootstrap_cpu_mp(self, num_models: int, n_workers: int):
        M = int(num_models)
        n_val = int(self.X_p2_np.shape[0])

        base_payload = {
            "config": self.config,
            "p1_dim": len(self.p1_cols),
            "p2_dim": len(self.p2_cols),
            "cond_dim": len(self.cond_cols),
            "layout": list(self.layout),
            "O_p2": self.O_p2_np,
            "X_p2": self.X_p2_np,
        }

        seed_children = np.random.SeedSequence(randbits(128)).spawn(M)
        slot_seeds = [int(child.generate_state(1, dtype=np.uint64)[0] & 0x7FFFFFFF) for child in seed_children]
        all_tasks = [
            (slot, np.random.choice(n_val, size=n_val, replace=True), slot_seeds[slot])
            for slot in range(M)
        ]
        chunks = [c.tolist() for c in np.array_split(np.arange(M), n_workers) if len(c) > 0]
        worker_payloads = [
            {**base_payload, "tasks": [all_tasks[idx] for idx in chunk]}
            for chunk in chunks
        ]

        try:
            with ProcessPoolExecutor(max_workers=len(worker_payloads)) as ex:
                parts = list(ex.map(_cpu_bootstrap_worker, worker_payloads))
        except (RuntimeError, PermissionError, OSError) as exc:
            print(f"CPU multiprocessing unavailable ({exc}); falling back to batched CPU training.")
            self._train_bootstrap_batched(M)
            return

        state_by_slot = {}
        for part in parts:
            for slot, sd in part:
                state_by_slot[slot] = sd

        p1_dim, p2_dim, cond_dim = len(self.p1_cols), len(self.p2_cols), len(self.cond_cols)
        models = []
        for slot in range(M):
            g_net = Generator(self.config, p1_dim, p2_dim, cond_dim).to(self.device)
            g_net.load_state_dict(state_by_slot[slot])
            models.append(g_net)
        self.generators.extend(models)

    def _draw_swag_generator(self):
        G = self.swag_model.sample(scale=0.5, cov=True)
        # SWAG samples weights only, so recompute BatchNorm statistics; momentum=None gives a plain average.
        for mod in G.modules():
            if isinstance(mod, torch.nn.BatchNorm1d):
                mod.reset_running_stats()
                mod.momentum = None
        G.train()
        with torch.no_grad():
            z = torch.randn((self.O_p2.shape[0], G.noise_dim), device=self.device)
            G.forward_obs(z, self.O_p2)
        G.eval()
        return G

    def _fill_missing_df(self, gen_array, miss_labels, imp_id: int):
        decoded_p2 = self.transformer.inverse_transform_p2(
            gen_array, self.p2_cols, self.data_info['phase2_vars']
        )
        df_f = self.df_raw.copy()
        for c, vals in decoded_p2.items():
            if c not in df_f.columns:
                continue
            col_series = pd.Series(vals, index=miss_labels)
            try:
                col_series = col_series.astype(df_f[c].dtype)
            except (ValueError, TypeError):
                pass
            df_f.loc[miss_labels, c] = df_f.loc[miss_labels, c].fillna(col_series)
        df_f['imp_id'] = imp_id
        return df_f

    def impute(self, m=None, save_path=None):
        m = int(m) if m is not None else int(self.config['sample'].get('m', 5))
        print(f"Generating {m} Imputations...", flush=True)
        all_imputed_dfs = []
        mi_approx = self.config['sample']['mi_approx']
        noise_dim = int(self.config['model']['generator']['noise_dim'])
        tau = float(self.config['train']['loss']['tau'])

        p2_present = [c for c in self.data_info['phase2_vars'] if c in self.df_raw.columns]
        miss_mask = (
            self.df_raw[p2_present].isna().any(axis=1).to_numpy()
            if p2_present
            else np.zeros(len(self.df_raw), dtype=bool)
        )
        miss_rows = np.flatnonzero(miss_mask)
        miss_labels = self.df_raw.index[miss_rows]
        n_miss = len(miss_rows)

        if n_miss == 0:
            for i in range(m):
                df_f = self.df_raw.copy()
                df_f['imp_id'] = i + 1
                all_imputed_dfs.append(df_f)
        else:
            O_miss = torch.from_numpy(np.ascontiguousarray(self.O_full_np[miss_rows])).to(self.device)
            default_eval_bs = 4096 if self.device.type == 'cuda' else 2048
            eval_bs = int(self.config['sample'].get('eval_batch_size', default_eval_bs))

            if mi_approx == 'BOOTSTRAP' and len(self.generators) >= m and m > 1:
                batched_G = BatchedGenerator(self.generators[:m]).to(self.device)
                batched_G.eval()
                chunk_bs = min(eval_bs, 2048 if self.device.type == 'cuda' else 512)
                chunks = []
                with torch.no_grad():
                    for start in range(0, n_miss, chunk_bs):
                        end = min(start + chunk_bs, n_miss)
                        bsz = end - start
                        O_b = O_miss[start:end].unsqueeze(0).expand(m, bsz, -1)
                        z = torch.randn((m, bsz, noise_dim), device=self.device)
                        fake_raw = batched_G.forward_obs(z, O_b)
                        fake_act = gumbel_activation(fake_raw, self.layout, tau, hard=True)
                        chunks.append(fake_act.cpu().numpy())
                full_gen_all = np.concatenate(chunks, axis=1)
                for i in range(m):
                    all_imputed_dfs.append(self._fill_missing_df(full_gen_all[i], miss_labels, i + 1))
            else:
                show_pbar = sys.stderr.isatty()
                pbar = tqdm(total=m, desc="Imputation Rounds", colour='black', disable=not show_pbar)
                for i in range(m):
                    if mi_approx == 'BOOTSTRAP':
                        curr = self.generators[i]
                        curr.eval()
                    elif mi_approx == 'SWAG' and self.swag_model:
                        curr = self._draw_swag_generator()
                    elif mi_approx == 'DROPOUT':
                        curr = self.generators[0]
                        curr.eval()
                        for mod in curr.modules():
                            if isinstance(mod, torch.nn.Dropout):
                                mod.train()
                    else:
                        curr = self.generators[0]
                        curr.eval()

                    imputed_chunks = []
                    with torch.no_grad():
                        for start in range(0, n_miss, eval_bs):
                            end = min(start + eval_bs, n_miss)
                            O_b = O_miss[start:end]
                            z = torch.randn((end - start, noise_dim), device=self.device)
                            fake_raw = curr.forward_obs(z, O_b)
                            fake_act = gumbel_activation(fake_raw, self.layout, tau, hard=True)
                            imputed_chunks.append(fake_act.cpu().numpy())

                    full_gen = np.concatenate(imputed_chunks, axis=0)
                    all_imputed_dfs.append(self._fill_missing_df(full_gen, miss_labels, i + 1))
                    pbar.update(1)
                pbar.close()

        if save_path:
            final_df = pd.concat(all_imputed_dfs, ignore_index=True)
            final_df.to_parquet(save_path, index=False)
            print(f"Saved stacked imputations to: {save_path}")
        return all_imputed_dfs

    def _init_model_pair(self):
        G = Generator(self.config, len(self.p1_cols), len(self.p2_cols), len(self.cond_cols)).to(self.device)
        D = Discriminator(self.config, len(self.p1_cols), len(self.p2_cols), len(self.cond_cols)).to(self.device)
        return G, D

    def _init_optimizers(self, G, D):
        tc = self.config['train']['SGD'] if self.config['sample']['mi_approx'] == "SWAG" else self.config['train']['Adam']
        if self.config['sample']['mi_approx'] == 'SWAG':
            opt_G = optim.SGD(G.parameters(), lr=tc['lr_g'], momentum=tc['momentum_g'], weight_decay=tc['weight_decay'])
            opt_D = optim.SGD(D.parameters(), lr=tc['lr_d'], momentum=tc['momentum_d'], weight_decay=tc['weight_decay'])
            return opt_G, opt_D
        opt_G = _make_adam(
            G.parameters(), lr=tc['lr_g'], betas=tuple(tc['betas_g']),
            weight_decay=tc['weight_decay'], device_type=self.device.type,
        )
        opt_D = _make_adam(
            D.parameters(), lr=tc['lr_d'], betas=tuple(tc['betas_d']),
            weight_decay=tc['weight_decay'], device_type=self.device.type,
        )
        return opt_G, opt_D

    def _analyze_layout(self, cols_to_process, data_info):
        var_groups = {}
        remaining = []

        for col in cols_to_process:
            potential_bases = [b for b in data_info['cat_vars'] if col.startswith(f"{b}_")]
            if potential_bases:
                var_groups.setdefault(max(potential_bases, key=len), []).append(col)
            else:
                remaining.append(col)

        sorted_cols = list(remaining)
        # Cardinality 0 marks the numeric block.
        layout = [(0, len(remaining), 0)] if remaining else []
        curr = len(remaining)

        by_card = {}
        for base_key in sorted(var_groups.keys()):
            cols = sorted(var_groups[base_key])
            by_card.setdefault(len(cols), []).append(cols)

        for card in sorted(by_card.keys()):
            group_start = curr
            for cols in by_card[card]:
                sorted_cols.extend(cols)
                curr += card
            layout.append((group_start, curr, card))

        return sorted_cols, layout
