import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, config, p1_dim, p2_dim, cond_cols_dim):
        super(Generator, self).__init__()
        self.config = config
        self.noise_dim = config['model']['generator']['noise_dim']
        self.backbone_input_dim = self.noise_dim + p1_dim + cond_cols_dim

        hidden_dim = config['model']['generator']['hidden_dim']
        num_layers = config['model']['generator']['layers']
        dropout_p = config['model']['generator']['dropout']

        self.dropout = nn.Dropout(dropout_p / 2)
        self.blocks = nn.ModuleList()

        current_input_dim = self.backbone_input_dim
        for _ in range(num_layers):
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(current_input_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_p)
                )
            )
            current_input_dim += hidden_dim
        self.output_layer = nn.Linear(current_input_dim, p2_dim)

    def forward_obs(self, z, obs):
        conds = self.dropout(obs)
        x = torch.cat([z, conds], dim=1)
        for block in self.blocks:
            out = block(x)
            x = torch.cat([x, out], dim=1)
        return self.output_layer(x)

    def forward(self, z, p1, cond):
        return self.forward_obs(z, torch.cat([p1, cond], dim=1))


class Discriminator(nn.Module):
    def __init__(self, config, p1_dim, p2_dim, cond_cols_dim):
        super(Discriminator, self).__init__()
        self.config = config
        self.input_dim = p1_dim + p2_dim + cond_cols_dim
        self.pack = config['model']['discriminator']['pack']
        hidden_dim = config['model']['discriminator']['hidden_dim']
        num_layers = config['model']['discriminator']['layers']
        self.dropout_p = float(config['model']['discriminator'].get('discriminator_dropout', 0.0))
        layers = []
        self.pack_dim = self.pack * self.input_dim
        current_dim = self.pack_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(self.dropout_p))
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, 1))
        self.seq_head = nn.Sequential(*layers)

    def forward(self, input):
        return self.seq_head(input.view(-1, self.pack_dim))


class BatchedGenerator(nn.Module):
    def __init__(self, models):
        super().__init__()
        ref = models[0]
        self.M = len(models)
        self.noise_dim = int(ref.noise_dim)
        self.input_dropout_p = float(ref.dropout.p)
        self.num_layers = len(ref.blocks)
        self.hidden_dropout_ps = [float(blk[3].p) for blk in ref.blocks]

        def stack_w(fn):
            return nn.Parameter(
                torch.stack([fn(m).weight.detach().T.contiguous() for m in models], dim=0)
            )

        def stack_b(fn):
            return nn.Parameter(
                torch.stack([fn(m).bias.detach().unsqueeze(0).contiguous() for m in models], dim=0)
            )

        self.lin_w = nn.ParameterList([
            stack_w(lambda m, l=l: m.blocks[l][0]) for l in range(self.num_layers)
        ])
        self.lin_b = nn.ParameterList([
            stack_b(lambda m, l=l: m.blocks[l][0]) for l in range(self.num_layers)
        ])
        self.bn_w = nn.ParameterList([
            nn.Parameter(
                torch.stack([m.blocks[l][1].weight.detach().unsqueeze(0).contiguous() for m in models], dim=0)
            )
            for l in range(self.num_layers)
        ])
        self.bn_b = nn.ParameterList([
            nn.Parameter(
                torch.stack([m.blocks[l][1].bias.detach().unsqueeze(0).contiguous() for m in models], dim=0)
            )
            for l in range(self.num_layers)
        ])

        for l in range(self.num_layers):
            self.register_buffer(
                f"bn_rm_{l}",
                torch.stack([m.blocks[l][1].running_mean.detach().clone() for m in models], dim=0),
            )
            self.register_buffer(
                f"bn_rv_{l}",
                torch.stack([m.blocks[l][1].running_var.detach().clone() for m in models], dim=0),
            )

        self.out_w = stack_w(lambda m: m.output_layer)
        self.out_b = stack_b(lambda m: m.output_layer)

    def forward_obs(self, z, obs):
        training = self.training
        conds = F.dropout(obs, p=self.input_dropout_p, training=True) if (training and self.input_dropout_p > 0.0) else obs
        x = torch.cat([z, conds], dim=-1)

        for l in range(self.num_layers):
            h = torch.bmm(x, self.lin_w[l]) + self.lin_b[l]
            bn_rm = getattr(self, f"bn_rm_{l}")
            bn_rv = getattr(self, f"bn_rv_{l}")
            if training:
                mean = h.mean(dim=1, keepdim=True)
                var = h.var(dim=1, unbiased=False, keepdim=True)
                with torch.no_grad():
                    bf = float(h.shape[1])
                    # nn.BatchNorm1d tracks the unbiased variance but normalises with the biased one.
                    var_unb = var * (bf / max(bf - 1.0, 1.0))
                    bn_rm.lerp_(mean.squeeze(1), 0.1)
                    bn_rv.lerp_(var_unb.squeeze(1), 0.1)
                h = (h - mean) * torch.rsqrt(var + 1e-5) * self.bn_w[l] + self.bn_b[l]
            else:
                h = (h - bn_rm.unsqueeze(1)) * torch.rsqrt(bn_rv.unsqueeze(1) + 1e-5) * self.bn_w[l] + self.bn_b[l]
            h = F.relu(h)
            drop_p = self.hidden_dropout_ps[l]
            if training and drop_p > 0.0:
                h = F.dropout(h, p=drop_p, training=True)
            x = torch.cat([x, h], dim=-1)

        return torch.bmm(x, self.out_w) + self.out_b

    def forward(self, z, p1, cond):
        return self.forward_obs(z, torch.cat([p1, cond], dim=-1))

    @torch.no_grad()
    def unpack_to(self, models, num_batches_tracked: int = 0):
        for i, m in enumerate(models):
            for l in range(self.num_layers):
                blk = m.blocks[l]
                blk[0].weight.copy_(self.lin_w[l][i].T)
                blk[0].bias.copy_(self.lin_b[l][i].squeeze(0))
                bn = blk[1]
                bn.weight.copy_(self.bn_w[l][i].squeeze(0))
                bn.bias.copy_(self.bn_b[l][i].squeeze(0))
                bn.running_mean.copy_(getattr(self, f"bn_rm_{l}")[i])
                bn.running_var.copy_(getattr(self, f"bn_rv_{l}")[i])
                if num_batches_tracked > 0:
                    bn.num_batches_tracked.fill_(int(num_batches_tracked))
            m.output_layer.weight.copy_(self.out_w[i].T)
            m.output_layer.bias.copy_(self.out_b[i].squeeze(0))


class BatchedDiscriminator(nn.Module):
    def __init__(self, models):
        super().__init__()
        ref = models[0]
        self.M = len(models)
        self.input_dim = int(ref.input_dim)
        self.pack = int(ref.pack)
        self.pack_dim = int(ref.pack_dim)
        self.dropout_p = ref.dropout_p

        linear_indices = [
            idx for idx, mod in enumerate(ref.seq_head) if isinstance(mod, nn.Linear)
        ]
        hidden_indices = linear_indices[:-1]
        out_index = linear_indices[-1]
        self.num_layers = len(hidden_indices)

        def stack_w(idx):
            return nn.Parameter(
                torch.stack([m.seq_head[idx].weight.detach().T.contiguous() for m in models], dim=0)
            )

        def stack_b(idx):
            return nn.Parameter(
                torch.stack([m.seq_head[idx].bias.detach().unsqueeze(0).contiguous() for m in models], dim=0)
            )

        self.lin_w = nn.ParameterList([stack_w(idx) for idx in hidden_indices])
        self.lin_b = nn.ParameterList([stack_b(idx) for idx in hidden_indices])
        self.out_w = stack_w(out_index)
        self.out_b = stack_b(out_index)

    def forward(self, input):
        x = input.reshape(self.M, -1, self.pack_dim)
        for l in range(self.num_layers):
            x = F.leaky_relu(torch.bmm(x, self.lin_w[l]) + self.lin_b[l], negative_slope=0.2)
            x = F.dropout(x, p=self.dropout_p, training=self.training)
        return torch.bmm(x, self.out_w) + self.out_b
