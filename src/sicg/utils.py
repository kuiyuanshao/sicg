import torch
import torch.nn.functional as F


def gumbel_activation(x, layout, tau, hard):
    if len(layout) == 1 and layout[0][2] == 0:
        return x.clamp(min=-5.0, max=5.0)

    prefix = x.shape[:-1]
    out_parts = []
    for start, end, card in layout:
        chunk = x[..., start:end]
        if card == 0:
            out_parts.append(chunk.clamp(min=-5.0, max=5.0))
        else:
            w = end - start
            n_vars = w // card
            chunk_view = chunk.reshape(*prefix, n_vars, card)
            act = F.gumbel_softmax(chunk_view, tau=tau, hard=hard, dim=-1)
            out_parts.append(act.reshape(*prefix, w))

    return out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=-1)


def gradient_penalty(discriminator, real, fake, lambda_gp):
    device = real.device
    dtype = real.dtype
    pack = int(getattr(discriminator, 'pack', 1))

    if real.ndim == 3:
        m_cnt, b_sz, feat_dim = real.shape
        if pack == 1:
            alpha = torch.rand((m_cnt, b_sz, 1), device=device, dtype=dtype)
        else:
            alpha = torch.rand((m_cnt, b_sz // pack, 1, 1), device=device, dtype=dtype)
            alpha = alpha.expand(-1, -1, pack, feat_dim).reshape(m_cnt, b_sz, feat_dim)
        interpolates = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
        disc_interpolates = discriminator(interpolates)
        gradients = torch.autograd.grad(
            outputs=disc_interpolates.sum(),
            inputs=interpolates,
            create_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.reshape(m_cnt, -1, pack * feat_dim)
        gp = ((gradients.norm(2, dim=-1) - 1.0) ** 2).mean(dim=-1).sum()
        return lambda_gp * gp

    b_sz, feat_dim = real.shape
    if pack == 1:
        alpha = torch.rand((b_sz, 1), device=device, dtype=dtype)
    else:
        alpha = torch.rand((b_sz // pack, 1, 1), device=device, dtype=dtype)
        alpha = alpha.expand(-1, pack, feat_dim).reshape(b_sz, feat_dim)

    interpolates = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    disc_interpolates = discriminator(interpolates)

    gradients = torch.autograd.grad(
        outputs=disc_interpolates.sum(),
        inputs=interpolates,
        create_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.reshape(-1, pack * feat_dim)
    gp = ((gradients.norm(2, dim=-1) - 1.0) ** 2).mean()
    return lambda_gp * gp


def recon_loss(fake, real, layout, alpha=1.0):
    if alpha <= 0:
        return fake.new_zeros(())

    if fake.ndim == 3:
        m_cnt = fake.shape[0]
        mse_sum = fake.new_zeros((m_cnt,))
        n_num_elements = 0
        for start, end, card in layout:
            if card == 0:
                diff = fake[:, :, start:end] - real[:, :, start:end]
                mse_sum = mse_sum + diff.pow(2).sum(dim=(1, 2))
                n_num_elements += diff.shape[1] * diff.shape[2]
        if n_num_elements > 0:
            return alpha * (mse_sum / n_num_elements).sum()
        return fake.new_zeros(())

    mse_sum = fake.new_zeros(())
    n_num_elements = 0
    for start, end, card in layout:
        if card == 0:
            diff = fake[:, start:end] - real[:, start:end]
            mse_sum = mse_sum + diff.pow(2).sum()
            n_num_elements += diff.numel()
    if n_num_elements > 0:
        return alpha * (mse_sum / n_num_elements)
    return fake.new_zeros(())
