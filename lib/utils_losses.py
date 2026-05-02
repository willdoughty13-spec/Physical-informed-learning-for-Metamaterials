import torch


def _full_stress(u, v, x_all, y_all, nu_batch):
    nu_batch = nu_batch.view(-1, 1)
    g_batch = 1.0 / (2.0 * (1.0 + nu_batch))

    eps_xx = torch.autograd.grad(
        outputs=u,
        inputs=x_all,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
    )[0]
    eps_yy = torch.autograd.grad(
        outputs=v,
        inputs=y_all,
        grad_outputs=torch.ones_like(v),
        create_graph=True,
    )[0]
    u_y = torch.autograd.grad(
        outputs=u,
        inputs=y_all,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
    )[0]
    v_x = torch.autograd.grad(
        outputs=v,
        inputs=x_all,
        grad_outputs=torch.ones_like(v),
        create_graph=True,
    )[0]

    gamma_xy = u_y + v_x

    sigma_xx = (eps_xx + nu_batch * eps_yy) / (1.0 - nu_batch ** 2)
    sigma_yy = (eps_yy + nu_batch * eps_xx) / (1.0 - nu_batch ** 2)
    tau_xy = g_batch * gamma_xy

    return sigma_xx, sigma_yy, tau_xy


def cantilever_pde_residual_full(u, v, x_all, y_all, nu_batch):
    sigma_xx, sigma_yy, tau_xy = _full_stress(u, v, x_all, y_all, nu_batch)

    rx = torch.autograd.grad(
        outputs=sigma_xx,
        inputs=x_all,
        grad_outputs=torch.ones_like(sigma_xx),
        create_graph=True,
    )[0] + torch.autograd.grad(
        outputs=tau_xy,
        inputs=y_all,
        grad_outputs=torch.ones_like(tau_xy),
        create_graph=True,
    )[0]

    ry = torch.autograd.grad(
        outputs=tau_xy,
        inputs=x_all,
        grad_outputs=torch.ones_like(tau_xy),
        create_graph=True,
    )[0] + torch.autograd.grad(
        outputs=sigma_yy,
        inputs=y_all,
        grad_outputs=torch.ones_like(sigma_yy),
        create_graph=True,
    )[0]

    return rx, ry, sigma_xx, sigma_yy, tau_xy


def masked_mse(values, flag):
    denom = torch.sum(flag) + 1e-12
    return torch.sum((values * flag) ** 2) / denom


def data_loss(u_pred, v_pred, u_true, v_true, flag):
    return masked_mse(u_pred - u_true, flag) + masked_mse(v_pred - v_true, flag)


def bc_clamp_loss(u, v, flag):
    return masked_mse(u, flag) + masked_mse(v, flag)


def bc_free_from_stress(sigma_yy, tau_xy, flag):
    return masked_mse(sigma_yy, flag) + masked_mse(tau_xy, flag)


def bc_traction_from_stress(sigma_xx, tau_xy, flag):
    return masked_mse(sigma_xx, flag) + masked_mse(tau_xy + 1.0, flag)
