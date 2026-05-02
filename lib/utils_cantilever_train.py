import os
import time
import hashlib
import csv
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.tri as mtri
from openpyxl import Workbook

from .utils_losses import (
    masked_mse,
    data_loss,
    bc_clamp_loss,
    cantilever_pde_residual_full,
    bc_free_from_stress,
    bc_traction_from_stress,
)


def _format_float_for_name(value):
    return f'{value:.0e}'.replace('+', '')


def get_cantilever_run_tag(args, config):
    train_cfg = config['train']
    scaling_cfg = config.get('scaling', {})
    model_cfg = config.get('model', {})
    field_mode = scaling_cfg.get('field_mode', 'nondim')
    parameter_mode = scaling_cfg.get('parameter_mode', 'normalized')
    kinematic_mode = model_cfg.get('kinematic_mode', 'none')
    node_feature_mode = model_cfg.get('node_feature_mode', 'none')
    long_tag = (
        f"{args.geo_node}_{args.data}_{args.model}"
        f"_fm{field_mode}"
        f"_pm{parameter_mode}"
        f"_km{kinematic_mode}"
        f"_nm{node_feature_mode}"
        f"_wd{_format_float_for_name(train_cfg['weight_data'])}"
        f"_wp{_format_float_for_name(train_cfg['weight_pde'])}"
        f"_wt{_format_float_for_name(train_cfg['weight_traction'])}"
        f"_wf{_format_float_for_name(train_cfg['weight_free'])}"
        f"_wc{_format_float_for_name(train_cfg['weight_clamp'])}"
        f"_ws{_format_float_for_name(train_cfg.get('weight_symmetry', 0.0))}"
        f"_cs{train_cfg['coor_sampling_size']}"
        f"_lr{_format_float_for_name(train_cfg['base_lr'])}"
    )
    tag_hash = hashlib.sha1(long_tag.encode('utf-8')).hexdigest()[:10]
    return f"{args.geo_node}_{args.data}_{args.model}_{tag_hash}"


def get_cantilever_checkpoint_path(args, config):
    override_path = config.get('paths', {}).get('checkpoint_override')
    if override_path:
        return override_path
    run_tag = get_cantilever_run_tag(args, config)
    return os.path.join('./res/saved_models', f'best_model_{run_tag}.pkl')


def find_latest_cantilever_checkpoint(args):
    saved_dir = './res/saved_models'
    if not os.path.isdir(saved_dir):
        return None

    prefix = f'best_model_{args.geo_node}_{args.data}_{args.model}_'
    candidates = []
    for name in os.listdir(saved_dir):
        if name.startswith(prefix) and name.endswith('.pkl'):
            full_path = os.path.join(saved_dir, name)
            candidates.append((os.path.getmtime(full_path), full_path))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _try_load_checkpoint(model, checkpoint_path, device):
    try:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        return True, None
    except (FileNotFoundError, RuntimeError) as exc:
        return False, exc


# =============================================================================
# TRAINING UTILITIES — 2D CANTILEVER BEAM (PI-GANO STYLE)
#
# Loader tuple order:
#   (par, coors, u, v, sxx, syy, txy, flag, par_flag)
#
# Node concatenation order in coors/flag:
#   pde | par | bcy | bcxy
#
# Hybrid training:
#   total = data + PDE + traction BC + free BC + clamp BC
# =============================================================================


# -----------------------------------------------------------------------------
# Section 1: plotting helper
# -----------------------------------------------------------------------------


def contour_field(ax, xcoor, ycoor, field, title, cmap='RdYlBu', vmin=None, vmax=None, levels=150):
    triang = mtri.Triangulation(xcoor, ycoor)
    cf = ax.tricontourf(triang, field, levels=levels, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(cf, ax=ax)
    ax.set_title(title)
    ax.set_aspect('equal')


def _recover_physical_fields(x_nd, y_nd, u_nd, v_nd, sxx_nd, syy_nd, txy_nd, case_params):
    E, nu, L, H, F = case_params
    q = F / H
    u_scale = L * q / E
    sigma_scale = q

    x = x_nd * L
    y = y_nd * L
    u = u_nd * u_scale
    v = v_nd * u_scale
    sxx = sxx_nd * sigma_scale
    syy = syy_nd * sigma_scale
    txy = txy_nd * sigma_scale

    return x, y, u, v, sxx, syy, txy


def _save_case_deformed_fields(case_data, case_name, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)

    x = case_data['x']
    y = case_data['y']
    u_pred = case_data['u_pred']
    v_pred = case_data['v_pred']
    u_gt = case_data['u_gt']
    v_gt = case_data['v_gt']

    pred_mag = np.sqrt(u_pred**2 + v_pred**2)
    gt_mag = np.sqrt(u_gt**2 + v_gt**2)
    max_mag = max(np.max(pred_mag), np.max(gt_mag), 1e-12)
    ref_length = max(np.max(x) - np.min(x), np.max(y) - np.min(y), 1e-12)
    amp = 0.10 * ref_length / max_mag

    x_pred_def = x + amp * u_pred
    y_pred_def = y + amp * v_pred
    x_gt_def = x + amp * u_gt
    y_gt_def = y + amp * v_gt

    pred_fields = [u_pred, v_pred, case_data['sxx_pred'], case_data['syy_pred'], case_data['txy_pred']]
    gt_fields = [u_gt, v_gt, case_data['sxx_gt'], case_data['syy_gt'], case_data['txy_gt']]
    names = ['u', 'v', 'sxx', 'syy', 'txy']

    fig, axs = plt.subplots(2, 5, figsize=(35, 7))
    for j, (pred_f, gt_f, name) in enumerate(zip(pred_fields, gt_fields, names)):
        vmax = max(np.max(np.abs(pred_f)), np.max(np.abs(gt_f)), 1e-12)
        contour_field(axs[0, j], x_pred_def, y_pred_def, pred_f, f'{name} pred (deformed)', vmin=-vmax, vmax=vmax)
        contour_field(axs[1, j], x_gt_def, y_gt_def, gt_f, f'{name} gt (deformed)', vmin=-vmax, vmax=vmax)

    fig.suptitle(f'{case_name} | amplified deformation x{amp:.2e}', fontsize=14)
    plt.tight_layout()
    out_path = os.path.join(save_dir, f'{case_name}_deformed.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f'Saved plot: {out_path}')


def save_validation_curve(err_hist, visual_freq, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)

    epochs = [i * visual_freq for i in range(len(err_hist))]

    plt.figure(figsize=(20, 5))
    plt.semilogy(epochs, err_hist, linewidth=1.0)
    plt.xlabel('Epoch')
    plt.ylabel('Validation relative L2')
    plt.title('Validation Error Progression')
    plt.grid(True, which='both')
    plt.tight_layout()

    out_path = os.path.join(save_dir, 'validation_error_progression.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f'Saved plot: {out_path}')


def save_loss_curves(loss_history, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.semilogy(loss_history['epoch'], loss_history['val_l2'], label='val_l2')
    plt.semilogy(loss_history['epoch'], loss_history['total'], label='total')
    plt.semilogy(loss_history['epoch'], loss_history['data'], label='data')
    plt.semilogy(loss_history['epoch'], loss_history['pde'], label='pde')
    plt.semilogy(loss_history['epoch'], loss_history['traction'], label='traction')
    plt.semilogy(loss_history['epoch'], loss_history['free'], label='free')
    plt.semilogy(loss_history['epoch'], loss_history['clamp'], label='clamp')
    plt.semilogy(loss_history['epoch'], loss_history['symmetry'], label='symmetry')
    plt.xlabel('Epoch')
    plt.ylabel('Loss / Error')
    plt.title('Training Progression')
    plt.legend()
    plt.grid(True, which='both')
    plt.tight_layout()

    out_path = os.path.join(save_dir, 'training_progression.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f'Saved plot: {out_path}')


def save_training_summary(summary, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)

    out_path = os.path.join(save_dir, 'training_summary.txt')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('Cantilever training summary\n')
        f.write('===========================\n')
        for key, value in summary.items():
            f.write(f'{key}: {value}\n')

    print(f'Saved summary: {out_path}')


def _export_case_displacements_to_excel(case_data, case_name, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = 'case_fields'

    column_keys = [
        'x',
        'y',
        'u_pred',
        'v_pred',
        'u_gt',
        'v_gt',
        'sxx_pred',
        'syy_pred',
        'txy_pred',
        'sxx_gt',
        'syy_gt',
        'txy_gt',
        'eps_xx_pred',
        'eps_yy_pred',
        'gamma_xy_pred',
        'eps_xx_gt',
        'eps_yy_gt',
        'gamma_xy_gt',
    ]
    ws.append(column_keys)

    num_rows = len(case_data['x'])
    for i in range(num_rows):
        row = []
        for key in column_keys:
            values = case_data.get(key)
            row.append(None if values is None else float(values[i]))
        ws.append(row)

    metrics = case_data.get('stress_strain_metrics')
    if metrics:
        ws_metrics = wb.create_sheet('stress_strain_metrics')
        ws_metrics.append(['metric', 'value'])
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.floating)) and np.isfinite(value):
                ws_metrics.append([key, float(value)])
            else:
                ws_metrics.append([key, None])

    out_path = os.path.join(save_dir, f'{case_name}_displacements.xlsx')
    wb.save(out_path)
    print(f'Saved spreadsheet: {out_path}')


def _get_vertical_profile_mask(x, target_x):
    x = np.asarray(x)
    x_span = max(np.max(x) - np.min(x), 1e-12)
    rounded_x = np.round(x, decimals=8)
    unique_x = np.unique(rounded_x)
    chosen_x = unique_x[np.argmin(np.abs(unique_x - target_x))]
    atol = max(1e-8, 1e-6 * x_span)
    mask = np.isclose(rounded_x, chosen_x, atol=atol, rtol=0.0)

    # Fallback for unexpectedly unstructured slices: use a narrow nearest-x band.
    if np.sum(mask) < 4:
        distances = np.abs(x - target_x)
        k = min(12, len(x))
        idx = np.argsort(distances)[:k]
        mask = np.zeros_like(x, dtype=bool)
        mask[idx] = True
        chosen_x = float(np.mean(x[idx]))

    return mask, float(chosen_x)


def _save_case_displacement_profiles(case_data, case_name, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)

    x = case_data['x']
    y = case_data['y']
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    x_targets = [x_min + frac * (x_max - x_min) for frac in (0.25, 0.50, 0.75)]

    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharey='row')
    field_specs = [
        ('u', case_data['u_pred'], case_data['u_gt']),
        ('v', case_data['v_pred'], case_data['v_gt']),
    ]

    for col, target_x in enumerate(x_targets):
        mask, chosen_x = _get_vertical_profile_mask(x, target_x)
        sort_idx = np.argsort(y[mask])
        y_slice = y[mask][sort_idx]

        for row, (field_name, pred_field, gt_field) in enumerate(field_specs):
            ax = axs[row, col]
            pred_slice = pred_field[mask][sort_idx]
            gt_slice = gt_field[mask][sort_idx]

            ax.plot(y_slice, gt_slice, color='black', linewidth=1.5, label='GT')
            ax.plot(y_slice, pred_slice, color='tab:red', linestyle='--', linewidth=1.5, label='Pred')
            ax.set_title(f'{field_name}(y) at x = {chosen_x:.4g}')
            ax.set_xlabel('y')
            ax.grid(True, alpha=0.3)
            if col == 0:
                ax.set_ylabel(field_name)
            if row == 0:
                ax.legend()

    fig.suptitle(f'{case_name} displacement profiles through thickness', fontsize=14)
    plt.tight_layout()

    out_path = os.path.join(save_dir, f'{case_name}_displacement_profiles.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved plot: {out_path}')


def _save_case_stress_strain_curves(case_data, case_name, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)

    metrics = case_data.get('stress_strain_metrics', {})
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    specs = [
        (
            axs[0],
            case_data['eps_xx_gt'], case_data['sxx_gt'],
            case_data['eps_xx_pred'], case_data['sxx_gt'],
            metrics.get('sxx_epsxx_slope_gt'),
            metrics.get('sxx_epsxx_slope_pred'),
            r'$\sigma_{xx}$ vs $\epsilon_{xx}$',
            r'$\epsilon_{xx}$',
            r'$\sigma_{xx}$ (Pa)',
        ),
        (
            axs[1],
            case_data['eps_yy_gt'], case_data['syy_gt'],
            case_data['eps_yy_pred'], case_data['syy_gt'],
            metrics.get('syy_epsyy_slope_gt'),
            metrics.get('syy_epsyy_slope_pred'),
            r'$\sigma_{yy}$ vs $\epsilon_{yy}$',
            r'$\epsilon_{yy}$',
            r'$\sigma_{yy}$ (Pa)',
        ),
        (
            axs[2],
            case_data['gamma_xy_gt'], case_data['txy_gt'],
            case_data['gamma_xy_pred'], case_data['txy_gt'],
            metrics.get('txy_gamxy_slope_gt'),
            metrics.get('txy_gamxy_slope_pred'),
            r'$\tau_{xy}$ vs $\gamma_{xy}$',
            r'$\gamma_{xy}$',
            r'$\tau_{xy}$ (Pa)',
        ),
    ]

    for ax, strain_gt, stress_gt, strain_pred, stress_pred, slope_gt, slope_pred, title, xlabel, ylabel in specs:
        ax.scatter(strain_gt, stress_gt, s=10, alpha=0.35, color='black', label='GT strain')
        ax.scatter(strain_pred, stress_pred, s=10, alpha=0.35, color='tab:red', label='Pred strain')

        finite_x = np.concatenate((
            np.asarray(strain_gt, dtype=np.float64),
            np.asarray(strain_pred, dtype=np.float64),
        ))
        finite_x = finite_x[np.isfinite(finite_x)]
        if finite_x.size >= 2:
            x_line = np.linspace(np.min(finite_x), np.max(finite_x), 200)
            if np.isfinite(slope_gt):
                ax.plot(x_line, slope_gt * x_line, color='black', linewidth=1.5)
            if np.isfinite(slope_pred):
                ax.plot(x_line, slope_pred * x_line, color='tab:red', linestyle='--', linewidth=1.5)

        text_lines = []
        if np.isfinite(slope_gt):
            text_lines.append(f'GT slope: {slope_gt:.3e}')
        if np.isfinite(slope_pred):
            text_lines.append(f'Pred slope: {slope_pred:.3e}')
        if text_lines:
            ax.text(
                0.02, 0.98,
                '\n'.join(text_lines),
                transform=ax.transAxes,
                va='top',
                ha='left',
                fontsize=9,
                bbox={'facecolor': 'white', 'alpha': 0.8, 'edgecolor': 'none'},
            )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(f'{case_name} stress-strain trends', fontsize=14)
    plt.tight_layout()

    out_path = os.path.join(save_dir, f'{case_name}_stress_strain_curves.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved plot: {out_path}')


def _export_metric_rows_to_excel(metric_rows, save_dir='plots'):
    if not metric_rows:
        return

    os.makedirs(save_dir, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = 'case_metrics'

    headers = list(metric_rows[0].keys())
    ws.append(headers)
    for row in metric_rows:
        ws.append([
            None if not np.isfinite(value) else float(value)
            if isinstance(value, (int, float, np.floating)) else value
            for value in (row[key] for key in headers)
        ])

    out_path = os.path.join(save_dir, 'case_metrics.xlsx')
    wb.save(out_path)
    print(f'Saved spreadsheet: {out_path}')


# -----------------------------------------------------------------------------
# Section 2: helper utilities
# -----------------------------------------------------------------------------
def _get_block_bounds(num_nodes_list):
    """
    num_nodes_list order:
        (max_pde_nodes, max_bcxy_nodes, max_bcy_nodes, max_par_nodes)
    """
    max_pde_nodes, max_bcxy_nodes, max_bcy_nodes, max_par_nodes = num_nodes_list

    pde_s = 0
    pde_e = max_pde_nodes

    par_s = pde_e
    par_e = par_s + max_par_nodes

    bcy_s = par_e
    bcy_e = bcy_s + max_bcy_nodes

    bcxy_s = bcy_e
    bcxy_e = bcxy_s + max_bcxy_nodes

    return {
        "max_pde_nodes": max_pde_nodes,
        "max_bcxy_nodes": max_bcxy_nodes,
        "max_bcy_nodes": max_bcy_nodes,
        "max_par_nodes": max_par_nodes,
        "pde_s": pde_s, "pde_e": pde_e,
        "par_s": par_s, "par_e": par_e,
        "bcy_s": bcy_s, "bcy_e": bcy_e,
        "bcxy_s": bcxy_s, "bcxy_e": bcxy_e,
    }


def _get_shape_subset(args, coors, flag, bounds):
    """
    Geometry subset passed to DG encoder.
    """
    if args.geo_node == 'vary_bound':
        ss_index = np.arange(bounds["bcxy_s"], bounds["bcxy_e"])
    elif args.geo_node == 'all_bound':
        ss_index = np.arange(bounds["par_s"], bounds["bcxy_e"])
    elif args.geo_node == 'all_domain':
        ss_index = np.arange(0, bounds["bcxy_e"])
    else:
        raise ValueError(f"Unknown geo_node option: {args.geo_node}")

    shape_coors = coors[:, ss_index, :]
    shape_flag = flag[:, ss_index]
    return shape_coors, shape_flag


def _get_node_type_features(flag, bounds):
    """
    Build one-hot node-type features aligned with the concatenated node order:
        [pde, traction/right-edge, free/top-bottom, clamp/left-edge]
    Padded nodes remain all-zero.
    """
    batch_size, total_nodes = flag.shape
    features = flag.new_zeros((batch_size, total_nodes, 4))

    features[:, bounds["pde_s"]:bounds["pde_e"], 0] = 1.0
    features[:, bounds["par_s"]:bounds["par_e"], 1] = 1.0
    features[:, bounds["bcy_s"]:bounds["bcy_e"], 2] = 1.0
    features[:, bounds["bcxy_s"]:bounds["bcxy_e"], 3] = 1.0

    return features * flag.unsqueeze(-1)


def _maybe_get_node_type_features(model, flag, bounds):
    if getattr(model, 'node_feature_mode', 'none') != 'node_type':
        return None
    return _get_node_type_features(flag, bounds)


def _forward_cantilever_model(model, x_coor, y_coor, par, par_flag, shape_coor, shape_flag, node_features=None):
    return model(
        x_coor, y_coor,
        par, par_flag,
        shape_coor, shape_flag,
        node_features=node_features,
    )


def _compute_ad_gradients(u_pred, v_pred, x_var, y_var):
    du_dx = torch.autograd.grad(
        u_pred, x_var,
        grad_outputs=torch.ones_like(u_pred),
        create_graph=False, retain_graph=True
    )[0]

    dv_dy = torch.autograd.grad(
        v_pred, y_var,
        grad_outputs=torch.ones_like(v_pred),
        create_graph=False, retain_graph=True
    )[0]

    du_dy = torch.autograd.grad(
        u_pred, y_var,
        grad_outputs=torch.ones_like(u_pred),
        create_graph=False, retain_graph=True
    )[0]

    dv_dx = torch.autograd.grad(
        v_pred, x_var,
        grad_outputs=torch.ones_like(v_pred),
        create_graph=False, retain_graph=True
    )[0]

    return du_dx, du_dy, dv_dx, dv_dy


def _compute_stress_from_gradients(du_dx, du_dy, dv_dx, dv_dy, par):
    """
    Recover nondimensional stresses from displacement gradients
    using the plane stress constitutive law.
    par rows are global case tokens [E/E_ref, nu, H/L, q/q_ref]
    """
    nu_b = par[:, 0, 1].view(-1, 1)
    G_b = 1.0 / (2.0 * (1.0 + nu_b))

    eps_xx = du_dx
    eps_yy = dv_dy
    gamma_xy = du_dy + dv_dx

    sxx_pred = (eps_xx + nu_b * eps_yy) / (1.0 - nu_b**2)
    syy_pred = (eps_yy + nu_b * eps_xx) / (1.0 - nu_b**2)
    txy_pred = G_b * gamma_xy

    return sxx_pred, syy_pred, txy_pred


def _compute_stress_from_uv(u_pred, v_pred, x_var, y_var, par):
    du_dx, du_dy, dv_dx, dv_dy = _compute_ad_gradients(u_pred, v_pred, x_var, y_var)
    return _compute_stress_from_gradients(du_dx, du_dy, dv_dx, dv_dy, par)


def _masked_relative_l2(pred, gt, flag):
    num = torch.sqrt(torch.sum(((pred - gt) * flag) ** 2, dim=-1))
    den = torch.sqrt(torch.sum((gt * flag) ** 2, dim=-1) + 1e-12)
    return num / den


def _combined_stress_relative_l2(sxx_pred, syy_pred, txy_pred,
                                 sxx_gt, syy_gt, txy_gt, flag):
    pred = torch.cat((sxx_pred, syy_pred, txy_pred), dim=-1)
    gt = torch.cat((sxx_gt, syy_gt, txy_gt), dim=-1)
    stress_flag = torch.cat((flag, flag, flag), dim=-1)
    return _masked_relative_l2(pred, gt, stress_flag)


def _plane_stress_von_mises(sxx, syy, txy):
    vm_sq = sxx**2 - sxx * syy + syy**2 + 3.0 * txy**2
    return torch.sqrt(torch.clamp(vm_sq, min=0.0))


def _high_stress_mask_from_gt(sxx_gt, syy_gt, txy_gt, flag, quantile=0.75):
    """
    Mark the highest-stress region in each case using the GT von Mises field.
    The default keeps the top 25% of valid nodes, which is useful for judging
    whether stress hotspots are being recovered even when global L2 is harsh.
    """
    vm_gt = _plane_stress_von_mises(sxx_gt, syy_gt, txy_gt)
    high_mask = torch.zeros_like(flag)

    for b in range(flag.shape[0]):
        valid = flag[b] > 0
        values = vm_gt[b][valid]
        if values.numel() == 0:
            continue
        threshold = torch.quantile(values.detach(), quantile)
        high_mask[b] = (valid & (vm_gt[b] >= threshold)).float()

    return high_mask


def _relative_l2_np(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    return np.linalg.norm(pred - gt) / (np.linalg.norm(gt) + 1e-12)


def _integrate_trapezoid(values, coordinates):
    if hasattr(np, 'trapezoid'):
        return np.trapezoid(values, coordinates)
    return np.trapz(values, coordinates)


def _recover_physical_strains_from_nd_gradients(du_dx_nd, du_dy_nd, dv_dx_nd, dv_dy_nd, case_params):
    E, _, _, H, F = case_params
    q = F / H
    strain_scale = q / E
    eps_xx = du_dx_nd * strain_scale
    eps_yy = dv_dy_nd * strain_scale
    gamma_xy = (du_dy_nd + dv_dx_nd) * strain_scale
    return eps_xx, eps_yy, gamma_xy


def _local_lsq_displacement_gradients(x, y, u, v, k_neighbors=12):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)

    n_nodes = x.size
    if n_nodes == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty, empty, empty

    points = np.column_stack((x, y))
    dist_sq = np.sum((points[:, None, :] - points[None, :, :]) ** 2, axis=-1)
    attempts = [min(max(k_neighbors, 6), n_nodes), min(max(2 * k_neighbors, 10), n_nodes), n_nodes]

    du_dx = np.zeros(n_nodes, dtype=np.float64)
    du_dy = np.zeros(n_nodes, dtype=np.float64)
    dv_dx = np.zeros(n_nodes, dtype=np.float64)
    dv_dy = np.zeros(n_nodes, dtype=np.float64)

    for i in range(n_nodes):
        order_full = np.argsort(dist_sq[i])
        coeff_u = None
        coeff_v = None

        for count in attempts:
            ids = order_full[:count]
            dx = x[ids] - x[i]
            dy = y[ids] - y[i]
            design = np.column_stack((np.ones(ids.size), dx, dy))
            if np.linalg.matrix_rank(design) < 3:
                continue
            coeff_u = np.linalg.lstsq(design, u[ids], rcond=None)[0]
            coeff_v = np.linalg.lstsq(design, v[ids], rcond=None)[0]
            break

        if coeff_u is None or coeff_v is None:
            coeff_u = np.zeros(3, dtype=np.float64)
            coeff_v = np.zeros(3, dtype=np.float64)

        du_dx[i] = coeff_u[1]
        du_dy[i] = coeff_u[2]
        dv_dx[i] = coeff_v[1]
        dv_dy[i] = coeff_v[2]

    return du_dx, du_dy, dv_dx, dv_dy


def _fit_zero_intercept_slope(strain, stress):
    x = np.asarray(strain, dtype=np.float64).reshape(-1)
    y = np.asarray(stress, dtype=np.float64).reshape(-1)
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 2:
        return np.nan

    x = x[mask]
    y = y[mask]
    denom = np.dot(x, x)
    if denom <= 1e-30:
        return np.nan
    return float(np.dot(x, y) / denom)


def _fit_plane_stress_moduli(eps_xx, eps_yy, sxx, syy):
    eps_xx = np.asarray(eps_xx, dtype=np.float64).reshape(-1)
    eps_yy = np.asarray(eps_yy, dtype=np.float64).reshape(-1)
    sxx = np.asarray(sxx, dtype=np.float64).reshape(-1)
    syy = np.asarray(syy, dtype=np.float64).reshape(-1)

    mask = np.isfinite(eps_xx) & np.isfinite(eps_yy) & np.isfinite(sxx) & np.isfinite(syy)
    if np.sum(mask) < 4:
        return {'A': np.nan, 'B': np.nan, 'nu': np.nan, 'E': np.nan, 'G_from_fit': np.nan}

    eps_xx = eps_xx[mask]
    eps_yy = eps_yy[mask]
    sxx = sxx[mask]
    syy = syy[mask]

    design = np.vstack((
        np.column_stack((eps_xx, eps_yy)),
        np.column_stack((eps_yy, eps_xx)),
    ))
    target = np.concatenate((sxx, syy))

    if np.linalg.matrix_rank(design) < 2:
        return {'A': np.nan, 'B': np.nan, 'nu': np.nan, 'E': np.nan, 'G_from_fit': np.nan}

    a_coeff, b_coeff = np.linalg.lstsq(design, target, rcond=None)[0]
    if abs(a_coeff) <= 1e-30:
        return {'A': float(a_coeff), 'B': float(b_coeff), 'nu': np.nan, 'E': np.nan, 'G_from_fit': np.nan}

    nu_fit = float(b_coeff / a_coeff)
    e_fit = float(a_coeff * (1.0 - nu_fit ** 2))
    g_fit = np.nan if abs(1.0 + nu_fit) <= 1e-12 else float(e_fit / (2.0 * (1.0 + nu_fit)))
    return {'A': float(a_coeff), 'B': float(b_coeff), 'nu': nu_fit, 'E': e_fit, 'G_from_fit': g_fit}


def _relative_scalar_error(value, reference):
    if not np.isfinite(value) or not np.isfinite(reference):
        return np.nan
    return float(abs(value - reference) / (abs(reference) + 1e-12))


def _section_resultant_relative_l2(x, y,
                                   sxx_pred, txy_pred,
                                   sxx_gt, txy_gt,
                                   load_scale):
    """
    Compare section resultants through the beam length:
      V  = integral(txy dy)
      M  = integral(sxx * (y - y_mid) dy)

    These are not replacements for pointwise stress error, but they give a
    mechanics-level check on whether the stress field carries the right load.
    The axial check is normalized by applied load because the true axial
    resultant is near zero for the transverse cantilever cases.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    y_mid = 0.5 * (np.max(y) + np.min(y))

    rounded_x = np.round(x, decimals=10)
    sections = np.unique(rounded_x)

    n_pred, n_gt = [], []
    v_pred, v_gt = [], []
    m_pred, m_gt = [], []

    for x_val in sections:
        idx = np.where(rounded_x == x_val)[0]
        if idx.size < 2:
            continue

        order = np.argsort(y[idx])
        ids = idx[order]
        y_col = y[ids]
        lever = y_col - y_mid

        n_pred.append(_integrate_trapezoid(sxx_pred[ids], y_col))
        n_gt.append(_integrate_trapezoid(sxx_gt[ids], y_col))
        v_pred.append(_integrate_trapezoid(txy_pred[ids], y_col))
        v_gt.append(_integrate_trapezoid(txy_gt[ids], y_col))
        m_pred.append(_integrate_trapezoid(sxx_pred[ids] * lever, y_col))
        m_gt.append(_integrate_trapezoid(sxx_gt[ids] * lever, y_col))

    if not n_gt:
        return np.nan, np.nan, np.nan

    return (
        np.linalg.norm(np.asarray(n_pred) - np.asarray(n_gt)) /
        (np.sqrt(len(n_gt)) * (abs(load_scale) + 1e-12)),
        _relative_l2_np(v_pred, v_gt),
        _relative_l2_np(m_pred, m_gt),
    )


def _symmetry_loss_from_predictions(u_pred, v_pred, u_mirror, v_mirror, flag):
    # For a symmetric cantilever about y=0:
    # u(x, y) should be odd in y, and v(x, y) should be even in y.
    loss_u = masked_mse(u_pred + u_mirror, flag)
    loss_v = masked_mse(v_pred - v_mirror, flag)
    return loss_u + loss_v


# -----------------------------------------------------------------------------
# Section 3: validation
# -----------------------------------------------------------------------------
def val(model, loader, args, device, num_nodes_list):
    """
    Validation on displacement field only.
    Returns mean relative L2 over loader.
    """
    model.eval()
    bounds = _get_block_bounds(num_nodes_list)

    mean_relative_L2 = 0.0
    num_eval = 0

    for (par, coors, u, v, sxx, syy, txy, case_params, flag, par_flag) in loader:
        par = par.float().to(device)
        coors = coors.float().to(device)
        u = u.float().to(device)
        v = v.float().to(device)
        flag = flag.float().to(device)
        par_flag = par_flag.float().to(device)

        shape_coors, shape_flag = _get_shape_subset(args, coors, flag, bounds)
        node_features = _maybe_get_node_type_features(model, flag, bounds)

        with torch.no_grad():
            u_pred, v_pred = _forward_cantilever_model(
                model,
                coors[:, :, 0], coors[:, :, 1],
                par, par_flag,
                shape_coors, shape_flag,
                node_features=node_features,
            )

        L2 = _masked_relative_l2(
            torch.cat((u_pred, v_pred), dim=-1),
            torch.cat((u, v), dim=-1),
            torch.cat((flag, flag), dim=-1),
        )

        mean_relative_L2 += torch.sum(L2).detach().cpu().item()
        num_eval += par.shape[0]

    return mean_relative_L2 / num_eval


# -----------------------------------------------------------------------------
# Section 4: training
# -----------------------------------------------------------------------------
def train(args, config, model, device, loaders, num_nodes_list, params, save_dir='plots'):
    """
    Hybrid training loop for cantilever model.
    """
    print('Training configuration')
    print('  Batch size:                 ', config['train']['batchsize'])
    print('  Coordinate sampling freq:   ', config['train']['coor_sampling_freq'])
    print('  Coordinate sampling size:   ', config['train']['coor_sampling_size'])
    print('  Learning rate:              ', config['train']['base_lr'])
    print('  Epochs:                     ', config['train']['epochs'])
    print('  Weight data:                ', config['train']['weight_data'])
    print('  Weight PDE:                 ', config['train']['weight_pde'])
    print('  Weight traction:            ', config['train']['weight_traction'])
    print('  Weight free:                ', config['train']['weight_free'])
    print('  Weight clamp:               ', config['train']['weight_clamp'])
    print('  Weight symmetry:            ', config['train'].get('weight_symmetry', 0.0))
    print('  Kinematic mode:             ', config['model'].get('kinematic_mode', 'none'))

    train_loader, val_loader, test_loader = loaders
    bounds = _get_block_bounds(num_nodes_list)

    optimizer = optim.Adam(model.parameters(), lr=config['train']['base_lr'])

    weight_data = config['train']['weight_data']
    weight_pde = config['train']['weight_pde']
    weight_traction = config['train']['weight_traction']
    weight_free = config['train']['weight_free']
    weight_clamp = config['train']['weight_clamp']
    weight_symmetry = config['train'].get('weight_symmetry', 0.0)

    vf = config['train']['visual_freq']
    err_hist = []
    loss_history = {
    'epoch': [],
    'total': [],
    'data': [],
    'pde': [],
    'traction': [],
    'free': [],
    'clamp': [],
    'symmetry': [],
    'val_l2': []
}

    os.makedirs('./res/saved_models', exist_ok=True)
    checkpoint_path = get_cantilever_checkpoint_path(args, config)
    loaded, error = _try_load_checkpoint(model, checkpoint_path, device)
    if loaded:
        print('Loaded existing checkpoint:', checkpoint_path)
    else:
        print(f'No exact compatible checkpoint found. Training from scratch. Details: {error}')

    model = model.to(device)

    if args.phase == 'train':
        train_start_time = time.perf_counter()
        pbar = tqdm(range(config['train']['epochs']), dynamic_ncols=True, smoothing=0.1)

        min_val_err = np.inf
        best_epoch = None
        avg_total_loss = np.inf
        avg_data_loss = np.inf
        avg_pde_loss = np.inf
        avg_traction_loss = np.inf
        avg_free_loss = np.inf
        avg_clamp_loss = np.inf
        avg_symmetry_loss = np.inf

        for e in pbar:
            if e % vf == 0:
                model.eval()
                err = val(model, val_loader, args, device, num_nodes_list)
                err_hist.append(err)

                loss_history['epoch'].append(e)
                loss_history['total'].append(avg_total_loss if np.isfinite(avg_total_loss) else 0.0)
                loss_history['data'].append(avg_data_loss if np.isfinite(avg_data_loss) else 0.0)
                loss_history['pde'].append(avg_pde_loss if np.isfinite(avg_pde_loss) else 0.0)
                loss_history['traction'].append(avg_traction_loss if np.isfinite(avg_traction_loss) else 0.0)
                loss_history['free'].append(avg_free_loss if np.isfinite(avg_free_loss) else 0.0)
                loss_history['clamp'].append(avg_clamp_loss if np.isfinite(avg_clamp_loss) else 0.0)
                loss_history['symmetry'].append(avg_symmetry_loss if np.isfinite(avg_symmetry_loss) else 0.0)
                loss_history['val_l2'].append(err)

                print(f'\nEpoch {e} | Val L2: {err:.6f}')
                print(f'  Total:        {avg_total_loss:.6f}')
                print(f'  Data:         {avg_data_loss:.6f}')
                print(f'  PDE:          {avg_pde_loss:.6f}')
                print(f'  Traction BC:  {avg_traction_loss:.6f}')
                print(f'  Free BC:      {avg_free_loss:.6f}')
                print(f'  Clamp BC:     {avg_clamp_loss:.6f}')
                print(f'  Symmetry:     {avg_symmetry_loss:.6f}')

                avg_total_loss = 0.0
                avg_data_loss = 0.0
                avg_pde_loss = 0.0
                avg_traction_loss = 0.0
                avg_free_loss = 0.0
                avg_clamp_loss = 0.0
                avg_symmetry_loss = 0.0

                if err < min_val_err:
                    torch.save(model.state_dict(), checkpoint_path)
                    min_val_err = err
                    best_epoch = e
                    print(f'  Checkpoint saved (best val: {min_val_err:.6f})')

            model.train()

            batch_total_loss = 0.0
            batch_data_loss = 0.0
            batch_pde_loss = 0.0
            batch_traction_loss = 0.0
            batch_free_loss = 0.0
            batch_clamp_loss = 0.0
            batch_symmetry_loss = 0.0
            batch_updates = 0

            for (par, coors, u, v, sxx, syy, txy, case_params, flag, par_flag) in train_loader:
                par = par.float().to(device)
                coors = coors.float().to(device)
                u = u.float().to(device)
                v = v.float().to(device)
                flag = flag.float().to(device)
                par_flag = par_flag.float().to(device)

                shape_coors, shape_flag = _get_shape_subset(args, coors, flag, bounds)
                node_features_all = _maybe_get_node_type_features(model, flag, bounds)

                for _ in range(config['train']['coor_sampling_freq']):
                    optimizer.zero_grad()

                    x_all = coors[:, :, 0].clone().detach().requires_grad_(True)
                    y_all = coors[:, :, 1].clone().detach().requires_grad_(True)

                    u_pred, v_pred = _forward_cantilever_model(
                        model,
                        x_all, y_all,
                        par, par_flag,
                        shape_coors, shape_flag,
                        node_features=node_features_all,
                    )

                    nu_batch = par[:, 0, 1]

                    # full-field dimensionless physics first
                    rx_all, ry_all, sxx_all, syy_all, txy_all = cantilever_pde_residual_full(
                        u_pred, v_pred, x_all, y_all, nu_batch
                    )

                    # ==========================================================
                    # PDE block (sample AFTER full residual is computed)
                    # ==========================================================
                    f_pde_full = flag[:, bounds["pde_s"]:bounds["pde_e"]]
                    rx_full = rx_all[:, bounds["pde_s"]:bounds["pde_e"]]
                    ry_full = ry_all[:, bounds["pde_s"]:bounds["pde_e"]]

                    sample_size = config['train']['coor_sampling_size']

                    if sample_size < bounds["max_pde_nodes"]:
                        idx = np.random.choice(bounds["max_pde_nodes"], sample_size, replace=False)
                        idx = torch.tensor(idx, device=device, dtype=torch.long)

                        f_pde = f_pde_full[:, idx]
                        rx = rx_full[:, idx]
                        ry = ry_full[:, idx]
                    else:
                        f_pde = f_pde_full
                        rx = rx_full
                        ry = ry_full

                    loss_pde = masked_mse(rx, f_pde) + masked_mse(ry, f_pde)

                    if weight_symmetry > 0.0:
                        u_pde_full = u_pred[:, bounds["pde_s"]:bounds["pde_e"]]
                        v_pde_full = v_pred[:, bounds["pde_s"]:bounds["pde_e"]]
                        x_pde_full = x_all[:, bounds["pde_s"]:bounds["pde_e"]]
                        y_pde_full = y_all[:, bounds["pde_s"]:bounds["pde_e"]]

                        if sample_size < bounds["max_pde_nodes"]:
                            u_pde = u_pde_full[:, idx]
                            v_pde = v_pde_full[:, idx]
                            x_pde = x_pde_full[:, idx]
                            y_pde = y_pde_full[:, idx]
                        else:
                            u_pde = u_pde_full
                            v_pde = v_pde_full
                            x_pde = x_pde_full
                            y_pde = y_pde_full
                        if node_features_all is not None:
                            node_pde_full = node_features_all[:, bounds["pde_s"]:bounds["pde_e"], :]
                            if sample_size < bounds["max_pde_nodes"]:
                                node_pde = node_pde_full[:, idx, :]
                            else:
                                node_pde = node_pde_full
                        else:
                            node_pde = None

                        u_mirror, v_mirror = _forward_cantilever_model(
                            model,
                            x_pde, -y_pde,
                            par, par_flag,
                            shape_coors, shape_flag,
                            node_features=node_pde,
                        )
                        loss_symmetry = _symmetry_loss_from_predictions(
                            u_pde, v_pde, u_mirror, v_mirror, f_pde
                        )
                    else:
                        loss_symmetry = torch.zeros((), device=device)

                    # traction block
                    f_par = flag[:, bounds["par_s"]:bounds["par_e"]]
                    sxx_par = sxx_all[:, bounds["par_s"]:bounds["par_e"]]
                    txy_par = txy_all[:, bounds["par_s"]:bounds["par_e"]]
                    loss_traction = bc_traction_from_stress(sxx_par, txy_par, f_par)

                    # free block
                    f_bcy = flag[:, bounds["bcy_s"]:bounds["bcy_e"]]
                    syy_bcy = syy_all[:, bounds["bcy_s"]:bounds["bcy_e"]]
                    txy_bcy = txy_all[:, bounds["bcy_s"]:bounds["bcy_e"]]
                    loss_free = bc_free_from_stress(syy_bcy, txy_bcy, f_bcy)

                    # clamp block
                    f_bcxy = flag[:, bounds["bcxy_s"]:bounds["bcxy_e"]]
                    u_bcxy = u_pred[:, bounds["bcxy_s"]:bounds["bcxy_e"]]
                    v_bcxy = v_pred[:, bounds["bcxy_s"]:bounds["bcxy_e"]]
                    loss_clamp = bc_clamp_loss(u_bcxy, v_bcxy, f_bcxy)

                    # full data loss
                    loss_data = data_loss(u_pred, v_pred, u, v, flag)

                    total_loss = (
                        weight_data * loss_data +
                        weight_pde * loss_pde +
                        weight_traction * loss_traction +
                        weight_free * loss_free +
                        weight_clamp * loss_clamp +
                        weight_symmetry * loss_symmetry
                    )

                    total_loss.backward()
                    optimizer.step()

                    batch_total_loss += total_loss.item()
                    batch_data_loss += loss_data.item()
                    batch_pde_loss += loss_pde.item()
                    batch_traction_loss += loss_traction.item()
                    batch_free_loss += loss_free.item()
                    batch_clamp_loss += loss_clamp.item()
                    batch_symmetry_loss += loss_symmetry.item()
                    batch_updates += 1

            avg_total_loss = batch_total_loss / max(batch_updates, 1)
            avg_data_loss = batch_data_loss / max(batch_updates, 1)
            avg_pde_loss = batch_pde_loss / max(batch_updates, 1)
            avg_traction_loss = batch_traction_loss / max(batch_updates, 1)
            avg_free_loss = batch_free_loss / max(batch_updates, 1)
            avg_clamp_loss = batch_clamp_loss / max(batch_updates, 1)
            avg_symmetry_loss = batch_symmetry_loss / max(batch_updates, 1)

            pbar.set_description(
                f"ep {e} | val {min_val_err:.3e} | "
                f"tot {avg_total_loss:.3e} | "
                f"data {avg_data_loss:.3e} | "
                f"pde {avg_pde_loss:.3e}"
            )
        total_training_time = time.perf_counter() - train_start_time
        print(f'Total training time: {total_training_time:.2f} seconds')
    else:
        total_training_time = None

    print('Loading best checkpoint for test...')
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    test_stats = test(model, test_loader, args, device, num_nodes_list, save_dir=save_dir)
    save_validation_curve(err_hist, vf, save_dir=save_dir)
    save_loss_curves(loss_history, save_dir=save_dir)

    if total_training_time is not None:
        training_summary = {
            'phase': args.phase,
            'dataset': args.data,
            'model': args.model,
            'geo_node': args.geo_node,
            'kinematic_mode': config['model'].get('kinematic_mode', 'none'),
            'node_feature_mode': config['model'].get('node_feature_mode', 'none'),
            'epochs': config['train']['epochs'],
            'best_epoch': best_epoch if best_epoch is not None else 'N/A',
            'batch_size': config['train']['batchsize'],
            'learning_rate': config['train']['base_lr'],
            'weight_symmetry': config['train'].get('weight_symmetry', 0.0),
            'total_training_time_seconds': f'{total_training_time:.2f}',
            'total_training_time_minutes': f'{total_training_time / 60.0:.2f}',
            'best_validation_l2': f'{min(err_hist):.6f}' if err_hist else 'N/A',
            'test_u_l2': f"{test_stats['u']:.6f}",
            'test_v_l2': f"{test_stats['v']:.6f}",
            'test_sxx_l2': f"{test_stats['sxx']:.6f}",
            'test_syy_l2': f"{test_stats['syy']:.6f}",
            'test_txy_l2': f"{test_stats['txy']:.6f}",
            'test_stress_combined_l2': f"{test_stats['stress_combined']:.6f}",
            'test_stress_high_vm_q75_l2': f"{test_stats['stress_high_vm_q75']:.6f}",
            'test_section_axial_load_norm': f"{test_stats['section_axial_load_norm']:.6f}",
            'test_section_shear_l2': f"{test_stats['section_shear']:.6f}",
            'test_section_moment_l2': f"{test_stats['section_moment']:.6f}",
        }
        save_training_summary(training_summary, save_dir=save_dir)

    return model, err_hist


# -----------------------------------------------------------------------------
# Section 5: all-field qualitative test + scalar test metrics
# -----------------------------------------------------------------------------
def _save_case_all_fields(x, y,
                          u_pred, v_pred, sxx_pred, syy_pred, txy_pred,
                          u_gt, v_gt, sxx_gt, syy_gt, txy_gt,
                          case_name, save_dir='plots'):
    """
    Save a 3x5 figure:
      row 1 = prediction
      row 2 = ground truth
      row 3 = absolute error
    columns = [u, v, sxx, syy, txy]
    """
    os.makedirs(save_dir, exist_ok=True)

    pred_fields = [u_pred, v_pred, sxx_pred, syy_pred, txy_pred]
    gt_fields   = [u_gt,   v_gt,   sxx_gt,   syy_gt,   txy_gt]
    names       = ['u', 'v', 'sxx', 'syy', 'txy']

    fig, axs = plt.subplots(3, 5, figsize=(22, 10))

    for j, (pred_f, gt_f, name) in enumerate(zip(pred_fields, gt_fields, names)):
        vmax = max(np.max(np.abs(pred_f)), np.max(np.abs(gt_f)))
        err = np.abs(pred_f - gt_f)

        contour_field(axs[0, j], x, y, pred_f, f'{name} pred', vmin=-vmax, vmax=vmax)
        contour_field(axs[1, j], x, y, gt_f,   f'{name} gt',   vmin=-vmax, vmax=vmax)
        contour_field(axs[2, j], x, y, err,    f'{name} abs err')

    fig.suptitle(case_name, fontsize=14)
    plt.tight_layout()

    out_path = os.path.join(save_dir, f'{case_name}.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f'Saved plot: {out_path}')


def test(model, loader, args, device, num_nodes_list, save_dir='plots'):
    """
    Test on held-out set.
    Computes mean relative L2 for u, v, sxx, syy, txy.
    Also saves best/worst qualitative figures with all 5 outputs.

    Best/worst are selected using combined displacement relative L2.
    """
    model.eval()
    bounds = _get_block_bounds(num_nodes_list)

    sum_u = 0.0
    sum_v = 0.0
    sum_sxx = 0.0
    sum_syy = 0.0
    sum_txy = 0.0
    sum_stress_combined = 0.0
    sum_stress_high = 0.0
    sum_section_axial_load_norm = 0.0
    sum_section_shear = 0.0
    sum_section_moment = 0.0
    num_section_eval = 0
    num_eval = 0

    max_disp_err = -1.0
    min_disp_err = np.inf

    best_case = None
    worst_case = None

    for (par, coors, u_gt, v_gt, sxx_gt, syy_gt, txy_gt, case_params, flag, par_flag) in loader:
        par = par.float().to(device)
        coors = coors.float().to(device)
        u_gt = u_gt.float().to(device)
        v_gt = v_gt.float().to(device)
        sxx_gt = sxx_gt.float().to(device)
        syy_gt = syy_gt.float().to(device)
        txy_gt = txy_gt.float().to(device)
        flag = flag.float().to(device)
        par_flag = par_flag.float().to(device)

        shape_coors, shape_flag = _get_shape_subset(args, coors, flag, bounds)
        node_features = _maybe_get_node_type_features(model, flag, bounds)

        x_var = coors[:, :, 0].clone().detach().requires_grad_(True)
        y_var = coors[:, :, 1].clone().detach().requires_grad_(True)

        u_pred, v_pred = _forward_cantilever_model(
            model,
            x_var, y_var,
            par, par_flag,
            shape_coors, shape_flag,
            node_features=node_features,
        )

        du_dx_nd, du_dy_nd, dv_dx_nd, dv_dy_nd = _compute_ad_gradients(
            u_pred, v_pred, x_var, y_var
        )
        sxx_pred, syy_pred, txy_pred = _compute_stress_from_gradients(
            du_dx_nd, du_dy_nd, dv_dx_nd, dv_dy_nd, par
        )

        L2_u   = _masked_relative_l2(u_pred,   u_gt,   flag)
        L2_v   = _masked_relative_l2(v_pred,   v_gt,   flag)
        L2_sxx = _masked_relative_l2(sxx_pred, sxx_gt, flag)
        L2_syy = _masked_relative_l2(syy_pred, syy_gt, flag)
        L2_txy = _masked_relative_l2(txy_pred, txy_gt, flag)
        L2_stress_combined = _combined_stress_relative_l2(
            sxx_pred, syy_pred, txy_pred,
            sxx_gt, syy_gt, txy_gt,
            flag
        )
        high_stress_flag = _high_stress_mask_from_gt(sxx_gt, syy_gt, txy_gt, flag)
        L2_stress_high = _combined_stress_relative_l2(
            sxx_pred, syy_pred, txy_pred,
            sxx_gt, syy_gt, txy_gt,
            high_stress_flag
        )

        sum_u += torch.sum(L2_u).detach().cpu().item()
        sum_v += torch.sum(L2_v).detach().cpu().item()
        sum_sxx += torch.sum(L2_sxx).detach().cpu().item()
        sum_syy += torch.sum(L2_syy).detach().cpu().item()
        sum_txy += torch.sum(L2_txy).detach().cpu().item()
        sum_stress_combined += torch.sum(L2_stress_combined).detach().cpu().item()
        sum_stress_high += torch.sum(L2_stress_high).detach().cpu().item()
        num_eval += par.shape[0]

        disp_L2 = _masked_relative_l2(
            torch.cat((u_pred, v_pred), dim=-1),
            torch.cat((u_gt, v_gt), dim=-1),
            torch.cat((flag, flag), dim=-1)
        )

        for b in range(par.shape[0]):
            disp_err_val = disp_L2[b].detach().cpu().item()
            case_params_np = case_params[b].detach().cpu().numpy()

            mask_np = flag[b].detach().cpu().numpy().astype(bool)
            x_nd = coors[b, :, 0].detach().cpu().numpy()[mask_np]
            y_nd = coors[b, :, 1].detach().cpu().numpy()[mask_np]
            u_pred_nd = u_pred[b].detach().cpu().numpy()[mask_np]
            v_pred_nd = v_pred[b].detach().cpu().numpy()[mask_np]
            du_dx_pred_nd = du_dx_nd[b].detach().cpu().numpy()[mask_np]
            du_dy_pred_nd = du_dy_nd[b].detach().cpu().numpy()[mask_np]
            dv_dx_pred_nd = dv_dx_nd[b].detach().cpu().numpy()[mask_np]
            dv_dy_pred_nd = dv_dy_nd[b].detach().cpu().numpy()[mask_np]
            sxx_pred_nd = sxx_pred[b].detach().cpu().numpy()[mask_np]
            syy_pred_nd = syy_pred[b].detach().cpu().numpy()[mask_np]
            txy_pred_nd = txy_pred[b].detach().cpu().numpy()[mask_np]
            u_gt_nd = u_gt[b].detach().cpu().numpy()[mask_np]
            v_gt_nd = v_gt[b].detach().cpu().numpy()[mask_np]
            sxx_gt_nd = sxx_gt[b].detach().cpu().numpy()[mask_np]
            syy_gt_nd = syy_gt[b].detach().cpu().numpy()[mask_np]
            txy_gt_nd = txy_gt[b].detach().cpu().numpy()[mask_np]

            x_np, y_np, u_pred_np, v_pred_np, sxx_pred_np, syy_pred_np, txy_pred_np = _recover_physical_fields(
                x_nd, y_nd, u_pred_nd, v_pred_nd, sxx_pred_nd, syy_pred_nd, txy_pred_nd, case_params_np
            )
            _, _, u_gt_np, v_gt_np, sxx_gt_np, syy_gt_np, txy_gt_np = _recover_physical_fields(
                x_nd, y_nd, u_gt_nd, v_gt_nd, sxx_gt_nd, syy_gt_nd, txy_gt_nd, case_params_np
            )
            section_axial, section_shear, section_moment = _section_resultant_relative_l2(
                x_np, y_np,
                sxx_pred_np, txy_pred_np,
                sxx_gt_np, txy_gt_np,
                case_params_np[4]
            )
            if np.isfinite(section_axial) and np.isfinite(section_shear) and np.isfinite(section_moment):
                sum_section_axial_load_norm += section_axial
                sum_section_shear += section_shear
                sum_section_moment += section_moment
                num_section_eval += 1

            case_data = {
                'x': x_np,
                'y': y_np,
                'u_pred':   u_pred_np,
                'v_pred':   v_pred_np,
                'sxx_pred': sxx_pred_np,
                'syy_pred': syy_pred_np,
                'txy_pred': txy_pred_np,
                'u_gt':     u_gt_np,
                'v_gt':     v_gt_np,
                'sxx_gt':   sxx_gt_np,
                'syy_gt':   syy_gt_np,
                'txy_gt':   txy_gt_np,
                'disp_err': disp_err_val,
            }

            if disp_err_val > max_disp_err:
                max_disp_err = disp_err_val
                worst_case = case_data

            if disp_err_val < min_disp_err:
                min_disp_err = disp_err_val
                best_case = case_data

    mean_u   = sum_u / num_eval
    mean_v   = sum_v / num_eval
    mean_sxx = sum_sxx / num_eval
    mean_syy = sum_syy / num_eval
    mean_txy = sum_txy / num_eval
    mean_stress_combined = sum_stress_combined / num_eval
    mean_stress_high = sum_stress_high / num_eval
    mean_section_axial_load_norm = sum_section_axial_load_norm / max(num_section_eval, 1)
    mean_section_shear = sum_section_shear / max(num_section_eval, 1)
    mean_section_moment = sum_section_moment / max(num_section_eval, 1)

    print('Test relative L2:')
    print(f'  u   : {mean_u:.6f}')
    print(f'  v   : {mean_v:.6f}')
    print(f'  sxx : {mean_sxx:.6f}')
    print(f'  syy : {mean_syy:.6f}')
    print(f'  txy : {mean_txy:.6f}')
    print(f'  stress combined       : {mean_stress_combined:.6f}')
    print(f'  stress high VM q75    : {mean_stress_high:.6f}')
    print(f'  section axial / load  : {mean_section_axial_load_norm:.6f}')
    print(f'  section shear V       : {mean_section_shear:.6f}')
    print(f'  section bending M     : {mean_section_moment:.6f}')
    print(f'  best combined disp L2  : {min_disp_err:.6f}')
    print(f'  worst combined disp L2 : {max_disp_err:.6f}')

    if best_case is not None:
        _save_case_all_fields(
            best_case['x'], best_case['y'],
            best_case['u_pred'], best_case['v_pred'],
            best_case['sxx_pred'], best_case['syy_pred'], best_case['txy_pred'],
            best_case['u_gt'], best_case['v_gt'],
            best_case['sxx_gt'], best_case['syy_gt'], best_case['txy_gt'],
            case_name='best_case_all_fields',
            save_dir=save_dir
        )
        _save_case_deformed_fields(best_case, case_name='best_case_all_fields', save_dir=save_dir)
        _export_case_displacements_to_excel(best_case, case_name='best_case', save_dir=save_dir)
        _save_case_displacement_profiles(best_case, case_name='best_case', save_dir=save_dir)

    if worst_case is not None:
        _save_case_all_fields(
            worst_case['x'], worst_case['y'],
            worst_case['u_pred'], worst_case['v_pred'],
            worst_case['sxx_pred'], worst_case['syy_pred'], worst_case['txy_pred'],
            worst_case['u_gt'], worst_case['v_gt'],
            worst_case['sxx_gt'], worst_case['syy_gt'], worst_case['txy_gt'],
            case_name='worst_case_all_fields',
            save_dir=save_dir
        )
        _save_case_deformed_fields(worst_case, case_name='worst_case_all_fields', save_dir=save_dir)
        _export_case_displacements_to_excel(worst_case, case_name='worst_case', save_dir=save_dir)
        _save_case_displacement_profiles(worst_case, case_name='worst_case', save_dir=save_dir)

    return {
        'u': mean_u,
        'v': mean_v,
        'sxx': mean_sxx,
        'syy': mean_syy,
        'txy': mean_txy,
        'stress_combined': mean_stress_combined,
        'stress_high_vm_q75': mean_stress_high,
        'section_axial_load_norm': mean_section_axial_load_norm,
        'section_shear': mean_section_shear,
        'section_moment': mean_section_moment,
        'best_disp_l2': min_disp_err,
        'worst_disp_l2': max_disp_err,
    }


def test_all_cases(model, loader, args, device, num_nodes_list, save_dir='plots'):
    """
    Evaluate every case in a loader and save the same qualitative outputs
    produced by test(), but for each case instead of only best/worst cases.

    This is intended for external validation datasets where each case should be
    inspected individually.
    """
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    bounds = _get_block_bounds(num_nodes_list)

    metric_rows = []
    case_counter = 0

    for (par, coors, u_gt, v_gt, sxx_gt, syy_gt, txy_gt, case_params, flag, par_flag) in loader:
        par = par.float().to(device)
        coors = coors.float().to(device)
        u_gt = u_gt.float().to(device)
        v_gt = v_gt.float().to(device)
        sxx_gt = sxx_gt.float().to(device)
        syy_gt = syy_gt.float().to(device)
        txy_gt = txy_gt.float().to(device)
        flag = flag.float().to(device)
        par_flag = par_flag.float().to(device)

        shape_coors, shape_flag = _get_shape_subset(args, coors, flag, bounds)
        node_features = _maybe_get_node_type_features(model, flag, bounds)

        x_var = coors[:, :, 0].clone().detach().requires_grad_(True)
        y_var = coors[:, :, 1].clone().detach().requires_grad_(True)

        u_pred, v_pred = _forward_cantilever_model(
            model,
            x_var, y_var,
            par, par_flag,
            shape_coors, shape_flag,
            node_features=node_features,
        )

        du_dx_nd, du_dy_nd, dv_dx_nd, dv_dy_nd = _compute_ad_gradients(
            u_pred, v_pred, x_var, y_var
        )
        sxx_pred, syy_pred, txy_pred = _compute_stress_from_gradients(
            du_dx_nd, du_dy_nd, dv_dx_nd, dv_dy_nd, par
        )

        L2_u = _masked_relative_l2(u_pred, u_gt, flag)
        L2_v = _masked_relative_l2(v_pred, v_gt, flag)
        L2_sxx = _masked_relative_l2(sxx_pred, sxx_gt, flag)
        L2_syy = _masked_relative_l2(syy_pred, syy_gt, flag)
        L2_txy = _masked_relative_l2(txy_pred, txy_gt, flag)
        L2_stress_combined = _combined_stress_relative_l2(
            sxx_pred, syy_pred, txy_pred,
            sxx_gt, syy_gt, txy_gt,
            flag
        )
        high_stress_flag = _high_stress_mask_from_gt(sxx_gt, syy_gt, txy_gt, flag)
        L2_stress_high = _combined_stress_relative_l2(
            sxx_pred, syy_pred, txy_pred,
            sxx_gt, syy_gt, txy_gt,
            high_stress_flag
        )
        disp_L2 = _masked_relative_l2(
            torch.cat((u_pred, v_pred), dim=-1),
            torch.cat((u_gt, v_gt), dim=-1),
            torch.cat((flag, flag), dim=-1)
        )

        for b in range(par.shape[0]):
            case_params_np = case_params[b].detach().cpu().numpy()

            mask_np = flag[b].detach().cpu().numpy().astype(bool)
            x_nd = coors[b, :, 0].detach().cpu().numpy()[mask_np]
            y_nd = coors[b, :, 1].detach().cpu().numpy()[mask_np]
            u_pred_nd = u_pred[b].detach().cpu().numpy()[mask_np]
            v_pred_nd = v_pred[b].detach().cpu().numpy()[mask_np]
            du_dx_pred_nd = du_dx_nd[b].detach().cpu().numpy()[mask_np]
            du_dy_pred_nd = du_dy_nd[b].detach().cpu().numpy()[mask_np]
            dv_dx_pred_nd = dv_dx_nd[b].detach().cpu().numpy()[mask_np]
            dv_dy_pred_nd = dv_dy_nd[b].detach().cpu().numpy()[mask_np]
            sxx_pred_nd = sxx_pred[b].detach().cpu().numpy()[mask_np]
            syy_pred_nd = syy_pred[b].detach().cpu().numpy()[mask_np]
            txy_pred_nd = txy_pred[b].detach().cpu().numpy()[mask_np]
            u_gt_nd = u_gt[b].detach().cpu().numpy()[mask_np]
            v_gt_nd = v_gt[b].detach().cpu().numpy()[mask_np]
            sxx_gt_nd = sxx_gt[b].detach().cpu().numpy()[mask_np]
            syy_gt_nd = syy_gt[b].detach().cpu().numpy()[mask_np]
            txy_gt_nd = txy_gt[b].detach().cpu().numpy()[mask_np]

            x_np, y_np, u_pred_np, v_pred_np, sxx_pred_np, syy_pred_np, txy_pred_np = _recover_physical_fields(
                x_nd, y_nd, u_pred_nd, v_pred_nd, sxx_pred_nd, syy_pred_nd, txy_pred_nd, case_params_np
            )
            _, _, u_gt_np, v_gt_np, sxx_gt_np, syy_gt_np, txy_gt_np = _recover_physical_fields(
                x_nd, y_nd, u_gt_nd, v_gt_nd, sxx_gt_nd, syy_gt_nd, txy_gt_nd, case_params_np
            )
            eps_xx_pred_np, eps_yy_pred_np, gamma_xy_pred_np = _recover_physical_strains_from_nd_gradients(
                du_dx_pred_nd, du_dy_pred_nd, dv_dx_pred_nd, dv_dy_pred_nd, case_params_np
            )
            du_dx_gt_np, du_dy_gt_np, dv_dx_gt_np, dv_dy_gt_np = _local_lsq_displacement_gradients(
                x_np, y_np, u_gt_np, v_gt_np
            )
            eps_xx_gt_np = du_dx_gt_np
            eps_yy_gt_np = dv_dy_gt_np
            gamma_xy_gt_np = du_dy_gt_np + dv_dx_gt_np

            section_axial, section_shear, section_moment = _section_resultant_relative_l2(
                x_np, y_np,
                sxx_pred_np, txy_pred_np,
                sxx_gt_np, txy_gt_np,
                case_params_np[4]
            )

            sxx_epsxx_slope_gt = _fit_zero_intercept_slope(eps_xx_gt_np, sxx_gt_np)
            sxx_epsxx_slope_pred = _fit_zero_intercept_slope(eps_xx_pred_np, sxx_gt_np)
            syy_epsyy_slope_gt = _fit_zero_intercept_slope(eps_yy_gt_np, syy_gt_np)
            syy_epsyy_slope_pred = _fit_zero_intercept_slope(eps_yy_pred_np, syy_gt_np)
            txy_gamxy_slope_gt = _fit_zero_intercept_slope(gamma_xy_gt_np, txy_gt_np)
            txy_gamxy_slope_pred = _fit_zero_intercept_slope(gamma_xy_pred_np, txy_gt_np)

            moduli_gt_fit = _fit_plane_stress_moduli(eps_xx_gt_np, eps_yy_gt_np, sxx_gt_np, syy_gt_np)
            moduli_pred_fit = _fit_plane_stress_moduli(eps_xx_pred_np, eps_yy_pred_np, sxx_gt_np, syy_gt_np)
            e_true = float(case_params_np[0])
            nu_true = float(case_params_np[1])
            g_true = e_true / (2.0 * (1.0 + nu_true))
            stress_strain_metrics = {
                'sxx_epsxx_slope_gt': float(sxx_epsxx_slope_gt),
                'sxx_epsxx_slope_pred': float(sxx_epsxx_slope_pred),
                'sxx_epsxx_slope_rel_err_vs_gt': _relative_scalar_error(sxx_epsxx_slope_pred, sxx_epsxx_slope_gt),
                'syy_epsyy_slope_gt': float(syy_epsyy_slope_gt),
                'syy_epsyy_slope_pred': float(syy_epsyy_slope_pred),
                'syy_epsyy_slope_rel_err_vs_gt': _relative_scalar_error(syy_epsyy_slope_pred, syy_epsyy_slope_gt),
                'txy_gamxy_slope_gt': float(txy_gamxy_slope_gt),
                'txy_gamxy_slope_pred': float(txy_gamxy_slope_pred),
                'txy_gamxy_slope_rel_err_vs_gt': _relative_scalar_error(txy_gamxy_slope_pred, txy_gamxy_slope_gt),
                'E_true': e_true,
                'nu_true': nu_true,
                'G_true': g_true,
                'E_gt_fit': moduli_gt_fit['E'],
                'nu_gt_fit': moduli_gt_fit['nu'],
                'G_gt_fit_from_normal': moduli_gt_fit['G_from_fit'],
                'G_gt_fit_from_shear': float(txy_gamxy_slope_gt),
                'E_pred_fit': moduli_pred_fit['E'],
                'nu_pred_fit': moduli_pred_fit['nu'],
                'G_pred_fit_from_normal': moduli_pred_fit['G_from_fit'],
                'G_pred_fit_from_shear': float(txy_gamxy_slope_pred),
                'E_gt_fit_rel_err_vs_true': _relative_scalar_error(moduli_gt_fit['E'], e_true),
                'E_pred_fit_rel_err_vs_true': _relative_scalar_error(moduli_pred_fit['E'], e_true),
                'G_gt_fit_rel_err_vs_true': _relative_scalar_error(txy_gamxy_slope_gt, g_true),
                'G_pred_fit_rel_err_vs_true': _relative_scalar_error(txy_gamxy_slope_pred, g_true),
            }

            case_name = f'case_{case_counter:02d}'
            case_data = {
                'x': x_np,
                'y': y_np,
                'u_pred': u_pred_np,
                'v_pred': v_pred_np,
                'sxx_pred': sxx_pred_np,
                'syy_pred': syy_pred_np,
                'txy_pred': txy_pred_np,
                'u_gt': u_gt_np,
                'v_gt': v_gt_np,
                'sxx_gt': sxx_gt_np,
                'syy_gt': syy_gt_np,
                'txy_gt': txy_gt_np,
                'eps_xx_pred': eps_xx_pred_np,
                'eps_yy_pred': eps_yy_pred_np,
                'gamma_xy_pred': gamma_xy_pred_np,
                'eps_xx_gt': eps_xx_gt_np,
                'eps_yy_gt': eps_yy_gt_np,
                'gamma_xy_gt': gamma_xy_gt_np,
                'stress_strain_metrics': stress_strain_metrics,
                'disp_err': disp_L2[b].detach().cpu().item(),
            }

            _save_case_all_fields(
                case_data['x'], case_data['y'],
                case_data['u_pred'], case_data['v_pred'],
                case_data['sxx_pred'], case_data['syy_pred'], case_data['txy_pred'],
                case_data['u_gt'], case_data['v_gt'],
                case_data['sxx_gt'], case_data['syy_gt'], case_data['txy_gt'],
                case_name=f'{case_name}_all_fields',
                save_dir=save_dir
            )
            _save_case_deformed_fields(case_data, case_name=f'{case_name}_all_fields', save_dir=save_dir)
            _export_case_displacements_to_excel(case_data, case_name=case_name, save_dir=save_dir)
            _save_case_displacement_profiles(case_data, case_name=case_name, save_dir=save_dir)
            _save_case_stress_strain_curves(case_data, case_name=case_name, save_dir=save_dir)

            force_n = float(case_params_np[4])
            height = float(case_params_np[3])
            traction_proxy = force_n / height if height != 0.0 else np.nan
            metric_rows.append({
                'case_id': case_counter,
                'E': float(case_params_np[0]),
                'nu': float(case_params_np[1]),
                'L': float(case_params_np[2]),
                'H': height,
                'F_model_token_N': force_n,
                'q_model_token': traction_proxy,
                'u_l2': float(L2_u[b].detach().cpu().item()),
                'v_l2': float(L2_v[b].detach().cpu().item()),
                'combined_disp_l2': float(disp_L2[b].detach().cpu().item()),
                'sxx_l2': float(L2_sxx[b].detach().cpu().item()),
                'syy_l2': float(L2_syy[b].detach().cpu().item()),
                'txy_l2': float(L2_txy[b].detach().cpu().item()),
                'stress_combined_l2': float(L2_stress_combined[b].detach().cpu().item()),
                'stress_high_vm_q75_l2': float(L2_stress_high[b].detach().cpu().item()),
                'section_axial_load_norm': float(section_axial),
                'section_shear_l2': float(section_shear),
                'section_moment_l2': float(section_moment),
                'sxx_epsxx_slope_gt': float(sxx_epsxx_slope_gt),
                'sxx_epsxx_slope_pred': float(sxx_epsxx_slope_pred),
                'sxx_epsxx_slope_rel_err_vs_gt': _relative_scalar_error(sxx_epsxx_slope_pred, sxx_epsxx_slope_gt),
                'syy_epsyy_slope_gt': float(syy_epsyy_slope_gt),
                'syy_epsyy_slope_pred': float(syy_epsyy_slope_pred),
                'syy_epsyy_slope_rel_err_vs_gt': _relative_scalar_error(syy_epsyy_slope_pred, syy_epsyy_slope_gt),
                'txy_gamxy_slope_gt': float(txy_gamxy_slope_gt),
                'txy_gamxy_slope_pred': float(txy_gamxy_slope_pred),
                'txy_gamxy_slope_rel_err_vs_gt': _relative_scalar_error(txy_gamxy_slope_pred, txy_gamxy_slope_gt),
                'E_true': e_true,
                'G_true': g_true,
                'E_gt_fit': moduli_gt_fit['E'],
                'E_pred_fit': moduli_pred_fit['E'],
                'E_gt_fit_rel_err_vs_true': _relative_scalar_error(moduli_gt_fit['E'], e_true),
                'E_pred_fit_rel_err_vs_true': _relative_scalar_error(moduli_pred_fit['E'], e_true),
                'G_gt_fit_from_shear': float(txy_gamxy_slope_gt),
                'G_pred_fit_from_shear': float(txy_gamxy_slope_pred),
                'G_gt_fit_rel_err_vs_true': _relative_scalar_error(txy_gamxy_slope_gt, g_true),
                'G_pred_fit_rel_err_vs_true': _relative_scalar_error(txy_gamxy_slope_pred, g_true),
            })
            case_counter += 1

    metrics_path = os.path.join(save_dir, 'case_metrics.csv')
    fieldnames = list(metric_rows[0].keys()) if metric_rows else []
    with open(metrics_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)
    print(f'Saved metrics: {metrics_path}')
    _export_metric_rows_to_excel(metric_rows, save_dir=save_dir)

    if metric_rows:
        mean_metrics = {}
        metric_keys = [
            'u_l2',
            'v_l2',
            'combined_disp_l2',
            'sxx_l2',
            'syy_l2',
            'txy_l2',
            'stress_combined_l2',
            'stress_high_vm_q75_l2',
            'section_axial_load_norm',
            'section_shear_l2',
            'section_moment_l2',
            'sxx_epsxx_slope_rel_err_vs_gt',
            'syy_epsyy_slope_rel_err_vs_gt',
            'txy_gamxy_slope_rel_err_vs_gt',
            'E_gt_fit_rel_err_vs_true',
            'E_pred_fit_rel_err_vs_true',
            'G_gt_fit_rel_err_vs_true',
            'G_pred_fit_rel_err_vs_true',
        ]
        for key in metric_keys:
            values = np.asarray([row[key] for row in metric_rows], dtype=np.float64)
            mean_metrics[key] = float(np.nanmean(values))

        summary_path = os.path.join(save_dir, 'external_test_summary.txt')
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write('External cantilever test summary\n')
            f.write('================================\n')
            f.write(f'num_cases: {len(metric_rows)}\n')
            for key, value in mean_metrics.items():
                f.write(f'mean_{key}: {value:.6f}\n')
        print(f'Saved summary: {summary_path}')

    return metric_rows
