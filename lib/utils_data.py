import numpy as np
import scipy.io as sio
import torch


def generate_cantilever_data_loader(args, config):
    """
    Load the cantilever benchmark .mat dataset and reorganize each case into the
    node blocks expected by the PI-GANO cantilever runner:

    1. PDE / interior nodes
    2. traction / right-edge nodes
    3. free / top-bottom edge nodes
    4. clamp / left-edge nodes
    """
    mat_contents = sio.loadmat(r'./data/{}.mat'.format(args.data))
    coords = mat_contents['coords'][:, 0]
    disps = mat_contents['disps'][:, 0]
    stresses = mat_contents['stresses'][:, 0]
    params = mat_contents['params']

    datasize = len(coords)

    max_pde_nodes = 0
    max_par_nodes = 0
    max_bcy_nodes = 0
    max_bcxy_nodes = 0

    for i in range(datasize):
        xy = coords[i]
        _, _, L, H, _ = params[i]

        tol = max(L, H) * 1e-4
        x = xy[:, 0]
        y = xy[:, 1]

        bcxy_mask = (x <= tol)
        bcy_mask = (~bcxy_mask) & ((y >= H / 2 - tol) | (y <= -H / 2 + tol))
        par_mask = (~bcxy_mask) & (~bcy_mask) & (x >= L - tol)
        pde_mask = ~bcxy_mask & ~bcy_mask & ~par_mask

        max_pde_nodes = max(max_pde_nodes, int(np.sum(pde_mask)))
        max_par_nodes = max(max_par_nodes, int(np.sum(par_mask)))
        max_bcy_nodes = max(max_bcy_nodes, int(np.sum(bcy_mask)))
        max_bcxy_nodes = max(max_bcxy_nodes, int(np.sum(bcxy_mask)))

    E_ref = 1.0e11
    q_ref = 2.5e4

    par = []
    for i in range(datasize):
        E, nu, L, H, F = params[i]
        params_vec = np.array(
            [[E / E_ref, nu, H / L, (F / H) / q_ref]],
            dtype=np.float64,
        )
        par.append(params_vec)

    uT = []
    vT = []
    sxxT = []
    syyT = []
    txyT = []
    coorT = []
    parT = []
    par_flagT = []
    flagT = []

    for i in range(datasize):
        xy = coords[i]
        E, _, L, H, F = params[i]
        tol = max(L, H) * 1e-4

        x = xy[:, 0]
        y = xy[:, 1]
        q = F / H
        u_scale = L * q / E
        sigma_scale = q

        xy_nd = xy / L
        u_i = disps[i][:, 0:1] / u_scale
        v_i = disps[i][:, 1:2] / u_scale
        sxx_i = stresses[i][:, 0:1] / sigma_scale
        syy_i = stresses[i][:, 1:2] / sigma_scale
        txy_i = stresses[i][:, 2:3] / sigma_scale

        bcxy_mask = (x <= tol)
        bcy_mask = (~bcxy_mask) & ((y >= H / 2 - tol) | (y <= -H / 2 + tol))
        par_mask = (~bcxy_mask) & (~bcy_mask) & (x >= L - tol)
        pde_mask = ~bcxy_mask & ~bcy_mask & ~par_mask

        bcxy_idx = np.where(bcxy_mask)[0]
        bcy_idx = np.where(bcy_mask)[0]
        par_idx = np.where(par_mask)[0]
        pde_idx = np.where(pde_mask)[0]

        num_pde = len(pde_idx)
        num_par = len(par_idx)
        num_bcy = len(bcy_idx)
        num_bcxy = len(bcxy_idx)

        uT.append(np.concatenate((
            u_i[pde_idx], np.zeros((max_pde_nodes - num_pde, 1)),
            u_i[par_idx], np.zeros((max_par_nodes - num_par, 1)),
            u_i[bcy_idx], np.zeros((max_bcy_nodes - num_bcy, 1)),
            u_i[bcxy_idx], np.zeros((max_bcxy_nodes - num_bcxy, 1)),
        ), 0))

        vT.append(np.concatenate((
            v_i[pde_idx], np.zeros((max_pde_nodes - num_pde, 1)),
            v_i[par_idx], np.zeros((max_par_nodes - num_par, 1)),
            v_i[bcy_idx], np.zeros((max_bcy_nodes - num_bcy, 1)),
            v_i[bcxy_idx], np.zeros((max_bcxy_nodes - num_bcxy, 1)),
        ), 0))

        sxxT.append(np.concatenate((
            sxx_i[pde_idx], np.zeros((max_pde_nodes - num_pde, 1)),
            sxx_i[par_idx], np.zeros((max_par_nodes - num_par, 1)),
            sxx_i[bcy_idx], np.zeros((max_bcy_nodes - num_bcy, 1)),
            sxx_i[bcxy_idx], np.zeros((max_bcxy_nodes - num_bcxy, 1)),
        ), 0))

        syyT.append(np.concatenate((
            syy_i[pde_idx], np.zeros((max_pde_nodes - num_pde, 1)),
            syy_i[par_idx], np.zeros((max_par_nodes - num_par, 1)),
            syy_i[bcy_idx], np.zeros((max_bcy_nodes - num_bcy, 1)),
            syy_i[bcxy_idx], np.zeros((max_bcxy_nodes - num_bcxy, 1)),
        ), 0))

        txyT.append(np.concatenate((
            txy_i[pde_idx], np.zeros((max_pde_nodes - num_pde, 1)),
            txy_i[par_idx], np.zeros((max_par_nodes - num_par, 1)),
            txy_i[bcy_idx], np.zeros((max_bcy_nodes - num_bcy, 1)),
            txy_i[bcxy_idx], np.zeros((max_bcxy_nodes - num_bcxy, 1)),
        ), 0))

        coorp = np.concatenate((
            xy_nd[pde_idx], np.zeros((max_pde_nodes - num_pde, 2)),
            xy_nd[par_idx], np.zeros((max_par_nodes - num_par, 2)),
            xy_nd[bcy_idx], np.zeros((max_bcy_nodes - num_bcy, 2)),
            xy_nd[bcxy_idx], np.zeros((max_bcxy_nodes - num_bcxy, 2)),
        ), 0)
        coorT.append(np.expand_dims(coorp, 0))

        parpv = par[i]
        num_param_tokens = parpv.shape[0]
        max_param_tokens = 1
        parp = np.concatenate((parpv, np.zeros((max_param_tokens - num_param_tokens, 4))), 0)
        par_flag = np.concatenate((np.ones_like(parpv), np.zeros((max_param_tokens - num_param_tokens, 4))), 0)
        parT.append(np.expand_dims(parp, 0))
        par_flagT.append(np.expand_dims(par_flag, 0))

        flagp = np.concatenate((
            np.ones(num_pde), np.zeros(max_pde_nodes - num_pde),
            np.ones(num_par), np.zeros(max_par_nodes - num_par),
            np.ones(num_bcy), np.zeros(max_bcy_nodes - num_bcy),
            np.ones(num_bcxy), np.zeros(max_bcxy_nodes - num_bcxy),
        ), 0)
        flagT.append(np.expand_dims(flagp, 0))

    uT = torch.from_numpy(np.concatenate(tuple(uT), -1).T)
    vT = torch.from_numpy(np.concatenate(tuple(vT), -1).T)
    sxxT = torch.from_numpy(np.concatenate(tuple(sxxT), -1).T)
    syyT = torch.from_numpy(np.concatenate(tuple(syyT), -1).T)
    txyT = torch.from_numpy(np.concatenate(tuple(txyT), -1).T)
    coorT = torch.from_numpy(np.concatenate(tuple(coorT), 0))
    parT = torch.from_numpy(np.concatenate(tuple(parT), 0))
    flagT = torch.from_numpy(np.concatenate(tuple(flagT), 0))
    par_flagT = torch.from_numpy(np.concatenate(tuple(par_flagT), 0)[:, :, 0])
    params_tensor = torch.from_numpy(params).float()

    print(uT.shape, vT.shape, coorT.shape, parT.shape, flagT.shape, par_flagT.shape)

    bar1 = [0, int(0.7 * datasize)]
    bar2 = [int(0.7 * datasize), int(0.8 * datasize)]
    bar3 = [int(0.8 * datasize), datasize]

    train_dataset = torch.utils.data.TensorDataset(
        parT[bar1[0]:bar1[1]], coorT[bar1[0]:bar1[1]],
        uT[bar1[0]:bar1[1]], vT[bar1[0]:bar1[1]],
        sxxT[bar1[0]:bar1[1]], syyT[bar1[0]:bar1[1]], txyT[bar1[0]:bar1[1]],
        params_tensor[bar1[0]:bar1[1]],
        flagT[bar1[0]:bar1[1]], par_flagT[bar1[0]:bar1[1]],
    )
    val_dataset = torch.utils.data.TensorDataset(
        parT[bar2[0]:bar2[1]], coorT[bar2[0]:bar2[1]],
        uT[bar2[0]:bar2[1]], vT[bar2[0]:bar2[1]],
        sxxT[bar2[0]:bar2[1]], syyT[bar2[0]:bar2[1]], txyT[bar2[0]:bar2[1]],
        params_tensor[bar2[0]:bar2[1]],
        flagT[bar2[0]:bar2[1]], par_flagT[bar2[0]:bar2[1]],
    )
    test_dataset = torch.utils.data.TensorDataset(
        parT[bar3[0]:bar3[1]], coorT[bar3[0]:bar3[1]],
        uT[bar3[0]:bar3[1]], vT[bar3[0]:bar3[1]],
        sxxT[bar3[0]:bar3[1]], syyT[bar3[0]:bar3[1]], txyT[bar3[0]:bar3[1]],
        params_tensor[bar3[0]:bar3[1]],
        flagT[bar3[0]:bar3[1]], par_flagT[bar3[0]:bar3[1]],
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config['train']['batchsize'],
        shuffle=True,
    )
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)

    num_nodes_list = (max_pde_nodes, max_bcxy_nodes, max_bcy_nodes, max_par_nodes)
    return train_loader, val_loader, test_loader, num_nodes_list, params_tensor
