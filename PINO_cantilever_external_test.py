import argparse
import os

import torch

from lib.cantilever_run_presets import apply_cantilever_run_preset, resolve_cantilever_run_id
from lib.model_cantilever import GANO_cantilever
from lib.utils_cantilever_train import test_all_cases
from lib.utils_data import generate_cantilever_data_loader

DEFAULT_EVALUATE_DATASET = 'cantileverbeam_external_new_cases_training_sign'


def parse_args():
    parser = argparse.ArgumentParser(description='External cantilever test settings')
    parser.add_argument('--data', type=str, default=DEFAULT_EVALUATE_DATASET)
    parser.add_argument('--model', type=str, default='GANO')
    parser.add_argument('--geo_node', type=str, default='vary_bound',
                        choices=['vary_bound', 'all_bound', 'all_domain'])
    parser.add_argument('--run-id', type=str, default=None, choices=['30', '35', '36'])
    parser.add_argument('--variant', type=str, default=None,
                        choices=['node_awareness', 'clamp_edge', 'clamp_edge_neutral_axis'])
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--save-dir', type=str, default=None)
    return parser.parse_args()


def _dataset_label(dataset_name):
    label = dataset_name
    for prefix in ('cantileverbeam_external_', 'cantileverbeam_'):
        if label.startswith(prefix):
            label = label[len(prefix):]
            break
    return label.replace('_', ' ').strip()


def main():
    args = parse_args()
    args.run_id = resolve_cantilever_run_id(args.run_id, args.variant)
    mat_path = os.path.join('data', f'{args.data}.mat')
    if not os.path.exists(mat_path):
        raise FileNotFoundError(
            f'External dataset not found: {mat_path}. '
            'Run convert_external_cantilever_dataset.py first.'
        )

    config = {
        'train': {
            'batchsize': 20,
            'base_lr': 1e-4,
            'epochs': 0,
            'visual_freq': 5,
            'coor_sampling_freq': 1,
            'coor_sampling_size': 500,
            'weight_data': 1.0,
            'weight_pde': 1e-6,
            'weight_traction': 1.0,
            'weight_free': 1.0,
            'weight_clamp': 1.0,
            'weight_symmetry': 0.0,
        },
        'model': {
            'fc_dim': 64,
            'N_layer': 3,
            'kinematic_mode': 'clamp_x_zero',
            'node_feature_mode': 'none',
        },
        'scaling': {
            'field_mode': 'nondim',
            'parameter_mode': 'normalized',
        },
        'paths': {},
    }

    preset = apply_cantilever_run_preset(config, args.run_id)
    if args.checkpoint:
        config['paths']['checkpoint_override'] = args.checkpoint
    checkpoint_path = config['paths']['checkpoint_override']
    save_dir = args.save_dir or f"{preset['external_test_save_dir']} {_dataset_label(args.data)}".strip()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('External cantilever test')
    print('Using dataset:', args.data)
    print('Using cantilever run preset:', args.run_id)
    print('Preset description:', preset['description'])
    if preset.get('notes'):
        print('Preset note:', preset['notes'])
    print('Using checkpoint:', checkpoint_path)
    print('Using device:', device)

    if args.model != 'GANO':
        raise ValueError(f'Unsupported model type: {args.model}')

    model = GANO_cantilever(config)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()

    train_loader, val_loader, test_loader, num_nodes_list, _ = generate_cantilever_data_loader(args, config)
    full_dataset = torch.utils.data.ConcatDataset([
        train_loader.dataset,
        val_loader.dataset,
        test_loader.dataset,
    ])
    full_loader = torch.utils.data.DataLoader(full_dataset, batch_size=1, shuffle=False)

    test_all_cases(
        model,
        full_loader,
        args,
        device,
        num_nodes_list,
        save_dir=save_dir,
    )


if __name__ == '__main__':
    main()
