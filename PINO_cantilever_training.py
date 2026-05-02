import argparse
import os

import torch

from lib.cantilever_run_presets import apply_cantilever_run_preset, resolve_cantilever_run_id
from lib.model_cantilever import GANO_cantilever
from lib.utils_cantilever_train import (
    get_cantilever_checkpoint_path,
    test,
    test_all_cases,
    train,
)
from lib.utils_data import generate_cantilever_data_loader

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
os.environ['TORCH_USE_CUDA_DSA'] = "1"

DEFAULT_TRAIN_TEST_DATASET = 'cantileverbeam_DG'
DEFAULT_EVALUATE_DATASET = 'cantileverbeam_external_new_cases_training_sign'


def parse_args():
    parser = argparse.ArgumentParser(description='Unified cantilever PI-GANO runner')
    parser.add_argument('--phase', type=str, default='train', choices=['train', 'test', 'evaluate'])
    parser.add_argument('--data', type=str, default=None)
    parser.add_argument('--model', type=str, default='GANO')
    parser.add_argument('--geo_node', type=str, default='vary_bound',
                        choices=['vary_bound', 'all_bound', 'all_domain'])
    parser.add_argument('--run-id', type=str, default=None, choices=['30', '35', '36'])
    parser.add_argument('--variant', type=str, default=None,
                        choices=['node_awareness', 'clamp_edge', 'clamp_edge_neutral_axis'])
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--save-dir', type=str, default=None)
    return parser.parse_args()


def build_default_config():
    return {
        'train': {
            'batchsize': 20,
            'base_lr': 1e-4,
            'epochs': 2000,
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


def resolve_phase_dataset(phase, dataset_name):
    if dataset_name:
        return dataset_name
    if phase == 'evaluate':
        return DEFAULT_EVALUATE_DATASET
    return DEFAULT_TRAIN_TEST_DATASET


def _dataset_label(dataset_name):
    label = dataset_name
    for prefix in ('cantileverbeam_external_', 'cantileverbeam_'):
        if label.startswith(prefix):
            label = label[len(prefix):]
            break
    return label.replace('_', ' ').strip()


def default_save_dir(phase, preset, dataset_name):
    if phase == 'evaluate':
        label = _dataset_label(dataset_name)
        return f"{preset['external_test_save_dir']} {label}".strip()
    return preset['test_save_dir']


def load_checkpoint_for_inference(model, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f'Checkpoint not found for the current configuration: {checkpoint_path}. '
            'Train this exact configuration first or restore its matching checkpoint.'
        )

    try:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise RuntimeError(
            f'Checkpoint at {checkpoint_path} is incompatible with the current model configuration. '
            'Use a checkpoint produced by this architecture or train from scratch first.'
        ) from exc

    model = model.to(device)
    model.eval()
    return model


def main():
    args = parse_args()
    args.run_id = resolve_cantilever_run_id(args.run_id, args.variant)
    args.data = resolve_phase_dataset(args.phase, args.data)

    config = build_default_config()
    preset = apply_cantilever_run_preset(config, args.run_id)
    if args.checkpoint:
        config['paths']['checkpoint_override'] = args.checkpoint

    save_dir = args.save_dir or default_save_dir(args.phase, preset, args.data)

    print('Cantilever PI-GANO runner')
    print('  Phase:                     ', args.phase)
    print('  Dataset:                   ', args.data)
    print('  Model:                     ', args.model)
    print('  Geometry node mode:        ', args.geo_node)
    print('  Cantilever run preset:     ', args.run_id)
    print('  Preset description:        ', preset['description'])
    if preset.get('notes'):
        print('  Preset note:               ', preset['notes'])
    print('  Kinematic mode:            ', config['model']['kinematic_mode'])
    print('  Node feature mode:         ', config['model']['node_feature_mode'])
    print('  Save directory:            ', save_dir)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print('  Device:                    ', device)

    if args.model != 'GANO':
        raise ValueError(f'Unsupported model type: {args.model}')

    model = GANO_cantilever(config)
    train_loader, val_loader, test_loader, num_nodes_list, params = generate_cantilever_data_loader(args, config)
    checkpoint_path = get_cantilever_checkpoint_path(args, config)
    print('  Checkpoint:                ', checkpoint_path)

    if args.phase == 'train':
        train(
            args,
            config,
            model,
            device,
            (train_loader, val_loader, test_loader),
            num_nodes_list,
            params,
            save_dir=save_dir,
        )
        return

    model = load_checkpoint_for_inference(model, checkpoint_path, device)

    if args.phase == 'test':
        test(
            model,
            test_loader,
            args,
            device,
            num_nodes_list,
            save_dir=save_dir,
        )
        return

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
