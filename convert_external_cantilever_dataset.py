import argparse
import csv
import os

import numpy as np
import scipy.io as sio


DEFAULT_SOURCE_DIR = os.path.join(
    '..',
    'Cantilever_dataset_downward_centered_generated',
    'results',
)
DEFAULT_OUTPUT_PATH = os.path.join(
    'data',
    'cantileverbeam_external_downward_centered_unit_thickness.mat',
)


def _read_csv_rows(path):
    with open(path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return [row for row in reader if row and any(row.values())]


def _read_manifest(path):
    cases = []
    for row in _read_csv_rows(path):
        if not row.get('case_id'):
            continue
        case = dict(row)
        case['case_id'] = int(float(row['case_id']))
        for key, value in list(case.items()):
            if key == 'case_id' or value in (None, ''):
                continue
            try:
                case[key] = float(value)
            except ValueError:
                case[key] = value
        cases.append(case)
    return sorted(cases, key=lambda item: item['case_id'])


def _read_nodes(path):
    rows = _read_csv_rows(path)
    rows = sorted(rows, key=lambda row: int(float(row['node_id'])))
    node_ids = np.array([int(float(row['node_id'])) for row in rows], dtype=np.int64)
    coords = np.array([[float(row['x']), float(row['y'])] for row in rows], dtype=np.float64)
    disps = np.array([[float(row['u']), float(row['v'])] for row in rows], dtype=np.float64)
    nodal_stresses = None
    if rows and {'sxx', 'syy', 'txy'}.issubset(rows[0].keys()):
        nodal_stresses = np.array(
            [[float(row['sxx']), float(row['syy']), float(row['txy'])] for row in rows],
            dtype=np.float64,
        )
    boundary_labels = None
    if rows and 'boundary_label' in rows[0]:
        boundary_labels = np.array([int(float(row['boundary_label'])) for row in rows], dtype=np.int64)
    return node_ids, coords, disps, nodal_stresses, boundary_labels


def _read_elements(path):
    rows = _read_csv_rows(path)
    rows = sorted(rows, key=lambda row: int(float(row['elem_id'])))
    if not rows:
        return None, None, None

    centroids = None
    if {'xc', 'yc'}.issubset(rows[0].keys()):
        centroids = np.array([[float(row['xc']), float(row['yc'])] for row in rows], dtype=np.float64)

    centroid_stresses = None
    if {'sxx', 'syy', 'txy'}.issubset(rows[0].keys()):
        centroid_stresses = np.array(
            [[float(row['sxx']), float(row['syy']), float(row['txy'])] for row in rows],
            dtype=np.float64,
        )

    connectivity = None
    if {'n1', 'n2', 'n3', 'n4'}.issubset(rows[0].keys()):
        connectivity = np.array(
            [[int(float(row['n1'])), int(float(row['n2'])), int(float(row['n3'])), int(float(row['n4']))] for row in rows],
            dtype=np.int64,
        )

    return centroids, centroid_stresses, connectivity


def _rounded_coord_key(x_value, y_value):
    return (round(float(x_value), 10), round(float(y_value), 10))


def _nearest_bracketing_indices(grid, value):
    upper = int(np.searchsorted(grid, value, side='right'))
    lower = upper - 1
    lower = max(0, min(lower, len(grid) - 2))
    upper = lower + 1
    return lower, upper


def _centroid_stress_to_nodes(coords, centroids, centroid_stresses):
    """Average each element-centroid stress onto its four surrounding nodes."""
    x_grid = np.array(sorted({_rounded_coord_key(x, 0.0)[0] for x in coords[:, 0]}))
    y_grid = np.array(sorted({_rounded_coord_key(0.0, y)[1] for y in coords[:, 1]}))
    coord_to_node = {
        _rounded_coord_key(x, y): idx
        for idx, (x, y) in enumerate(coords)
    }

    stress_sum = np.zeros((coords.shape[0], 3), dtype=np.float64)
    stress_count = np.zeros(coords.shape[0], dtype=np.float64)

    for centroid, stress in zip(centroids, centroid_stresses):
        x_lower, x_upper = _nearest_bracketing_indices(x_grid, centroid[0])
        y_lower, y_upper = _nearest_bracketing_indices(y_grid, centroid[1])
        node_indices = []
        for ix in (x_lower, x_upper):
            for iy in (y_lower, y_upper):
                idx = coord_to_node.get((x_grid[ix], y_grid[iy]))
                if idx is not None:
                    node_indices.append(idx)

        if len(node_indices) != 4:
            distances = np.sum((coords - centroid[None, :]) ** 2, axis=1)
            node_indices = list(np.argsort(distances)[:4])

        for idx in node_indices:
            stress_sum[idx] += stress
            stress_count[idx] += 1.0

    missing = stress_count == 0.0
    if np.any(missing):
        for idx in np.where(missing)[0]:
            distances = np.sum((centroids - coords[idx][None, :]) ** 2, axis=1)
            nearest_element = int(np.argmin(distances))
            stress_sum[idx] = centroid_stresses[nearest_element]
            stress_count[idx] = 1.0

    return stress_sum / stress_count[:, None]


def _force_token_from_traction_value(traction_mag, height, thickness, force_mode):
    traction_mag = abs(float(traction_mag))
    if force_mode == 'total':
        return traction_mag * height * thickness
    if force_mode == 'unit_thickness':
        return traction_mag * height
    raise ValueError(f'Unsupported force mode: {force_mode}')


def _float_from_case(case, key, fallback):
    value = case.get(key)
    if value is None or value == '':
        return float(fallback)
    return float(value)


def _resolve_case_path(source_dir, case_id, suffix):
    for width in (3, 2, 1):
        path = os.path.join(source_dir, f'case_{case_id:0{width}d}_{suffix}.csv')
        if os.path.exists(path):
            return path
    return os.path.join(source_dir, f'case_{case_id:03d}_{suffix}.csv')


def _source_traction_from_case(case):
    for key in ('Fy_Pa', 'q_Pa', 'traction_mag_Pa'):
        value = case.get(key)
        if value not in (None, ''):
            return abs(float(value))

    if case.get('F_N') not in (None, '') and case.get('H_m') not in (None, ''):
        height = float(case['H_m'])
        if abs(height) > 0.0:
            return abs(float(case['F_N'])) / height

    raise ValueError(f'Could not infer traction magnitude from manifest row: {case}')


def _source_load_sign(case):
    for key in ('Fy_Pa', 'q_Pa', 'F_N'):
        value = case.get(key)
        if value not in (None, ''):
            numeric = float(value)
            return -1.0 if numeric < 0.0 else 1.0
    return 1.0


def _target_load_sign(case, sign_mode):
    if sign_mode == 'preserve':
        return _source_load_sign(case)
    if sign_mode == 'positive':
        return 1.0
    if sign_mode == 'negative':
        return -1.0
    raise ValueError(f'Unsupported sign mode: {sign_mode}')


def _center_y_if_needed(coords, height, centroids=None):
    coords = np.array(coords, dtype=np.float64, copy=True)
    centroids_out = None if centroids is None else np.array(centroids, dtype=np.float64, copy=True)

    y_min = float(np.min(coords[:, 1]))
    y_max = float(np.max(coords[:, 1]))
    tol = max(abs(height), 1.0) * 1e-4

    if np.isclose(y_min, 0.0, atol=tol, rtol=0.0) and np.isclose(y_max, height, atol=tol, rtol=0.0):
        shift = 0.5 * height
        coords[:, 1] -= shift
        if centroids_out is not None:
            centroids_out[:, 1] -= shift

    return coords, centroids_out


def _target_traction_for_case(args, out_idx, n_cases, source_traction):
    if args.target_traction_min is None and args.target_traction_max is None:
        return source_traction

    if args.target_traction_min is None or args.target_traction_max is None:
        raise ValueError(
            'Use both --target-traction-min and --target-traction-max, or neither.'
        )

    if n_cases == 1:
        return float(args.target_traction_min)

    return float(args.target_traction_min) + (
        float(args.target_traction_max) - float(args.target_traction_min)
    ) * out_idx / (n_cases - 1)


def convert_dataset(args):
    source_dir = os.path.abspath(args.source_dir)
    output_path = os.path.abspath(args.output_path)
    manifest_path = os.path.join(source_dir, 'cases_manifest.csv')
    cases = _read_manifest(manifest_path)

    coords_cells = np.empty((len(cases), 1), dtype=object)
    disps_cells = np.empty((len(cases), 1), dtype=object)
    stresses_cells = np.empty((len(cases), 1), dtype=object)
    connectivity_cells = np.empty((len(cases), 1), dtype=object)
    boundary_label_cells = np.empty((len(cases), 1), dtype=object)
    params = np.zeros((len(cases), 5), dtype=np.float64)
    source_table = []

    for out_idx, case in enumerate(cases):
        case_id = case['case_id']
        nodes_path = _resolve_case_path(source_dir, case_id, 'nodes')
        elements_path = _resolve_case_path(source_dir, case_id, 'elements')

        _, coords, disps, nodal_stresses, boundary_labels = _read_nodes(nodes_path)
        centroids, centroid_stresses, connectivity = _read_elements(elements_path)
        case_E = _float_from_case(case, 'E_Pa', args.youngs_modulus)
        case_nu = _float_from_case(case, 'nu', args.poisson_ratio)
        case_L = _float_from_case(case, 'L_m', args.length)
        case_H = _float_from_case(case, 'H_m', args.height)
        case_thickness = _float_from_case(case, 'thickness_m', args.thickness)
        coords, centroids = _center_y_if_needed(coords, case_H, centroids)

        source_traction = _source_traction_from_case(case)
        target_traction = _target_traction_for_case(
            args,
            out_idx,
            len(cases),
            source_traction,
        )
        source_sign = _source_load_sign(case)
        target_sign = _target_load_sign(case, args.target_sign)
        signed_source_traction = source_sign * source_traction
        target_signed_traction = target_sign * target_traction
        field_scale = target_signed_traction / (signed_source_traction + 1e-12)
        disps = disps * field_scale
        if nodal_stresses is not None:
            nodal_stresses = nodal_stresses * field_scale
        else:
            centroid_stresses = centroid_stresses * field_scale
            nodal_stresses = _centroid_stress_to_nodes(coords, centroids, centroid_stresses)

        force_token = _force_token_from_traction_value(
            target_signed_traction,
            height=case_H,
            thickness=case_thickness,
            force_mode=args.force_mode,
        )

        coords_cells[out_idx, 0] = coords
        disps_cells[out_idx, 0] = disps
        stresses_cells[out_idx, 0] = nodal_stresses
        connectivity_cells[out_idx, 0] = (
            connectivity if connectivity is not None else np.zeros((0, 4), dtype=np.int64)
        )
        boundary_label_cells[out_idx, 0] = (
            boundary_labels if boundary_labels is not None else np.zeros((coords.shape[0],), dtype=np.int64)
        )
        params[out_idx, :] = [
            case_E,
            case_nu,
            case_L,
            case_H,
            force_token,
        ]
        source_table.append([
            case_id,
            source_traction,
            target_traction,
            field_scale,
            force_token,
            args.force_mode,
            args.target_sign,
        ])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sio.savemat(
        output_path,
        {
            'coords': coords_cells,
            'disps': disps_cells,
            'stresses': stresses_cells,
            'element_connectivity': connectivity_cells,
            'boundary_labels': boundary_label_cells,
            'params': params,
            'N_cases': np.array([[len(cases)]], dtype=np.int32),
            'param_names': np.array(['E', 'nu', 'L', 'H', 'F'], dtype=object),
            'param_units': np.array(['Pa', '-', 'm', 'm', 'model_force_token'], dtype=object),
            'field_names': np.array(['u', 'v', 'sxx', 'syy', 'txy'], dtype=object),
            'source_case_table': np.array(source_table, dtype=object),
        },
    )

    print(f'Converted {len(cases)} cases')
    print(f'Source: {source_dir}')
    print(f'Output: {output_path}')
    print(f'Force-token mode: {args.force_mode}')
    print(f'Target sign mode: {args.target_sign}')
    print(f'Force-token range: {params[:, 4].min():.6g} to {params[:, 4].max():.6g}')
    print(
        'Target traction range: '
        f'{min(row[2] for row in source_table):.6g} to {max(row[2] for row in source_table):.6g}'
    )
    print(f'Nodes per case: {coords_cells[0, 0].shape[0]}')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert external Abaqus cantilever CSV cases into the PI-GANO .mat format.'
    )
    parser.add_argument('--source-dir', default=DEFAULT_SOURCE_DIR)
    parser.add_argument('--output-path', default=DEFAULT_OUTPUT_PATH)
    parser.add_argument('--youngs-modulus', type=float, default=200.0e9)
    parser.add_argument('--poisson-ratio', type=float, default=0.3)
    parser.add_argument('--length', type=float, default=1.0)
    parser.add_argument('--height', type=float, default=0.1)
    parser.add_argument('--thickness', type=float, default=0.01)
    parser.add_argument(
        '--target-traction-min',
        type=float,
        default=None,
        help='Optional lower bound for a rescaled traction sweep in Pa.',
    )
    parser.add_argument(
        '--target-traction-max',
        type=float,
        default=None,
        help='Optional upper bound for a rescaled traction sweep in Pa.',
    )
    parser.add_argument(
        '--force-mode',
        choices=['total', 'unit_thickness'],
        default='unit_thickness',
        help=(
            'total: F = |Fy_Pa| * H * thickness. '
            'unit_thickness: F = |Fy_Pa| * H, matching the model convention q = F / H.'
        ),
    )
    parser.add_argument(
        '--target-sign',
        choices=['preserve', 'positive', 'negative'],
        default='preserve',
        help='Optional sign convention for the converted fields/load direction.',
    )
    return parser.parse_args()


if __name__ == '__main__':
    convert_dataset(parse_args())
