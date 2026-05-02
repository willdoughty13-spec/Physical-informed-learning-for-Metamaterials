RUN30_CHECKPOINT = './res/saved_models/best_model_vary_bound_cantileverbeam_DG_GANO_e77635734c.pkl'
RUN35_CHECKPOINT = './res/saved_models/best_model_vary_bound_cantileverbeam_DG_GANO_16a9da6fe1.pkl'
RUN36_CHECKPOINT = './res/saved_models/best_model_vary_bound_cantileverbeam_DG_GANO_de1628828a.pkl'


CANTILEVER_RUN_PRESETS = {
    '30': {
        'label': 'Run 30',
        'description': 'Node awareness only, without hard kinematic constraints',
        'kinematic_mode': 'none',
        'node_feature_mode': 'node_type',
        'checkpoint_override': RUN30_CHECKPOINT,
        'test_save_dir': 'plots run 30 test',
        'external_test_save_dir': 'plots external run 30',
    },
    '35': {
        'label': 'Run 35',
        'description': 'Clamp-edge hard constraint only',
        'kinematic_mode': 'clamp_x_zero',
        'node_feature_mode': 'none',
        'checkpoint_override': RUN35_CHECKPOINT,
        'test_save_dir': 'plots run 35 test',
        'external_test_save_dir': 'plots external run 35',
    },
    '36': {
        'label': 'Run 36',
        'description': 'Clamp-edge and neutral-axis hard constraints',
        'kinematic_mode': 'clamp_axis_zero',
        'node_feature_mode': 'none',
        'checkpoint_override': RUN36_CHECKPOINT,
        'test_save_dir': 'plots run 36 test',
        'external_test_save_dir': 'plots external run 36',
    },
}


CANTILEVER_VARIANT_ALIASES = {
    'node_awareness': '30',
    'clamp_edge': '35',
    'clamp_edge_neutral_axis': '36',
}


def resolve_cantilever_run_id(run_id=None, variant=None):
    variant_run_id = None
    if variant is not None:
        if variant not in CANTILEVER_VARIANT_ALIASES:
            valid = ', '.join(sorted(CANTILEVER_VARIANT_ALIASES))
            raise ValueError(f'Unsupported cantilever variant: {variant}. Valid choices: {valid}')
        variant_run_id = CANTILEVER_VARIANT_ALIASES[variant]

    if run_id is not None and variant_run_id is not None and run_id != variant_run_id:
        raise ValueError(
            f'Conflicting cantilever preset selection: run_id={run_id} does not match variant={variant}.'
        )

    return run_id or variant_run_id or '35'


def get_cantilever_run_preset(run_id):
    if run_id not in CANTILEVER_RUN_PRESETS:
        valid = ', '.join(sorted(CANTILEVER_RUN_PRESETS))
        raise ValueError(f'Unsupported cantilever run preset: {run_id}. Valid choices: {valid}')
    return dict(CANTILEVER_RUN_PRESETS[run_id])


def apply_cantilever_run_preset(config, run_id):
    preset = get_cantilever_run_preset(run_id)
    config.setdefault('model', {})
    config.setdefault('paths', {})
    config['model']['kinematic_mode'] = preset['kinematic_mode']
    config['model']['node_feature_mode'] = preset.get('node_feature_mode', 'none')
    config['paths']['checkpoint_override'] = preset['checkpoint_override']
    return preset
