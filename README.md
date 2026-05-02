# PI-GANO Cantilever Model Benchmark

Authors: Emmanuel Braimah, Will Doughty

This repository contains a cantilever-beam benchmark built on the original [Physics-Informed Geometry-Aware Neural Operator (PI-GANO)](https://www.sciencedirect.com/science/article/pii/S0045782524007941?via%3Dihub) framework. The benchmark studies a 2D cantilever beam in static linear elasticity with variable geometry, material properties, and load magnitudes.

This project aims to test the plausibility of extending the PI-GANO framework to a new structural mechanics case. In this benchmark, the learned operator maps case-level problem information and geometry to displacement fields, and stress fields are recovered from the predicted displacement response.

The original PI-GANO repository can be found here: [PI-GANO](https://github.com/WeihengZ/PI-GANO).

## Overview

This repository contains only the cantilever benchmark code path.

If you are interested in using the released cantilever benchmark assets, please refer to the **User mode** section. If you want to inspect, reproduce, or refine the released benchmark implementation, please refer to the **Developer mode** section.

This cantilever benchmark is considered closed from a model-development standpoint. Future changes to this repository should be treated as refinement, packaging, reproduction, or documentation work rather than continuation of the original benchmark-discovery phase.

## User mode

If you want to reproduce the released cantilever benchmark, please first download the [dataset folder](https://drive.google.com/drive/folders/1Hj_lAEmkvqB3Jhm6StDIBZQkH9XJNVho) into the folder named `data`, and download the [trained model folder](https://drive.google.com/drive/folders/1yFYpf1AeVjkOxqy6YMEDiVdf0391HVQS) into the folder named `res/saved_models`.

After preparing all the data and trained models, install the required Python packages by

```bash
pip install -r requirements.txt
```

The cantilever benchmark uses a unified runner:

```bash
python PINO_cantilever_training.py --phase <train|test|evaluate> --variant <node_awareness|clamp_edge|clamp_edge_neutral_axis> --data <dataset_name> --geo_node vary_bound
```

Complete execution commands for the released benchmark variants are:

Held-out testing split of the main cantilever dataset:

```bash
python PINO_cantilever_training.py --phase test --variant node_awareness --data cantileverbeam_DG --geo_node vary_bound
python PINO_cantilever_training.py --phase test --variant clamp_edge --data cantileverbeam_DG --geo_node vary_bound
python PINO_cantilever_training.py --phase test --variant clamp_edge_neutral_axis --data cantileverbeam_DG --geo_node vary_bound
```

Launch / resume training on the main cantilever dataset:

```bash
python PINO_cantilever_training.py --phase train --variant node_awareness --data cantileverbeam_DG --geo_node vary_bound
python PINO_cantilever_training.py --phase train --variant clamp_edge --data cantileverbeam_DG --geo_node vary_bound
python PINO_cantilever_training.py --phase train --variant clamp_edge_neutral_axis --data cantileverbeam_DG --geo_node vary_bound
```

Important note on `train`:

- if a matching checkpoint for the selected variant already exists in `res/saved_models`, the runner will resume from that checkpoint automatically
- if you want a true fresh start, move or rename the matching checkpoint before launching `--phase train`

External evaluation on the released "new cases" dataset:

```bash
python PINO_cantilever_training.py --phase evaluate --variant node_awareness --data cantileverbeam_external_new_cases_training_sign --geo_node vary_bound
python PINO_cantilever_training.py --phase evaluate --variant clamp_edge --data cantileverbeam_external_new_cases_training_sign --geo_node vary_bound
python PINO_cantilever_training.py --phase evaluate --variant clamp_edge_neutral_axis --data cantileverbeam_external_new_cases_training_sign --geo_node vary_bound
```

The released benchmark variants are:

- `node_awareness`: run-30 node-awareness checkpoint, without hard kinematic constraints
- `clamp_edge`: run-35 benchmark release with clamp-edge hard constraint only
- `clamp_edge_neutral_axis`: run-36 benchmark release with clamp-edge and neutral-axis hard constraints

By default:

- `train` and `test` use the main benchmark dataset `cantileverbeam_DG`
- `test` evaluates the held-out split of the main benchmark dataset
- `evaluate` is intended for external evaluation datasets

For the finalized released benchmark, `clamp_edge` is the primary recommended baseline.

## Repository layout

- `PINO_cantilever_training.py`: unified `train`, `test`, and `evaluate` entry point
- `PINO_cantilever_external_test.py`: compatibility entry point for external evaluation
- `convert_external_cantilever_dataset.py`: converts external CSV cases into the `.mat` format expected by the model
- `lib/model_cantilever.py`: cantilever PI-GANO architecture
- `lib/utils_cantilever_train.py`: training, testing, plotting, and metrics
- `lib/utils_data.py`: cantilever dataset loader only
- `lib/utils_losses.py`: cantilever physics and boundary-condition losses only
- `lib/cantilever_run_presets.py`: released variant routing for Run 30 / 35 / 36

## Developer mode

This repository is user-friendly for inspecting and refining the released cantilever benchmark. If you want to work with the released variants:

- use `lib/cantilever_run_presets.py` to switch between released benchmark presets and checkpoint routes
- use `lib/model_cantilever.py` to inspect the active cantilever model definition
- use `lib/utils_cantilever_train.py` to inspect the training, testing, evaluation, plotting, and metric utilities
- use `PINO_cantilever_training.py` as the primary entry point for `train`, `test`, and `evaluate`

The helper script `PINO_cantilever_external_test.py` is retained for compatibility, but the unified workflow should go through `PINO_cantilever_training.py`.


**If you think that the work of the PI-GANO framework is useful in your research, please consider citing the original paper in your manuscript:**

```bibtex
@article{zhong2025physics,
  title={Physics-Informed Geometry-Aware Neural Operator},
  author={Zhong, Weiheng and Meidani, Hadi},
  journal={Computer Methods in Applied Mechanics and Engineering},
  volume={434},
  pages={117540},
  year={2025},
  publisher={Elsevier}
}
```
