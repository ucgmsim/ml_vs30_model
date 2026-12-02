## Advancing Uncertainty Quantification and Feature Selection in Machine-Learning-Based Vs30 Models, with Application to New Zealand

Code repository for the paper. The model is an NGBoost model that predicts a log-normal VS30 distribution from geospatial proxies. The training likelihood includes the VS30 value uncertainty of each site analytically. Data and models will be made available once the paper is submitted.

### Setup

1. Install the package with `uv pip install -e .` (Python 3.12).
2. Set the environment variable `VS30_MODEL_BASE_DATA_DIR` to the data directory. The package does not import without it.

### Pipeline

All commands are Typer CLIs in `ml_vs30_model/scripts/`. Run a script with `--help` to see its commands and options.

1. Build the datasets: `data_cmds.py gen-dataset <data-config> <out.parquet>`, with the data configs in `scripts/configs/data_configs/`.
2. Build the NZ input grid: `gen_nz_input_grid.sh`.
3. Run cross-validation and full training: `model_cmds.py cv-train-ngboost <run-config>` and `model_cmds.py full-train-ngboost <run-config>`.
4. Post-process the full model (test predictions, NZ map, kriging, SHAP): `run_post_full.sh <full-model-dir>`.
5. Generate the paper figures: `gen_paper_figures.sh <out-dir>`. Set the result directories at the top of the script first.

Other commands:

- Feature selection: `model_cmds.py run-feature-selection`.
- Hyperparameter optimisation: `model_cmds.py hp-opt-ngboost`, with `scripts/configs/hp_configs/ngboost.yaml`.
- Q3 value uncertainty calibration: `model_cmds.py q3-sigma-sweep`.

### Run configs

- `ngboost_nzCombined_v4p22.yaml`: the final model.
- `ngboost_nzCombined_v4p22_slope.yaml` and `ngboost_nzCombined_v4p22_noSubRockProxy.yaml`: the feature ablations in the electronic supplement.
