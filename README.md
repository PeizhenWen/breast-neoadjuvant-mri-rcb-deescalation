# Longitudinal Breast MRI Calibration and Residual Invasive Cancer Risk for Omitting Surgery After Neoadjuvant Therapy

Statistical analysis pipeline, visualization scripts, and aggregate numeric summaries supporting the study above, constructed from publicly available data sources.

## Contents

### `code/`
- `code/01_full_analysis_pipeline.py`
- `code/03_generate_figures.py`
- `code/download_full_imaging.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/deduplication_audit.csv`
- `results/duke_combat_feature_shift.csv`
- `results/duke_ge_to_siemens_preds.csv`
- `results/duke_nact_external_preds.csv`
- `results/duke_nact_survival_plot_data.csv`
- `results/duke_survival_plot_data.csv`
- `results/ispy1_external_t3_preds.csv`
- `results/ispy1_full_survival_plot_data.csv`
- `results/ispy1_survival_plot_data.csv`
- `results/ispy2_longitudinal_oof_preds.csv`
- `results/master_results.json`
- `results/nact_pilot_survival_plot_data.csv`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
