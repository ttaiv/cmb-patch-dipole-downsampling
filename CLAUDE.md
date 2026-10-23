# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

Thesis research code (MNE-Python) testing whether representing each cerebellar cortex "patch" by a single fitted equivalent current dipole ("patch-dipole" source space) improves MEG source localization of the cerebellum compared to the full dense cerebellar source space. Simulated data with real resting-state noise. The pipeline runs one subject at a time (`subject` in `config.py`, overridable with the `SUBJECT` env var; `run_pipeline.sh` loops steps over `subjects.txt` with non-blocking plot backends and per-step logs in `logs/`); so far only `sub-s02y2` has been processed, and the other subjects in `megdata/` (10 in total) are to be run the same way.

## Environment and commands

- Dependencies are managed with `uv` (`pyproject.toml` + `uv.lock`, Python 3.12). MNE is pinned to a specific git commit of mne-python (dev version needed for `source_cov=` in `make_inverse_operator`). `cmb` is the cerebellum modelling package (segmentation, cerebellar surface/source space, visualization).
- Always run everything through `uv run` from the project directory (e.g. `uv run python <script>.py`) so the project's `.venv` is used automatically; never call `.venv/bin/...` directly or use other venvs under `~/dippa`. Recreate the env with `uv sync`.
- There are no tests and no build step. Ruff is a dev dependency; always run it through `uv run` so the project's version is used (not `uvx` or a global install):
  - Format: `uv run ruff format .`
  - Lint: `uv run ruff check .`
- Scripts are written as interactive `# %%` cell notebooks (VS Code / Jupyter style) and contain blocking plotting calls (Qt / pyvista windows). Running a whole script headless may hang on plots; when verifying, run only the relevant logic or import functions from `helpers.py` / `dipole.py`.
- Scripts set `QT_QPA_PLATFORM=xcb` for Wayland compatibility.

## Pipeline

Top-level scripts are run in order for the subject set in `config.py`; each reads the previous step's outputs from disk (see README.md for the canonical list):

1. `make_subject_dirs.py` – creates the subject-specific output directories (derived from the output paths in `config.py`).
2. `fit_ica.py` – 1 Hz high-pass + notch, fits extended-infomax ICA on the resting-state MEG and saves it without exclusions (`ica_file`), plus an HTML report (`ica_report_file`) with automatically detected EOG/ECG candidate components (jaw EMG channel `EMG064` as ECG proxy).
3. `pick_ica_components.py` – manual, interactive, one subject at a time (not for `run_pipeline.sh`): refilters the raw like `fit_ica.py`, pre-marks the auto-detected EOG/ECG candidates, opens the report and `ica.plot_sources` (blocking) to toggle components, then the hand-edited `ica.labels_` cell must cover exactly `ica.exclude` (raises otherwise) before saving to `ica_with_exclude_file` (`<subject>_excluded_ica.fif`).
4. `preprocess_meg.py` – applies the reviewed ICA (`ica_with_exclude_file`) + filtering to the resting-state MEG, splits it into two halves (one half → noise covariance, other half → noise added to simulations), saves the data rank (and excluded ICA components) to JSON.
5. `create_source_space.py` – cortex (`oct6`) + dense cerebellum source space via `cmb`.
6. `make_forward_solutions.py` – one-layer (inverse) and three-layer (simulation ground truth) BEM forwards.
7. `fit_dipoles.py` – for each cerebellar patch, activate it in the one-layer magnetometer forward and fit a position-restricted dipole (`dipole.activate_patch_and_fit_dipole_with_pos_restriction`); saves a list of `PosRestrictedDipoleFitResult` with joblib.
8. `make_dipole_forward.py` – `helpers.convert_to_dipole_source_space` replaces the cerebellum source space with one source per fitted dipole (vertex = dipole location, normal = dipole moment), then builds its forward.
9. `make_inverse_operators.py` – inverse operators for the full and dipole forwards with area-scaled source priors (`source_cov`).
10. `simulate_stc_and_evoked.py` – per-patch ground truth with the three-layer forward (amplitude = vertex area × current density), plus averaged resting-state noise epochs.
11. `calculate_snr.py` – SNR per simulated patch (not in README list; run after step 10).
12. `source_estimate.py` – apply both inverses with every method in `config.methods`, crop to peak, save as h5.
13. `make_result_df.py` – peak-vertex distance to patch center/surface → one parquet per method and source space.
14. `analyze_results.py` – plots and statistics for one subject (outputs in `plots/`, which is not split by subject).
15. `merge_subject_results.py` – concatenates all subjects' result parquets (`subjects.txt`) into `merged_localization_results_file`.
16. `analyze_merged_results.py` – group-level tables, subject-level Wilcoxon tests (dipole vs. full) and figures (saved to `plots/group/`), leaving out `config.excluded_subjects` (currently `sub-s01y1`, whose localization is broken).

`helpers.py` and `dipole.py` are the shared libraries; everything else is a pipeline script.

## Key conventions and pitfalls

- `config.py` is the single source of parameters and all input/output paths. Data lives outside the repo under `/m/nbe/project/cerebmeg/data/dipole_validation` (and `cmb_dir` for CMB atlas data, loaded as the pickled `cerebellum_geo`). Add new outputs to `config.py` rather than hard-coding paths; outputs that vary per inverse method or source space (`"full"` / `"dipole"`) are path functions there (`get_source_estimate_file`, `get_localization_results_file`). `overwrite = False` guards most writes.
- Output layout is `<base>/<stage>/<subject>/...` for every stage (`src`, `meg_processed`, `forward`, `dipole_fit`, `inverse`, `simulation`, `results`), and file names also carry the subject. Scripts don't create these directories (except `source_estimate.py`), so run `make_subject_dirs.py` first for a new subject. Inputs (`megdata/<subject>/`, `freesurfer/<subject>/`) are not created by the pipeline.
- Per-subject inputs: `megdata/<subject>/` holds only `<subject>_ses-01_coreg-transfile.fif` and the raw `<subject>_ses-01_task-restEO_run-01_proc-tsssmctrans_meg.fif` (306 MEG + EOG), for all 10 subjects. `create_source_space.py` writes the `cmb` segmentation and cerebellar mesh into `freesurfer/<subject>/mri` and `surf`.
- Manual per-subject step: after `fit_ica.py`, run `pick_ica_components.py` interactively to choose and label the EOG/ECG components to exclude (`ica_file` has no exclusions; `preprocess_meg.py` reads `ica_with_exclude_file`). The jaw EMG channel `EMG064` is only an ECG proxy, so ECG candidates need checking by eye.
- Source spaces are always `[cortex, cerebellum]`: index 0 is cortex, index 1 is cerebellum. Forward/stc rows are cortex sources followed by cerebellum sources, so cerebellum rows start at `fwd["src"][0]["nuse"]`.
- Patch order vs. source order: the per-patch lists (cerebellum labels, dipole fit results, simulated evokeds, `patch_{i}` files) are in patch/label order, but MNE sorts source-space vertices by vertex number. Anything per-patch mapped onto the dipole forward must be reordered with `np.argsort(dipole_cerebellum_idx)` (see `make_inverse_operators.py`). Getting this wrong silently mismatches areas/priors to sources.
- `mindist` in the forward drops cerebellar sources near the inner skull (61 of ~100k for `sub-s02y2`, no patch emptied). If a patch loses all its sources for a new subject, the patch-restricted fit returns `None` and later steps break; check sources per patch after making the forward.
- Cerebellar patches come from `helpers.get_subsampled_cerebellum_labels(cerebellum_geo, cerebellum_subsampling, ...)`; the subsampling (`"dense"`) must match the source space.
- Units are SI (meters, Am); distances are converted to mm only for printing/plotting.
