# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

Thesis research code (MNE-Python) testing whether representing each cerebellar cortex "patch" by a single fitted equivalent current dipole ("patch-dipole" source space) improves MEG source localization of the cerebellum compared to the full dense cerebellar source space. Simulated data with real resting-state noise. The pipeline runs one subject at a time (`subject` in `config.py`, overridable with the `SUBJECT` env var; `run_pipeline.sh` loops steps over `subjects.txt` with non-blocking plot backends and per-step logs in `logs/<subject>/`); so far only `sub-s02y2` has been processed, and the other subjects in `megdata/` (10 in total) are to be run the same way.

## Environment and commands

- Dependencies are managed with `uv` (`pyproject.toml` + `uv.lock`, Python 3.12). MNE is pinned to a specific git commit of mne-python (dev version needed for `source_cov=` in `make_inverse_operator`). `cmb` is the cerebellum modelling package (segmentation, cerebellar surface/source space, visualization).
- Always run everything through `uv run` from the project directory (e.g. `uv run python <script>.py`) so the project's `.venv` is used automatically; never call `.venv/bin/...` directly or use other venvs under `~/dippa`. Recreate the env with `uv sync`.
- There are no tests and no build step. Ruff is a dev dependency; always run it through `uv run` so the project's version is used (not `uvx` or a global install):
  - Format: `uv run ruff format .`
  - Lint: `uv run ruff check .`
  - Type check: `uv run pyright .`
- Scripts are written as interactive `# %%` cell notebooks (VS Code / Jupyter style) and contain blocking plotting calls (Qt / pyvista windows). Running a whole script headless may hang on plots; when verifying, run only the relevant logic or import functions from `helpers.py` / `dipole.py`.
- Scripts set `QT_QPA_PLATFORM=xcb` for Wayland compatibility.

## Pipeline

Top-level scripts are run in order for the subject set in `config.py`; each reads the previous step's outputs from disk (see README.md for the canonical list):

1. `make_subject_dirs.py` – creates the subject-specific output directories (derived from the output paths in `config.py`).
2. `fit_ica.py` – 1 Hz high-pass + notch, fits extended-infomax ICA on the resting-state MEG and saves it without exclusions (`ica_file`), plus an HTML report (`ica_report_file`) with automatically detected EOG/ECG candidate components (jaw EMG channel `EMG064` as ECG proxy).
3. `pick_ica_components.py` – manual, interactive, one subject at a time (not for `run_pipeline.sh`): refilters the raw like `fit_ica.py`, pre-marks the auto-detected EOG/ECG candidates, opens the report and `ica.plot_sources` (blocking) to toggle components, then the hand-edited `ica.labels_` cell must cover exactly `ica.exclude` (raises otherwise) before saving to `ica_with_exclude_file` (`<subject>_excluded_ica.fif`).
4. `preprocess_meg.py` – applies the reviewed ICA (`ica_with_exclude_file`) + filtering to the resting-state MEG, splits it into two halves (one half → noise covariance, other half → noise added to simulations), saves the data rank (and excluded ICA components) to JSON.
5. `create_source_space.py` – cortex (`oct6`) + cerebellum source spaces via `cmb`, one per subsampling: dense (`simulation_src_file`) and sparse (`inverse_src_file`). Each cerebellar mesh is fitted separately (`cmb.create_cerebellar_surface`), skipping existing ones; the mismatch between the meshes is saved to `cerebellum_mesh_mismatch_file` (JSON).
6. `make_forward_solutions.py` – one-layer forward on the sparse source space (inverse) and three-layer forward on the dense one (simulation ground truth). Only their cortical sources are the same.
7. `fit_dipoles.py` – for each cerebellar patch, activate it in the one-layer (sparse) magnetometer forward and fit a position-restricted dipole (`dipole.activate_patch_and_fit_dipole_with_pos_restriction`); saves a list of `PosRestrictedDipoleFitResult` with joblib.
8. `make_dipole_forward.py` – `helpers.convert_to_dipole_source_space` replaces the cerebellum source space with one source per fitted dipole (vertex = dipole location, normal = dipole moment), then builds its forward.
9. `make_inverse_operators.py` – inverse operators for the full and dipole forwards with area-scaled source priors (`source_cov`).
10. `make_simulation_patches.py` – geodesic distances on the cerebellar sources of the three-layer (dense) forward (`patch_sampling.compute_geodesic_distances`, ~1.5 min), then `patch_sampling.sample_patches` (1000 patches, 7.5 mm radius and center spacing, seed from the subject number); labels are named by their center vertex and saved with joblib to `simulation_patches_file`.
11. `simulate_stc_and_evoked.py` – per-patch ground truth with the three-layer forward (amplitude = vertex area × current density), plus averaged resting-state noise epochs.
12. `source_estimate.py` – apply both inverses with every method in `config.methods`, crop to peak, save as h5.
13. `make_result_df.py` – peak-vertex distance to the simulated (dense) patch center/surface → one parquet per method and source space.
14. `analyze_results.py` – plots and statistics for one subject (outputs in `plots/`, which is not split by subject).
15. `merge_subject_results.py` – concatenates all subjects' result parquets (`subjects.txt`) into `merged_localization_results_file`.
16. `analyze_merged_results.py` – group-level tables, subject-level Wilcoxon tests (dipole vs. full) and figures (PNG and PDF in the `png/` and `pdf/` subdirectories of `config.group_plots_dir`, currently `plots/poisson_group/`) for one error metric (`config.error_metric`, `"seed"` or `"patch"`), leaving out `config.excluded_subjects` (currently none).

`helpers.py`, `dipole.py` and `patch_sampling.py` are the shared libraries; `check_patch_coverage.py` is an interactive check of the Poisson patch coverage; `plot_dipole_fit_results.py` plots the dipole fit goodness of fit (GOF) of all subjects in `subjects.txt` (run after step 7 for every subject; no subject exclusion). Its table of all subjects' fits (`config.dipole_fit_df_file`) is a cache, remade when its subjects differ from `subjects.txt`, a fit file is newer or `overwrite` is set; figures go to the `png/` and `pdf/` subdirectories of `config.dipole_fit_plots_dir` (`plots/dipole_fit/`). Everything else is a pipeline script. `calculate_snr.py` (SNR per simulated patch) is not currently part of the pipeline: don't run it as a step or include it in pipeline runs. It loads all simulated and clean evokeds at once (~15 GB for 1000 patches).

## Key conventions and pitfalls

- `config.py` is the single source of parameters and all input/output paths. Data lives outside the repo under `/m/nbe/project/cerebmeg/data/dipole_validation` (and `cmb_dir` for CMB atlas data, loaded as the pickled `cerebellum_geo`). Add new outputs to `config.py` rather than hard-coding paths; outputs that vary per inverse method or source space (`"full"` / `"dipole"`) are path functions there (`get_source_estimate_file`, `get_localization_results_file`). `overwrite = False` guards most writes.
- Output layout is `<base>/<stage>/<subject>/...` for every stage (`src`, `meg_processed`, `forward`, `dipole_fit`, `inverse`, `simulation`, `results`), and file names also carry the subject. Scripts don't create these directories (except `source_estimate.py`), so run `make_subject_dirs.py` first for a new subject. Inputs (`megdata/<subject>/`, `freesurfer/<subject>/`) are not created by the pipeline.
- Per-subject inputs: `megdata/<subject>/` holds only `<subject>_ses-01_coreg-transfile.fif` and the raw `<subject>_ses-01_task-restEO_run-01_proc-tsssmctrans_meg.fif` (306 MEG + EOG), for all 10 subjects. `create_source_space.py` writes the `cmb` segmentation and cerebellar mesh into `freesurfer/<subject>/mri` and `surf`.
- Manual per-subject step: after `fit_ica.py`, run `pick_ica_components.py` interactively to choose and label the EOG/ECG components to exclude (`ica_file` has no exclusions; `preprocess_meg.py` reads `ica_with_exclude_file`). The jaw EMG channel `EMG064` is only an ECG proxy, so ECG candidates need checking by eye.
- Source spaces are always `[cortex, cerebellum]`: index 0 is cortex, index 1 is cerebellum. Forward/stc rows are cortex sources followed by cerebellum sources, so cerebellum rows start at `fwd["src"][0]["nuse"]`.
- Patch order vs. source order: the per-patch lists (cerebellum labels, dipole fit results, simulated evokeds, `patch_{i}` files) are in patch/label order, but MNE sorts source-space vertices by vertex number. Anything per-patch mapped onto the dipole forward must be reordered with `np.argsort(dipole_cerebellum_idx)` (see `make_inverse_operators.py`). Getting this wrong silently mismatches areas/priors to sources.
- `mindist` in the forward drops cerebellar sources near the inner skull (for `sub-s02y2` ~200 of ~100k dense and ~110 of ~50k sparse sources, worst patch keeps 73%; sparse patches are about half the size, as small as 21 sources). If a patch loses all its sources for a new subject, the patch-restricted fit returns `None` and later steps break; check sources per patch after making the forward.
- Simulate dense, estimate sparse: `config.simulation_cerebellum_subsampling = "dense"` (three-layer forward, simulated patches, ground truth in evaluation) and `config.inverse_cerebellum_subsampling = "sparse"` (one-layer forward, dipole fits, dipole and full inverses). The `"full"` source space in results means cortex + sparse cerebellum.
- The dense and sparse cerebellar meshes are fitted separately on purpose: the ANTs atlas registration isn't reproducible between runs, so the inverse mesh has a small geometry error relative to the ground truth (for `sub-s02y2`, median ~0.4 mm and max ~4 mm between corresponding vertices), which keeps the simulation more realistic. Sparse vertices therefore do not coincide with dense ones. Treat the saved `freesurfer/<subject>/surf/cerebellum_*.white` meshes as fixed inputs: refitting one gives a different mesh and invalidates everything downstream (the dense mesh also underlies the simulations).
- Cerebellar patches come from `helpers.get_subsampled_cerebellum_labels(cerebellum_geo, subsampling, ...)`. Both subsamplings have the same 815 patches in the same order, but label vertices are indices into that subsampling's own mesh, so a label must only be used with a source space of the same subsampling (e.g. dense labels with `forward_3_layer_file`, sparse labels with `forward_1_layer_file` and the dipole template).
- Two patch sets: the CMB atlas patches (815, same for every subject) define the patch-dipole source space (steps 7–9, sparse labels). The patches simulated as ground truth (steps 10–16) are per-subject Poisson disc patches (overlapping, ~84% coverage, `patch_idx` does not correspond across subjects), sampled on the cerebellar sources of `forward_3_layer_file`, so they index the dense simulation mesh; load them with `joblib.load(simulation_patches_file)`. Simulation and result outputs go to a `poisson/` subdirectory of the simulation and results paths (group plots go to the `png/` and `pdf/` subdirectories of `config.group_plots_dir`, currently `plots/poisson_group/`).
- Every subject's dense and sparse cerebellar meshes have the CMB atlas topology of their subsampling (same vertex numbering and triangles), which is why CMB labels and lobules apply to every subject. The atlas mesh itself (`cerebellum_geo["dw_data"]["dense_verts"]`) is not in mm.
- `mne.add_source_space_distances` needs a dense `nuse × nuse` array (~40 GB for the dense cerebellum); use `patch_sampling.compute_geodesic_distances`, which gives the same sparse `src["dist"]`. Sparse `dist` does not store the diagonal (distance 0).
- Units are SI (meters, Am); distances are converted to mm only for printing/plotting. Exceptions: `mindist` and the Poisson patch radius/spacing are given in mm in `config.py` (`patch_sampling` converts them).

## Scope discipline

- Do ONLY what was asked. Do not add helpers, flags (e.g. overwrite=True, registration_caching=True), config files (e.g. pyright config), or caching wrappers unless I request them. Suggest them in text instead.
- Do not run builds, doc builds, or long pipeline runs unless I ask. Ask first if you think one is needed.
