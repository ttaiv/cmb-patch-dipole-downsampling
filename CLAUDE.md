# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

Thesis research code (MNE-Python) testing whether representing each cerebellar cortex "patch" by a single fitted equivalent current dipole ("patch-dipole" source space) improves MEG source localization of the cerebellum compared to the full dense cerebellar source space. Single subject (`sub-s02y2`), simulated data with real resting-state noise.

## Environment and commands

- Dependencies are managed with `uv` (`pyproject.toml` + `uv.lock`, Python 3.12). MNE is pinned to a specific git commit of mne-python (dev version needed for `source_cov=` in `make_inverse_operator`). `cmb` is the cerebellum modelling package (segmentation, cerebellar surface/source space, visualization).
- Always run everything through `uv run` from the project directory (e.g. `uv run python <script>.py`) so the project's `.venv` is used automatically; never call `.venv/bin/...` directly or use other venvs under `~/dippa`. Recreate the env with `uv sync`.
- There are no tests and no build step. Ruff is a dev dependency; always run it through `uv run` so the project's version is used (not `uvx` or a global install):
  - Format: `uv run ruff format .`
  - Lint: `uv run ruff check .`
- Scripts are written as interactive `# %%` cell notebooks (VS Code / Jupyter style) and contain blocking plotting calls (Qt / pyvista windows). Running a whole script headless may hang on plots; when verifying, run only the relevant logic or import functions from `helpers.py` / `dipole.py`.
- Scripts set `QT_QPA_PLATFORM=xcb` for Wayland compatibility.

## Pipeline

Top-level scripts are run in order; each reads the previous step's outputs from disk (see README.md for the canonical list):

1. `preprocess_meg.py` – ICA + filtering of resting-state MEG, split into two halves (one half → noise covariance, other half → noise added to simulations), saves the data rank to JSON.
2. `create_source_space.py` – cortex (`oct6`) + dense cerebellum source space via `cmb`.
3. `make_forward_solutions.py` – one-layer (inverse) and three-layer (simulation ground truth) BEM forwards.
4. `fit_dipoles.py` – for each cerebellar patch, activate it in the one-layer magnetometer forward and fit a position-restricted dipole (`dipole.activate_patch_and_fit_dipole_with_pos_restriction`); saves a list of `PosRestrictedDipoleFitResult` with joblib.
5. `make_dipole_forward.py` – `helpers.convert_to_dipole_source_space` replaces the cerebellum source space with one source per fitted dipole (vertex = dipole location, normal = dipole moment), then builds its forward.
6. `make_inverse_operators.py` – inverse operators for the full and dipole forwards with area-scaled source priors (`source_cov`).
7. `simulate_stc_and_evoked.py` – per-patch ground truth with the three-layer forward (amplitude = vertex area × current density), plus averaged resting-state noise epochs.
8. `calculate_snr.py` – SNR per simulated patch (not in README list; run after step 7).
9. `source_estimate.py` – apply both inverses with every method in `config.methods`, crop to peak, save as h5.
10. `make_result_df.py` – peak-vertex distance to patch center/surface → one parquet per method and source space.
11. `analyze_results.py` – plots and statistics (outputs in `plots/`).

`helpers.py` and `dipole.py` are the shared libraries; everything else is a pipeline script.

## Key conventions and pitfalls

- `config.py` is the single source of parameters and all input/output paths. Data lives outside the repo under `/m/nbe/project/cerebmeg/data/dipole_validation` (and `cmb_dir` for CMB atlas data, loaded as the pickled `cerebellum_geo`). Add new outputs to `config.py` rather than hard-coding paths; outputs that vary per inverse method or source space (`"full"` / `"dipole"`) are path functions there (`source_estimate_file`, `localization_results_file`). `overwrite = False` guards most writes.
- Source spaces are always `[cortex, cerebellum]`: index 0 is cortex, index 1 is cerebellum. Forward/stc rows are cortex sources followed by cerebellum sources, so cerebellum rows start at `fwd["src"][0]["nuse"]`.
- Patch order vs. source order: the per-patch lists (cerebellum labels, dipole fit results, simulated evokeds, `patch_{i}` files) are in patch/label order, but MNE sorts source-space vertices by vertex number. Anything per-patch mapped onto the dipole forward must be reordered with `np.argsort(dipole_cerebellum_idx)` (see `make_inverse_operators.py`). Getting this wrong silently mismatches areas/priors to sources.
- Cerebellar patches come from `helpers.get_subsampled_cerebellum_labels(cerebellum_geo, cerebellum_subsampling, ...)`; the subsampling (`"dense"`) must match the source space.
- Units are SI (meters, Am); distances are converted to mm only for printing/plotting.
