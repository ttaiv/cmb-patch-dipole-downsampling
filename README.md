# CMB patch-dipole downsampling

This repository contains code related to my master's thesis "Improved MEG source estimation tools for the cerebellum".
The contents include

- Implementation of a patch-dipole downsampling method for the cerebellar source space (based on fitting dipoles to MEG field
patterns obtained by simulating cerebellar patch activations)
- MEG source estimation pipeline that was used to validate the functionality of downsampled cerebellar source space (simulated ground truth patch activations)
- Smaller MEG source estimation pipeline used to replicate cerebellar source estimates from another study using both full and
patch-dipole downsampled source spaces.

# Correct order to run the scripts

1. `make_subject_dirs.py` - Create the subject specific output directories (set `subject` in `config.py` first).
2. `fit_ica.py` - Fit ICA to the resting-state MEG data and create a report of the automatically detected EOG/ECG components for visual inspection.
3. `pick_ica_components.py` - Run interactively for one subject at a time (set `subject` in `config.py`). Inspect the ICA report and sources, select and label the EOG/ECG components to exclude and save the ICA with the exclusions.
4. `preprocess_meg.py` - Preprocess the resting-state MEG data and split into two.
5. `create_source_space.py` - Create source spaces that contain the cerebellum: dense for the simulations and sparse for the source estimation. The two cerebellar meshes are fitted separately, so they differ slightly; the mismatch is saved to `src/<subject>/<subject>_cerebellum_mesh_mismatch.json`.
6. `make_forward_solutions.py` - Create the one-layer forward solution (sparse cerebellum, for the inverses) and the three-layer forward solution (dense cerebellum, for the simulations).
7. `fit_dipoles.py` - Fit dipoles to represent each patch of the cerebellum using the one-layer forward solution.
8. `make_dipole_forward.py` - Create one-layer forward solution where cerebellum is represented by fitted dipoles (patch-dipole forward).
9. `make_inverse_operators.py` - Create inverse operators with area scaled priors for normal one-layer and patch-dipole forward solutions.
10. `make_simulation_patches.py` - Sample the Poisson disc simulation patches of the subject (see below).
11. `simulate_stc_and_evoked.py` - Simulate source time courses and evoked responses for each simulation patch with noise added from the resting state MEG.
12. `source_estimate.py` - Estimate source time courses from simulated data with the normal one-layer and patch-dipole forward solutions.
13. `make_result_df.py` - Create a dataframe with the results of the source estimation (compute distance between estimated peak and patch center).
14. `analyze_results.py` - Analyze the results of the source estimation.
15. `merge_subject_results.py` - Merge the results of all subjects in `subjects.txt` into one file (run after every subject has finished step 13).
16. `analyze_merged_results.py` - Summarize and visualize the results of all subjects (figures in the `png/` and `pdf/` subdirectories of `plots/poisson_group/`). Subjects in `excluded_subjects` in `config.py` are left out, and `error_metric` in `config.py` chooses the localization error.

`plot_dipole_fit_results.py` plots the goodness of fit of the patch-dipole fits of all subjects in `subjects.txt` (run after step 7 has finished for every subject; figures in the `png/` and `pdf/` subdirectories of `plots/dipole_fit/`). It caches a table of all subjects' fits next to the dipole fit results and remakes it when the subjects or fit files change.

`plot_pipeline_figure.py` and `plot_evoked.py` make the panels of the pipeline figure for one simulated patch (`patch_idx` in each script, keep them the same) of the config subject. Figures go to the `png/`, `pdf/` and `svg/` subdirectories of `plots/pipeline_figure/`.

- `plot_pipeline_figure.py` - the simulated patch on the inflated cerebellum, its source waveform, and the source estimates of every method in both source spaces (needs steps 1–12 for that subject).
- `plot_evoked.py` - the simulated evoked response with noise: gradiometer and magnetometer butterfly plots with topomaps at the peak time (needs steps 1–11).

`calculate_snr.py` (SNR of each simulated patch) is not currently part of the pipeline. It loads all simulated and clean evokeds at once, which takes ~15 GB of memory for 1000 patches.

# Simulation patches

The patches simulated as ground truth (steps 10-16) are Poisson disc sampled patches, independent of the CMB patches that define the patch-dipole source space (steps 7-9). They are sampled separately for each subject on the dense cerebellum of the three-layer forward by `make_simulation_patches.py` (1000 patches, 7.5 mm radius and spacing, set in `config.py`). Their outputs go to a `poisson/` subdirectory of the simulation and results directories.

```bash
./run_pipeline.sh make_subject_dirs.py make_simulation_patches.py \
    simulate_stc_and_evoked.py source_estimate.py make_result_df.py
uv run python merge_subject_results.py
```

`check_patch_coverage.py` shows the coverage of the Poisson patches for given parameters.

# Running for several subjects

By default the scripts run for `subject` set in `config.py`. Setting the `SUBJECT` environment variable overrides it, and `run_pipeline.sh` uses this to run steps for every subject in `subjects.txt` (or the ones given with `-s`) with plotting made non-blocking:

```bash
./run_pipeline.sh make_subject_dirs.py fit_ica.py
./run_pipeline.sh -s "sub-s03y3 sub-s04y4" fit_dipoles.py make_dipole_forward.py
```

Each step's output goes to `logs/<subject>/<subject>_<step>.log`. A failing step skips the remaining steps for that subject only. Don't run `pick_ica_components.py` with `run_pipeline.sh`: it is the manual ICA review step and has to be run interactively for each subject between `fit_ica.py` and `preprocess_meg.py`. `analyze_results.py` is also meant to be run interactively.

# Pilot saccade example scripts

The `saccade_example*.py` scripts are a separate, pilot-data example of the full and patch-dipole source-estimation workflows. They use `pilot01` and are not part of the main pipeline or `run_pipeline.sh`. Run them in this order:

1. `saccade_example.py` - Create the dense full source space and forward, perform the dSPM source estimate, and save `data/pilot01_fwd.fif` and `data/pilot01_stc.h5`. This is the base forward for the dipole fitting.
2. `saccade_example_fit_dipoles.py` - Load `data/pilot01_fwd.fif`, fit a position-restricted dipole for each CMB cerebellar patch, and save `data/fit_results_pilot01_mag.joblib`.
3. `saccade_example_patch_dipole.py` - Load the pilot forward and dipole-fit results, create the patch-dipole source space and forward, and save `data/pilot01_patch_dipole_fwd.fif` and `data/pilot01_patch_dipole_stc.h5`.
4. Run the plotting scripts after steps 1–3:
   - `saccade_example_plot.py` - Plot cortex and cerebellum source estimates from the full and patch-dipole source spaces side by side.
   - `saccade_example_plot_cerebellum.py` - Plot both source estimates on folded and inflated cerebellum meshes for comparison.

```bash
uv run python saccade_example.py
uv run python saccade_example_fit_dipoles.py
uv run python saccade_example_patch_dipole.py
uv run python saccade_example_plot.py
uv run python saccade_example_plot_cerebellum.py
```

The scripts currently set the subject and evoked-response date internally (`subject = "pilot01"`, `some_number = "240216"`) and use interactive plots. Run individual `# %%` cells if one of the plotting or long computation stages should not be run as a whole.
