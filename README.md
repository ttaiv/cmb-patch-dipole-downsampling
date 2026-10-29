# Correct order to run the scripts

1. `make_subject_dirs.py` - Create the subject specific output directories (set `subject` in `config.py` first).
2. `fit_ica.py` - Fit ICA to the resting-state MEG data and create a report of the automatically detected EOG/ECG components for visual inspection.
3. `pick_ica_components.py` - Run interactively for one subject at a time (set `subject` in `config.py`). Inspect the ICA report and sources, select and label the EOG/ECG components to exclude and save the ICA with the exclusions.
4. `preprocess_meg.py` - Preprocess the resting-state MEG data and split into two.
5. `create_source_space.py` - Create source space that contains the cerebellum.
6. `make_forward_solutions.py` - Create one-layer and three-layer forward solutions.
7. `fit_dipoles.py` - Fit dipoles to represent each patch of the cerebellum using the one-layer forward solution.
8. `make_dipole_forward.py` - Create one-layer forward solution where cerebellum is represented by fitted dipoles (patch-dipole forward).
9. `make_inverse_operators.py` - Create inverse operators with area scaled priors for normal one-layer and patch-dipole forward solutions.
10. `simulate_stc_and_evoked.py` - Simulate source time courses and evoked responses for each patch of the cerebellum with noise added from the resting state MEG.
11. `source_estimate.py` - Estimate source time courses from simulated data with the normal one-layer and patch-dipole forward solutions.
12. `make_result_df.py` - Create a dataframe with the results of the source estimation (compute distance between estimated peak and patch center).
13. `analyze_results.py` - Analyze the results of the source estimation.
14. `merge_subject_results.py` - Merge the results of all subjects in `subjects.txt` into one file (run after every subject has finished step 12).
15. `analyze_merged_results.py` - Summarize and visualize the results of all subjects (figures in `plots/group/`). Subjects in `excluded_subjects` in `config.py` are left out.

# Running for several subjects

By default the scripts run for `subject` set in `config.py`. Setting the `SUBJECT` environment variable overrides it, and `run_pipeline.sh` uses this to run steps for every subject in `subjects.txt` (or the ones given with `-s`) with plotting made non-blocking:

```bash
./run_pipeline.sh make_subject_dirs.py fit_ica.py
./run_pipeline.sh -s "sub-s03y3 sub-s04y4" fit_dipoles.py make_dipole_forward.py
```

Each step's output goes to `logs/<subject>_<step>.log`. A failing step skips the remaining steps for that subject only. Don't run `pick_ica_components.py` with `run_pipeline.sh`: it is the manual ICA review step and has to be run interactively for each subject between `fit_ica.py` and `preprocess_meg.py`. `analyze_results.py` is also meant to be run interactively.
