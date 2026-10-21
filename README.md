# Correct order to run the scripts

1. `make_subject_dirs.py` - Create the subject specific output directories (set `subject` in `config.py` first).
2. `fit_ica.py` - Fit ICA to the resting-state MEG data and create a report of the automatically detected EOG/ECG components for visual inspection.
3. `preprocess_meg.py` - Preprocess the resting-state MEG data and split into two.
4. `create_source_space.py` - Create source space that contains the cerebellum.
5. `make_forward_solutions.py` - Create one-layer and three-layer forward solutions.
6. `fit_dipoles.py` - Fit dipoles to represent each patch of the cerebellum using the one-layer forward solution.
7. `make_dipole_forward.py` - Create one-layer forward solution where cerebellum is represented by fitted dipoles (patch-dipole forward).
8. `make_inverse_operators.py` - Create inverse operators with area scaled priors for normal one-layer and patch-dipole forward solutions.
9. `simulate_stc_and_evoked.py` - Simulate source time courses and evoked responses for each patch of the cerebellum with noise added from the resting state MEG.
10. `source_estimate.py` - Estimate source time courses from simulated data with the normal one-layer and patch-dipole forward solutions.
11. `make_result_df.py` - Create a dataframe with the results of the source estimation (compute distance between estimated peak and patch center).
12. `analyze_results.py` - Analyze the results of the source estimation.

# Running for several subjects

By default the scripts run for `subject` set in `config.py`. Setting the `SUBJECT` environment variable overrides it, and `run_pipeline.sh` uses this to run steps for every subject in `subjects.txt` (or the ones given with `-s`) with plotting made non-blocking:

```bash
./run_pipeline.sh make_subject_dirs.py fit_ica.py
./run_pipeline.sh -s "sub-s03y3 sub-s04y4" fit_dipoles.py make_dipole_forward.py
```

Each step's output goes to `logs/<subject>_<step>.log`. A failing step skips the remaining steps for that subject only. Manual steps (ICA review) still have to be done between runs, and `analyze_results.py` is meant to be run interactively.
