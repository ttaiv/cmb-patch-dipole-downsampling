#!/usr/bin/env bash
# Run pipeline steps for several subjects without interactive plots.
#
# Usage: ./run_pipeline.sh [-s "sub-a sub-b"] step1.py [step2.py ...]
#
# Runs the given steps in order for each subject (default: all in subjects.txt).
# The subject is passed to config.py with the SUBJECT environment variable.
# A failing step skips the remaining steps for that subject only.
# Output of each step is printed to the terminal and saved to
# logs/<subject>/<subject>_<step>.log.

# Treat use of an undefined variable as an error (catches typos).
# No `set -e`: a failing step should not stop the whole script, it is handled below.
# `pipefail` makes a pipeline fail if any command in it fails, so a failing Python
# script is detected even though its output is piped to `tee` below.
set -u -o pipefail

# Run from the project directory so relative paths (subjects.txt, logs/, scripts)
# and `uv run --no-sync` work no matter where the script is called from.
cd "$(dirname "$0")"

# Subjects to run: all lines of subjects.txt, or the space-separated list given
# with -s. `shift 2` drops "-s" and the list so that only the step scripts remain
# in the arguments ("$@").
subjects=$(cat subjects.txt)
if [[ ${1:-} == "-s" ]]; then
    subjects=$2
    shift 2
fi

# At least one step script must be given.
if [[ $# -eq 0 ]]; then
    echo "Usage: $0 [-s \"sub-a sub-b\"] step1.py [step2.py ...]" >&2
    exit 1
fi

# Check that all step scripts exist before running anything, so a typo in a
# script name does not show up only after earlier steps have run for every subject.
for step in "$@"; do
    if [[ ! -f $step ]]; then
        echo "No such script: $step" >&2
        exit 1
    fi
done

# Make plotting calls non-blocking. `export` passes these to the Python processes.
export MPLBACKEND=Agg                 
export MNE_BROWSER_BACKEND=matplotlib
export MNE_3D_OFF_SCREEN=true       
export PYVISTA_OFF_SCREEN=true

# Write Python output immediately instead of in chunks, so it shows up in the
# terminal and log as it happens (and `tail -f` on the log works).
export PYTHONUNBUFFERED=1

failed=() # subjects for which some step failed

# Outer loop over subjects, inner loop over steps in the given order.
for s in $subjects; do
    # Each subject has its own log directory.
    mkdir -p "logs/$s"
    for step in "$@"; do
        # Log file name from subject and script name without ".py".
        log="logs/$s/${s}_${step%.py}.log"
        echo "[$s] $step"
        # SUBJECT=$s sets the variable only for this command, config.py reads it.
        # Both normal output and errors (2>&1) are piped to `tee`, which prints
        # them to the terminal and also writes them to the log file.
        # If the script exits with an error, record the subject and skip its
        # remaining steps (`continue 2` continues the outer subject loop).
        if ! SUBJECT=$s uv run --no-sync python "$step" 2>&1 | tee "$log"; then
            echo "[$s] FAILED at $step (see $log)"
            failed+=("$s")
            continue 2
        fi
    done
done

# Summary. Exit code 1 if any subject failed, so the result can be checked by
# other scripts (e.g. `./run_pipeline.sh ... && echo ok`).
if [[ ${#failed[@]} -gt 0 ]]; then
    echo "Failed subjects: ${failed[*]}"
    exit 1
fi
echo "All subjects done."
