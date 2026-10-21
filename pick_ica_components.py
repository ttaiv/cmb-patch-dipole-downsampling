"""Run this interactively! Set subject in config.py!"""

# %% Imports
import webbrowser

import mne

from config import (
    h_freq,
    ica_file,
    ica_report_file,
    ica_with_exclude_file,
    notch_freqs,
    overwrite,
    raw_rest_file,
    subject,
)

print(f"Selecting ICA components for {subject}")

# %% Prepare raw data the same way as in fit_ica.py.
raw = mne.io.read_raw(raw_rest_file, preload=True)
raw.notch_filter(freqs=notch_freqs).filter(l_freq=1.0, h_freq=h_freq, n_jobs=-1)
raw.set_channel_types({"EMG064": "ecg"})  # show jaw proxy next to the sources

# %% Load ICA and pre-mark the automatically detected candidates.
ica = mne.preprocessing.read_ica(ica_file)
eog_inds, _ = ica.find_bads_eog(raw)
ecg_inds, _ = ica.find_bads_ecg(raw, ch_name="EMG064")
ica.exclude = sorted(set(eog_inds + ecg_inds))

# %% Open the report and the interactive source browser. Click to toggle components.
webbrowser.open(ica_report_file.resolve().as_uri())
ica.plot_sources(raw, n_components=ica.n_components_, block=True)
# can also set excluded components here
# ica.exclude = [0, 3]

# %% Label the selected components. MODIFY BASED ON VISUAL INSPECTION!
ica.labels_ = {
    "eye_blink": [0],
    "heart_beat": [3],
}

# %% Check that all excluded components are labelled and save the ICA with the selected components.
labelled = set()
for inds in ica.labels_.values():
    for i in inds:
        labelled.add(i)
if labelled != set(ica.exclude):
    raise ValueError(
        f"Labels {ica.labels_} don't match excluded components {sorted(ica.exclude)}. "
        "Edit the labels cell and run it again."
    )

ica.save(ica_with_exclude_file, overwrite=overwrite)
