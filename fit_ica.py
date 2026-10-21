# %%
import mne

from config import (
    h_freq,
    ica_file,
    ica_report_file,
    notch_freqs,
    overwrite,
    raw_rest_file,
    reject,
    subject,
)

# %% Load data.
raw = mne.io.read_raw(raw_rest_file)

# %% Notch and bandbass filter.
# Use 1 Hz high-pass here for ICA fitting.
raw = (
    raw.load_data()
    .notch_filter(freqs=notch_freqs)
    .filter(l_freq=1.0, h_freq=h_freq, n_jobs=-1)
)

# %% Init extended infomax ICA and fit.
ica = mne.preprocessing.ICA(
    n_components=0.99, rng=11, method="infomax", fit_params={"extended": True}
)
ica.fit(raw, picks="meg", reject=reject)
# Save without excluding components, components will be excluded later after visual inspection.
ica.save(ica_file, overwrite=overwrite)

# %% Try to automatically find EOG and ECG components.
ecg_channel = "EMG064"  # jaw emg channel as a proxy for ecg

eog_inds, eog_scores = ica.find_bads_eog(raw)
ecg_inds, ecg_scores = ica.find_bads_ecg(
    raw,
    ch_name=ecg_channel,
)

# %% Create report for visual inspection with automatically detected components marked for exclusion.
candidate_exclude = sorted(set(eog_inds + ecg_inds))
ica.exclude = candidate_exclude

ecg_epochs = mne.preprocessing.create_ecg_epochs(
    raw, ch_name=ecg_channel, picks="meg", reject=reject
)
eog_epochs = mne.preprocessing.create_eog_epochs(raw, picks="meg", reject=reject)

report = mne.Report(title=f"ICA components for {subject}")
report.add_ica(
    ica,
    n_components=ica.n_components_,
    title=f"ICA cleaninig for {subject}",
    inst=raw,
    picks=None,
    ecg_evoked=ecg_epochs.average(),  # pyright: ignore[reportAttributeAccessIssue]
    eog_evoked=eog_epochs.average(),
    ecg_scores=ecg_scores,
    eog_scores=eog_scores,
    n_jobs=-1,
)
report.save(ica_report_file, overwrite=overwrite, open_browser=False)
