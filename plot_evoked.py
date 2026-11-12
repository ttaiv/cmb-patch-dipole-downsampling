# %% Imports
import matplotlib.pyplot as plt
import mne

from config import TEXTWIDTH_IN, peak_time, set_plot_style, simulated_evoked_file

# %% Settings
# Simulated (Poisson) patch whose evoked response is plotted.
patch_idx = 714

set_plot_style()

# %% Plot the simulated evoked response (with noise) of the patch
evoked = mne.read_evokeds(simulated_evoked_file, condition=patch_idx)
assert isinstance(evoked, mne.Evoked)

# %%
fig, ax = plt.subplots(
    2,
    2,
    figsize=(TEXTWIDTH_IN, TEXTWIDTH_IN / 1.618),
    width_ratios=[1.9, 1],
    layout="constrained",
    dpi=300,
)

# evoked.plot fills the axes gradiometers first.
_ = evoked.plot(axes=ax[:, 0], time_unit="ms", show=False)
# Drop the "N_ave" annotation, which overlaps the gradiometer title.
for text in ax[0, 0].texts:
    if "ave" in text.get_text():
        text.remove()

# Topomaps without MNE's color bar axes; matplotlib takes a thin color bar from
# the topomap axes instead.
units = {"grad": "fT/cm", "mag": "fT"}
for row, ch_type in enumerate(("grad", "mag")):
    _ = evoked.plot_topomap(
        times=peak_time,
        ch_type=ch_type,
        time_unit="ms",
        axes=ax[row, 1],
        colorbar=False,
        show=False,
    )
    fig.colorbar(ax[row, 1].images[0], ax=ax[row, 1], shrink=0.8, label=units[ch_type])
plt.show()
