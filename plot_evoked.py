# %% Imports
import matplotlib.pyplot as plt
import mne
from matplotlib.figure import Figure

from config import (
    overwrite,
    peak_time,
    pipeline_figure_plots_dir,
    set_plot_style,
    simulated_evoked_file,
    subject,
)

# %% Settings
# Simulated (Poisson) patch whose evoked response is plotted.
patch_idx = 443

for extension in ("png", "pdf", "svg"):
    (pipeline_figure_plots_dir / extension).mkdir(parents=True, exist_ok=True)

set_plot_style()


def save_fig(fig: Figure, name: str) -> None:
    """Save a figure as PNG, PDF and SVG, without overwriting existing files."""
    for extension in ("png", "pdf", "svg"):
        fname = pipeline_figure_plots_dir / extension / f"{name}.{extension}"
        if fname.exists() and not overwrite:
            print(f"Not overwriting existing {fname}")
            continue
        fig.savefig(fname, dpi=300, bbox_inches="tight", pad_inches=0.01)
        print(f"Saved {fname}")


# %% Plot the simulated evoked response (with noise) of the patch
evoked = mne.read_evokeds(simulated_evoked_file, condition=patch_idx)
assert isinstance(evoked, mne.Evoked)

# %%
fig, ax = plt.subplots(
    2,
    2,
    # Final size in the combined pipeline figure (top row, the rest of the text
    # width right of the simulated source; see plot_pipeline_figure.py), so that it
    # is placed unscaled and its fonts match the other panels.
    figsize=(4.1, 2.4),
    # Topomap column only as wide as the topomaps (limited by the row height) and
    # their color bars, so the butterflies take the rest.
    width_ratios=[3.2, 1],
    layout="constrained",
    dpi=300,
)

# evoked.plot fills the axes gradiometers first.
_ = evoked.plot(axes=ax[:, 0], time_unit="ms", show=False)
# Drop the "N_ave" annotation, which overlaps the gradiometer title.
for text in ax[0, 0].texts:
    if "ave" in text.get_text():
        text.remove()
# Short titles: MNE's "(204 channels)" doesn't fit next to the topomaps.
ax[0, 0].set_title("Gradiometers")
ax[1, 0].set_title("Magnetometers")
# Mark the peak time shown in the topomaps, with ticks that include it. The data
# end at 499 ms, so extend the axis by 1 ms to show the 500 ms tick.
for butterfly_ax in ax[:, 0]:
    # Above the traces (zorder), which would otherwise hide it.
    butterfly_ax.axvline(
        peak_time * 1e3, color="black", linestyle="--", linewidth=0.8, zorder=10
    )
    butterfly_ax.set_xticks([0, 125, 250, 375, 500])
    butterfly_ax.set_xlim(0, 500)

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
# The peak time once, above the upper topomap (t in math italic, as a variable).
ax[0, 1].set_title(f"$t$ = {peak_time * 1e3:.0f} ms")
ax[1, 1].set_title("")
save_fig(fig, f"pipeline_evoked_{subject}_patch{patch_idx}")
plt.show()

# %%
