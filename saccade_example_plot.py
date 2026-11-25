# %%
import pickle
from pathlib import Path

import cmb
import mne

from helpers import get_plot_data_from_stc

subject = "pilot01"
cerebellum_subsampling = "dense"

stc_fname = Path.cwd() / "data" / f"{subject}_patch_dipole_stc.h5"
fwd_fname = Path.cwd() / "data" / f"{subject}_patch_dipole_fwd.fif"

stc = mne.read_source_estimate(stc_fname, subject=subject)
assert isinstance(stc, mne.SourceEstimate)
fwd = mne.read_forward_solution(fwd_fname)
assert isinstance(fwd, mne.Forward)

with open("/u/69/taivait1/unix/cmb_data/data/cerebellum_geo", "rb") as f:
    cb_data = pickle.load(f)

# %%
stc = abs(stc)  # Take absolute value of activation.

cortex_data, cerebellum_data = get_plot_data_from_stc(
    stc=stc,
    fwd_src=fwd["src"],
    time=0.13,
    cerebellum_geo=cb_data,
    cerebellum_subsampling=cerebellum_subsampling,
    cerebellum_idx=1,
)

plotter = cmb.visualization.plot_normal(
    src_cerebellum=fwd["src"][1],  # pyright: ignore[reportArgumentType]
    cerebellum_data=cerebellum_data,
    src_cortex=fwd["src"][0],
    cortex_data=cortex_data,
    cmap="Reds",
    clim=(6, 20),
    show=False,
)
plotter.add_title("dSPM")
plotter.show()
