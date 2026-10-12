# %% Imports.
import logging
import os

import cmb
import mne

import helpers
from config import (
    cerebellum_subsampling,
    cmb_dir,
    cortex_spacing,
    overwrite,
    src_file,
    subject,
    subjects_dir,
)

os.environ["QT_QPA_PLATFORM"] = "xcb"  # compatibility with Linux wayland
logging.basicConfig(level=logging.DEBUG)

# %% Make sure CMB data is available
cmb.get_cerebellum_data(cmb_dir)

# %% Segmentation and atlas fitting.
segmentation = cmb.segment_cerebellum(
    subject, subjects_dir, cmb_dir, intermediate_caching=True
)
_, _ = cmb.create_cerebellar_surface(
    subject,
    segmentation,
    subjects_dir,
    cmb_dir,
    cerebellum_subsampling,
)

# %% Source space creation.
src = cmb.setup_full_source_space(
    subject, cerebellum_subsampling, subjects_dir, spacing=cortex_spacing
)
print("Cortex stats")
print("------------")
helpers.print_stats_for_source_space(src[0])  # pyright: ignore[reportArgumentType]
print()

print("Cerebellum stats")
print("----------------")
helpers.print_stats_for_source_space(src[1])  # pyright: ignore[reportArgumentType]

mne.write_source_spaces(src_file, src, overwrite=overwrite)
