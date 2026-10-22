# %% Imports
import pickle

import mne
import numpy as np
from mne.io.constants import FIFF

from config import (
    bem_1_layer_file,
    bem_3_layer_file,
    cerebellum_subsampling,
    cmb_dir,
    conductivity_one_layer,
    conductivity_three_layer,
    forward_1_layer_file,
    forward_3_layer_file,
    ico,
    ico_outer,
    mindist,
    overwrite,
    raw_rest_cleaned_for_cov_file,  # could also be the for noise file, just need info
    src_file,
    subject,
    subjects_dir,
    trans_file,
)
from helpers import get_mean_triangle_side_length, get_subsampled_cerebellum_labels


# %% Helper function to assert that bem surface triangles are not too large for the given mindist.
def assert_inner_skull_resolution(
    bem: mne.bem.ConductorModel, mindist: float, tol: float = 1.2
) -> None:
    """Check that the inner skull mesh is fine enough for sources at mindist (mm)."""
    inner = [s for s in bem["surfs"] if s["id"] == FIFF.FIFFV_BEM_SURF_ID_BRAIN]
    if not inner:
        raise ValueError("BEM model has no inner skull surface.")
    surf = inner[0]
    tsl_mm = get_mean_triangle_side_length(surf["rr"], surf["tris"]) * 1e3
    if tsl_mm > tol * mindist:
        raise ValueError(
            f"Mean inner skull triangle side length is {tsl_mm:.2f} mm, "
            f"more than {tol} x mindist ({mindist} mm). "
            "Consider increasing ico or mindist."
        )


# %% Helper function to assert that cerebellar patches keep enough sources after mindist.
def assert_patches_keep_sources(
    fwd: mne.Forward,
    original_src: mne.SourceSpaces,
    labels: list[mne.Label],
    min_fraction: float = 0.5,
) -> None:
    """Check that each cerebellar patch keeps enough sources after mindist."""
    vertno_before = original_src[1]["vertno"]
    vertno_after = fwd["src"][1]["vertno"]
    worst_fraction = 1.0
    failing = []
    for i, label in enumerate(labels):
        # Number of the patch's sources before and after mindist.
        n_before = np.isin(vertno_before, label.vertices).sum()
        n_after = np.isin(vertno_after, label.vertices).sum()
        fraction = n_after / n_before
        worst_fraction = min(worst_fraction, fraction)
        if n_after == 0 or fraction < min_fraction:
            failing.append(f"{i}: {n_after}/{n_before}")

    print(
        f"mindist dropped {len(vertno_before) - len(vertno_after)} cerebellar "
        f"sources; worst patch keeps {worst_fraction:.0%} of its sources."
    )
    if len(failing) > 0:
        details = ", ".join(failing)
        raise ValueError(
            f"{len(failing)} cerebellar patches keep fewer than {min_fraction:.0%} "
            f"of their sources after mindist ({details}). Consider decreasing mindist."
        )


# %% Inspect BEM surfaces.
# _ = mne.viz.plot_bem(subject, subjects_dir, brain_surfaces="white")

# %% Define common parameters for BEM and forward solutions.
bem_model_params = {
    "subject": subject,
    "subjects_dir": subjects_dir,
}
original_src = mne.read_source_spaces(src_file)
forward_params = {
    "info": mne.io.read_info(raw_rest_cleaned_for_cov_file),
    "trans": trans_file,
    "src": original_src,
    "mindist": mindist,
    "n_jobs": 4,
}

# Cerebellar patch labels for checking sources dropped by mindist.
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cb_data = pickle.load(f)
cerebellum_labels = get_subsampled_cerebellum_labels(
    cb_data, subsampling=cerebellum_subsampling, set_hemi_cerebellum=False
)
del cb_data  # free memory

# %% Make one layer forward.
bem_1_layer = mne.make_bem_solution(
    surfs=mne.make_bem_model(
        conductivity=conductivity_one_layer, ico=ico, **bem_model_params
    )
)
assert_inner_skull_resolution(bem_1_layer, mindist)

forward_1_layer = mne.make_forward_solution(bem=bem_1_layer, **forward_params)
assert isinstance(forward_1_layer, mne.Forward)
assert_patches_keep_sources(forward_1_layer, original_src, cerebellum_labels)

# %% Make three layer forward.
# Fine inner skull (where mindist matters), coarser outer skull and scalp.
surfs_fine = mne.make_bem_model(
    conductivity=conductivity_three_layer, ico=ico, **bem_model_params
)
surfs_coarse = mne.make_bem_model(
    conductivity=conductivity_three_layer, ico=ico_outer, **bem_model_params
)
# Surfaces are ordered outer skin, outer skull, inner skull; pick by id to be safe.
surfs_mixed = [s for s in surfs_coarse if s["id"] != FIFF.FIFFV_BEM_SURF_ID_BRAIN] + [
    s for s in surfs_fine if s["id"] == FIFF.FIFFV_BEM_SURF_ID_BRAIN
]
bem_3_layer = mne.make_bem_solution(surfs=surfs_mixed)
assert_inner_skull_resolution(bem_3_layer, mindist)

forward_3_layer = mne.make_forward_solution(bem=bem_3_layer, **forward_params)
assert isinstance(forward_3_layer, mne.Forward)
assert_patches_keep_sources(forward_3_layer, original_src, cerebellum_labels)

# %% Check that both forwards kept the same sources.
# Simulations use the three layer forward and inverses the one layer forward.
for src_1_layer, src_3_layer in zip(forward_1_layer["src"], forward_3_layer["src"]):
    assert np.array_equal(src_1_layer["vertno"], src_3_layer["vertno"])

# %% Save BEM and forward solutions only after all checks have passed.
mne.write_bem_solution(bem_1_layer_file, bem_1_layer, overwrite=overwrite)
mne.write_forward_solution(forward_1_layer_file, forward_1_layer, overwrite=overwrite)
mne.write_bem_solution(bem_3_layer_file, bem_3_layer, overwrite=overwrite)
mne.write_forward_solution(forward_3_layer_file, forward_3_layer, overwrite=overwrite)

# %%
