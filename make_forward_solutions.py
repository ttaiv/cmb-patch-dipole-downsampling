# %% Imports
import pickle

import mne
import numpy as np
from mne.io.constants import FIFF

from config import (
    bem_1_layer_file,
    bem_3_layer_file,
    cmb_dir,
    conductivity_one_layer,
    conductivity_three_layer,
    forward_1_layer_file,
    forward_3_layer_file,
    ico,
    ico_outer,
    inverse_cerebellum_subsampling,
    inverse_src_file,
    mindist,
    overwrite,
    # The info must come from the recording that is inverted or one with the same head position.
    # The cov and noise files are halves of the same recording, so they share it.
    raw_rest_cleaned_for_cov_file,
    simulation_cerebellum_subsampling,
    simulation_src_file,
    subject,
    subjects_dir,
    trans_file,
)
from helpers import (
    check_outputs_do_not_exist,
    get_mean_triangle_side_length,
    get_subsampled_cerebellum_labels,
)


# %% Helper function to assert that bem surface triangles are not too large for the given mindist.
def assert_inner_skull_resolution(
    surfs: list[dict], mindist: float, tol: float = 1.2
) -> None:
    """Check that the inner skull mesh is fine enough for sources at mindist (mm)."""
    inner = [s for s in surfs if s["id"] == FIFF.FIFFV_BEM_SURF_ID_BRAIN]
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
    cb_idx: int = 1,
    min_fraction: float = 0.5,
) -> None:
    """Check that each cerebellar patch keeps enough sources after mindist."""
    vertno_before = original_src[cb_idx]["vertno"]
    vertno_after = fwd["src"][cb_idx]["vertno"]
    all_label_vertices = np.concatenate([label.vertices for label in labels])
    if not np.isin(all_label_vertices, vertno_before).any():
        raise ValueError(
            f"No label vertices are in source space {cb_idx}. "
            "Is cb_idx the cerebellar source space?"
        )
    worst_fraction = 1.0
    failing = []
    for i, label in enumerate(labels):
        # Number of the patch's sources before and after mindist.
        n_before = np.isin(vertno_before, label.vertices).sum()
        n_after = np.isin(vertno_after, label.vertices).sum()
        if n_before == 0:
            raise ValueError(
                f"Patch {i} has no sources in source space {cb_idx} even before "
                "mindist. The labels and the source space don't match."
            )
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


# %% Check parameters and outputs before any computation.
assert ico > ico_outer, (
    f"The inner skull (ico={ico}) should be finer than the outer surfaces "
    f"(ico_outer={ico_outer})."
)
check_outputs_do_not_exist(
    [bem_1_layer_file, bem_3_layer_file, forward_1_layer_file, forward_3_layer_file],
    overwrite,
)

# %% Inspect BEM surfaces.
# _ = mne.viz.plot_bem(subject, subjects_dir, brain_surfaces="white")

# %% Define common parameters for BEM and forward solutions.
bem_model_params = {
    "subject": subject,
    "subjects_dir": subjects_dir,
}
# Inverses use the one layer forward, simulations the three layer forward.
inverse_src = mne.read_source_spaces(inverse_src_file)
simulation_src = mne.read_source_spaces(simulation_src_file)
forward_params = {
    "info": mne.io.read_info(raw_rest_cleaned_for_cov_file),
    "trans": trans_file,
    "mindist": mindist,
    "n_jobs": 4,
}

# Cerebellar patch labels for checking sources dropped by mindist.
# Labels index the vertices of their own subsampling.
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cb_data = pickle.load(f)
inverse_labels = get_subsampled_cerebellum_labels(
    cb_data, subsampling=inverse_cerebellum_subsampling, set_hemi_cerebellum=False
)
simulation_labels = get_subsampled_cerebellum_labels(
    cb_data, subsampling=simulation_cerebellum_subsampling, set_hemi_cerebellum=False
)
del cb_data  # free memory

# %% Make one layer forward.
surfs_1_layer = mne.make_bem_model(
    conductivity=conductivity_one_layer, ico=ico, **bem_model_params
)
assert_inner_skull_resolution(surfs_1_layer, mindist)
bem_1_layer = mne.make_bem_solution(surfs=surfs_1_layer)

forward_1_layer = mne.make_forward_solution(
    bem=bem_1_layer, src=inverse_src, **forward_params
)
assert isinstance(forward_1_layer, mne.Forward)
assert_patches_keep_sources(forward_1_layer, inverse_src, inverse_labels, cb_idx=1)

# %% Make three layer forward.
# Fine inner skull (where mindist matters), coarser outer skull and scalp.
surfs_fine = mne.make_bem_model(
    conductivity=conductivity_three_layer, ico=ico, **bem_model_params
)
assert_inner_skull_resolution(surfs_fine, mindist)
surfs_coarse = mne.make_bem_model(
    conductivity=conductivity_three_layer, ico=ico_outer, **bem_model_params
)
# The ids select the surfaces, and the assert guarantees the order the solver
# expects (outer skin, outer skull, inner skull; the last is the inner skull).
surfs_mixed = [s for s in surfs_coarse if s["id"] != FIFF.FIFFV_BEM_SURF_ID_BRAIN] + [
    s for s in surfs_fine if s["id"] == FIFF.FIFFV_BEM_SURF_ID_BRAIN
]
assert [s["id"] for s in surfs_mixed] == [
    FIFF.FIFFV_BEM_SURF_ID_HEAD,
    FIFF.FIFFV_BEM_SURF_ID_SKULL,
    FIFF.FIFFV_BEM_SURF_ID_BRAIN,
]
bem_3_layer = mne.make_bem_solution(surfs=surfs_mixed)

forward_3_layer = mne.make_forward_solution(
    bem=bem_3_layer, src=simulation_src, **forward_params
)
assert isinstance(forward_3_layer, mne.Forward)
assert_patches_keep_sources(
    forward_3_layer, simulation_src, simulation_labels, cb_idx=1
)

# %% Check that both forwards kept the same cortical sources.
# The cerebellum differs: dense for simulations, sparse for inverses.
assert np.array_equal(
    forward_1_layer["src"][0]["vertno"], forward_3_layer["src"][0]["vertno"]
)

# %% Save BEM and forward solutions only after all checks have passed.
mne.write_bem_solution(bem_1_layer_file, bem_1_layer, overwrite=overwrite)
mne.write_forward_solution(forward_1_layer_file, forward_1_layer, overwrite=overwrite)
mne.write_bem_solution(bem_3_layer_file, bem_3_layer, overwrite=overwrite)
mne.write_forward_solution(forward_3_layer_file, forward_3_layer, overwrite=overwrite)

# %%
