# %% Imports
import mne
from mne.io.constants import FIFF

from config import (
    bem_1_layer_file,
    bem_3_layer_file,
    conductivity_one_layer,
    conductivity_three_layer,
    forward_1_layer_file,
    forward_3_layer_file,
    ico,
    mindist,
    overwrite,
    raw_rest_cleaned_for_cov_file,  # could also be the for noise file, just need info
    src_file,
    subject,
    subjects_dir,
    trans_file,
)
from helpers import get_mean_triangle_side_length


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


# %% Inspect BEM surfaces.
# _ = mne.viz.plot_bem(subject, subjects_dir, brain_surfaces="white")

# %% Define common parameters for BEM and forward solutions.
bem_model_params = {
    "subject": subject,
    "ico": ico,
    "subjects_dir": subjects_dir,
}
forward_params = {
    "info": mne.io.read_info(raw_rest_cleaned_for_cov_file),
    "trans": trans_file,
    "src": mne.read_source_spaces(src_file),
    "mindist": mindist,
    "n_jobs": 4,
}

# %% Make one layer forward.
bem_1_layer = mne.make_bem_solution(
    surfs=mne.make_bem_model(conductivity=conductivity_one_layer, **bem_model_params)
)
assert_inner_skull_resolution(bem_1_layer, mindist)
mne.write_bem_solution(bem_1_layer_file, bem_1_layer, overwrite=overwrite)

forward_1_layer = mne.make_forward_solution(bem=bem_1_layer, **forward_params)
mne.write_forward_solution(forward_1_layer_file, forward_1_layer, overwrite=overwrite)

# %% Make three layer forward.
bem_3_layer = mne.make_bem_solution(
    surfs=mne.make_bem_model(conductivity=conductivity_three_layer, **bem_model_params)
)
assert_inner_skull_resolution(bem_3_layer, mindist)

mne.write_bem_solution(bem_3_layer_file, bem_3_layer, overwrite=overwrite)

forward_3_layer = mne.make_forward_solution(bem=bem_3_layer, **forward_params)
mne.write_forward_solution(forward_3_layer_file, forward_3_layer, overwrite=overwrite)

# %%
