# %% Imports
import joblib
import mne
import numpy as np

import helpers
from config import (
    forward_3_layer_file,
    n_poisson_patches,
    overwrite,
    patch_set,
    poisson_patch_radius,
    poisson_patch_seed,
    poisson_patch_spacing,
    simulation_patches_file,
    subject,
)
from patch_sampling import compute_geodesic_distances, sample_patches

# %% Check settings and outputs before any computation.
assert patch_set == "poisson", (
    f"Only Poisson patches are sampled, got PATCH_SET={patch_set!r}. "
    "The CMB patches come with the atlas."
)
helpers.check_outputs_do_not_exist([simulation_patches_file], overwrite)

# %% Load the cerebellar source space of the simulation (3-layer) forward.
# The patches are simulated on the dense cerebellum, so their vertices index it.
# Sources dropped by mindist are left out of the patches.
fwd_3_layer = mne.read_forward_solution(forward_3_layer_file, verbose=False)
cerebellum_src = fwd_3_layer["src"][1]

# %% Geodesic distances between the cerebellar sources (takes ~1.5 min).
dist_limit = max(poisson_patch_radius, poisson_patch_spacing) / 1000 + 0.001  # m
dist_matrix = compute_geodesic_distances(cerebellum_src, dist_limit)

# %% Sample the patches (each label is named by its center vertex).
labels = sample_patches(
    cerebellum_src,
    dist_matrix,
    n_poisson_patches,
    subject,
    radius=poisson_patch_radius,
    seed_spacing=poisson_patch_spacing,
    random_seed=poisson_patch_seed,
)

# %% Coverage of the patches.
area = np.zeros(cerebellum_src["np"])  # area of each source, indexed by vertex number
area[cerebellum_src["vertno"]] = helpers.calculate_source_areas(cerebellum_src)
# Number of patches each vertex belongs to.
counts = np.zeros(cerebellum_src["np"], dtype=int)
for label in labels:
    counts[label.vertices] += 1
covered = counts > 0
patch_areas_mm2 = np.array([area[label.vertices].sum() for label in labels]) * 1e6
patch_sizes = np.array([len(label.vertices) for label in labels])

print(f"Surface covered: {area[covered].sum() / area.sum():.1%}")
print(
    f"Sources in patches: {covered.sum()} of {cerebellum_src['nuse']} "
    f"({covered.sum() / cerebellum_src['nuse']:.1%}), "
    f"{patch_sizes.sum()} counting overlaps"
)
print(f"Covered area in >1 patch: {area[counts > 1].sum() / area[covered].sum():.1%}")
print(
    f"Patch area: median {np.median(patch_areas_mm2):.0f} mm^2 "
    f"(range {patch_areas_mm2.min():.0f}-{patch_areas_mm2.max():.0f})"
)
print(
    f"Sources per patch: median {np.median(patch_sizes):.0f} "
    f"(range {patch_sizes.min()}-{patch_sizes.max()})"
)

# %% Save.
joblib.dump(labels, simulation_patches_file)
print(f"Saved {len(labels)} patches to {simulation_patches_file}")
