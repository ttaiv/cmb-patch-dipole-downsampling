# %% Imports
import re

import joblib
import mne
import numpy as np

import helpers
from config import (
    cerebellum_subsampling,
    cmb_dir,
    forward_1_layer_file,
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

# %% Load the cerebellar source space of the forward solutions.
# Sources dropped by mindist are left out of the patches. Both forwards keep the same
# sources, the 3-layer one simulates the data and the 1-layer one is in the inverse.
cb = mne.read_forward_solution(forward_1_layer_file, verbose=False)["src"][1]
vertno_3_layer = mne.read_forward_solution(forward_3_layer_file, verbose=False)["src"][
    1
]["vertno"]
assert np.array_equal(cb["vertno"], vertno_3_layer), "Forwards have different sources."

# %% Geodesic distances between the cerebellar sources (takes ~1.5 min).
dist_limit = max(poisson_patch_radius, poisson_patch_spacing) / 1000 + 0.001  # m
dist_matrix = compute_geodesic_distances(cb, dist_limit)

# %% Sample the patches.
labels = sample_patches(
    cb,
    dist_matrix,
    n_poisson_patches,
    subject,
    radius=poisson_patch_radius,
    seed_spacing=poisson_patch_spacing,
    random_seed=poisson_patch_seed,
)

# %% Name each patch by the lobule of its center and the center vertex.
# The subject meshes share the vertex numbering of the CMB atlas, so the CMB patch
# containing the center vertex gives the lobule. Names follow the CMB labels
# ("<lobule>-<number>") so the lobule can be parsed the same way.
cmb_labels = helpers.load_simulation_patches(
    "cmb", cmb_dir, cerebellum_subsampling, simulation_patches_file
)
vertex_lobule = np.empty(cb["np"], dtype=object)
for cmb_label in cmb_labels:
    vertex_lobule[cmb_label.vertices] = re.sub(r"-\d+$", "", cmb_label.name)

for label in labels:
    center_vertex = int(label.name)
    label.name = f"{vertex_lobule[center_vertex]}-{center_vertex}"

# %% Coverage of the patches.
area = np.zeros(cb["np"])  # area of each source, indexed by vertex number
area[cb["vertno"]] = helpers.calculate_source_areas(cb)
counts = np.zeros(cb["np"], dtype=int)  # number of patches each vertex belongs to
for label in labels:
    counts[label.vertices] += 1
covered = counts > 0
patch_areas_mm2 = np.array([area[label.vertices].sum() for label in labels]) * 1e6
patch_sizes = np.array([len(label.vertices) for label in labels])

print(f"Surface covered: {area[covered].sum() / area.sum():.1%}")
print(
    f"Sources in patches: {covered.sum()} of {cb['nuse']} "
    f"({covered.sum() / cb['nuse']:.1%}), {patch_sizes.sum()} counting overlaps"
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
