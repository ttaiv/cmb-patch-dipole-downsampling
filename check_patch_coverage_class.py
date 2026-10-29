# %% Imports
import os
import pickle

import cmb
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.surface import mesh_dist
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from tqdm import tqdm

import helpers
from config import (
    cerebellum_subsampling,
    cmb_dir,
    forward_1_layer_file,
    subject,
)
from patch_sampling import PoissonDiscPatches

os.environ["QT_QPA_PLATFORM"] = "xcb"  # compatibility with Linux wayland

# %% Patch parameters (mm), passed to PoissonDiscPatches
radius = 5
seed_spacing = 5
n_patches = 700

# %% Load source space.
src = mne.read_forward_solution(forward_1_layer_file, verbose=False)["src"]
cb = src[1]
vertno = cb["vertno"]


# %% Geodesic distances between the cerebellar sources (takes ~1.5 min).
def compute_geodesic_distances(src_space: dict, dist_limit: float) -> csr_array:
    """Sparse geodesic distances (m) between used sources, like MNE's src["dist"].

    Indexed by vertex number with shape (np, np). Zero distances (the diagonal) and
    distances beyond dist_limit are not stored.
    """
    adjacency = mesh_dist(src_space["tris"], src_space["rr"])
    vertno = src_space["vertno"]
    rows, cols, vals = [], [], []
    for chunk in tqdm(np.array_split(np.arange(len(vertno)), 400)):
        d = dijkstra(adjacency, indices=vertno[chunk], limit=dist_limit)[:, vertno]
        d[~np.isfinite(d)] = 0
        r, c = np.nonzero(d)
        rows.append(vertno[chunk][r])
        cols.append(vertno[c])
        vals.append(d[r, c].astype(np.float32))
    return csr_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(src_space["np"], src_space["np"]),
    )


# Cortex needs no distances because no cortical patches are sampled.
# Recompute if radius or seed_spacing grows beyond the limit.
dist_limit = max(radius, seed_spacing) / 1000 + 0.001
cb["dist"] = compute_geodesic_distances(cb, dist_limit)
cb["dist_limit"] = np.array([dist_limit], np.float32)

# Area of each source, indexed by vertex number (unused vertices have area 0).
area = np.zeros(cb["np"])
area[vertno] = helpers.calculate_source_areas(cb)
total_area = area.sum()
print(f"Cerebellar surface area: {total_area * 1e4:.0f} cm^2")

# %% Sample patches with the class and compute their coverage.
assert cb["dist_limit"][0] >= max(radius, seed_spacing) / 1000, "Recompute distances!"
patches = PoissonDiscPatches(
    subject,
    src,
    num_patches=[0, n_patches],  # cerebellum only
    radius=radius,
    seed_spacing=seed_spacing,
)
labels = patches.cerebellum

# Number of patches each vertex belongs to.
counts = np.zeros(cb["np"], dtype=int)
for label in labels:
    counts[label.vertices] += 1
covered = counts > 0
patch_areas_mm2 = np.array([area[label.vertices].sum() for label in labels]) * 1e6
patch_sizes = np.array([len(label.vertices) for label in labels])

print(
    f"{subject}: {len(labels)} patches, radius {radius} mm, spacing {seed_spacing} mm"
)
print(f"Surface covered: {area[covered].sum() / total_area:.1%}")
print(
    f"Sources in patches: {covered.sum()} of {len(vertno)} "
    f"({covered.sum() / len(vertno):.1%}), {patch_sizes.sum()} counting overlaps"
)
print(f"Covered area in >1 patch: {area[counts > 1].sum() / area[covered].sum():.1%}")
print(f"Max patches per vertex: {counts.max()}")
print(
    f"Patch area: median {np.median(patch_areas_mm2):.0f} mm^2 "
    f"(range {patch_areas_mm2.min():.0f}-{patch_areas_mm2.max():.0f})"
)
print(f"Sources per patch: median {np.median(patch_sizes):.0f}")

# %% Coverage on the cerebellar flatmap.
with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
    cerebellum_geo = pickle.load(f)

fig = cmb.visualization.plot_flatmap(
    cerebellum_geo,
    counts.astype(float),
    cerebellum_subsampling,
    cmap="viridis",
    clim=(0, max(counts.max(), 1)),
    show=False,
)
fig.suptitle(
    f"{subject}: patches per vertex ({len(labels)} patches, r={radius} mm, "
    f"spacing={seed_spacing} mm, {area[covered].sum() / total_area:.0%} covered)"
)
plt.show()


# %% Maximum number of patches that fit at this spacing (saturated sampling).
def max_patches(src_space: dict, spacing: float, seed: int) -> int:
    """Add random candidates until none is spacing (mm) away from all centers."""
    rng = np.random.default_rng(seed)
    dist = src_space["dist"]
    blocked = np.zeros(src_space["np"], dtype=bool)
    n = 0
    for v in src_space["vertno"][rng.permutation(src_space["nuse"])]:
        if blocked[v]:
            continue
        n += 1
        row = dist[[v], :]
        blocked[row.indices[row.data < spacing / 1000]] = True
        blocked[v] = True
    return n


random_seed = int(subject[5:7])  # same seed rule as PoissonDiscPatches
print(
    f"At most ~{max_patches(cb, seed_spacing, random_seed)} patches fit at "
    f"{seed_spacing} mm spacing (n_patches above must stay well below this)"
)
