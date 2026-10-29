import mne
import numpy as np
from mne.io.constants import FIFF
from mne.surface import mesh_dist
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from tqdm import tqdm


def sample_patches(
    subject,
    src_cb,
    num_patches,
    radius=5,
    seed_spacing=5,
    random_seed=11,
):
    """Sample circular cerebellar patches with Poisson disc sampled centers.

    src_cb is the cerebellum source space dict with geodesic distances in "dist"
    (see compute_geodesic_distances). radius and seed_spacing are in mm. Returns
    one label per patch, named by its center vertex.
    """

    # distances beyond dist_limit are not stored, so they would be missed silently
    assert src_cb["dist_limit"][0] >= max(radius, seed_spacing) / 1000, (
        f"dist_limit {src_cb['dist_limit'][0] * 1000:.1f} mm is smaller than "
        f"radius {radius} mm or seed spacing {seed_spacing} mm"
    )

    # sample source space to get seed vertices for patches
    print(
        f"{subject}: Sampling {num_patches} cerebellar patches with {radius}-mm "
        f"radius and {seed_spacing}-mm seed spacing."
    )
    seed_vertno = sample_sources(
        src_cb,
        num_samples=num_patches,
        random_seed=random_seed,
        spacing=seed_spacing,
    )

    # construct patches
    coord_frame = {FIFF.FIFFV_COORD_HEAD: "head", FIFF.FIFFV_COORD_MRI: "mri"}[ 
        int(src_cb["coord_frame"])
    ]
    patches = []
    for center_vertex in seed_vertno:
        vertices = get_neighbors_within_radius(center_vertex, radius, src_cb["dist"])
        vertices = np.sort(vertices)
        pos = src_cb["rr"][vertices]
        values = np.ones(len(vertices))
        patches.append(
            mne.Label(
                vertices,
                pos,
                values,
                hemi="rh",  # cerebellum is the second source space, as CMB labels
                name=str(center_vertex),
                comment=f"coord frame: {coord_frame}",
                subject=subject,
            )
        )

    return patches


def sample_sources(
    src_dict, method="poisson", spacing=10, num_samples=1000, random_seed=53374
):

    assert method in ["random", "poisson"], "Invalid method!"

    spacing /= 1000

    # source space info
    dist_matrix = src_dict["dist"]
    vertno = src_dict["vertno"]
    N = src_dict["nuse"]  # total number of subsampled vertices
    samples = []

    rng = np.random.default_rng(random_seed)

    # function that determines whether to accept a sample vertex
    def test_sample(vertex):

        # reject vertices already sampled (distance to self is not stored in dist)
        if vertex in samples:
            return False

        # random sampling accepts all candidates
        if method == "random":
            return True

        # poisson disc sampling rejects candidates too close to existing samples
        if method == "poisson":
            row = dist_matrix[vertex, :]
            inds, dists = row.nonzero()[0], row.data  # close vertices and distances

            neig_samples = np.isin(inds, samples)  # close vertices that are in samples

            # rejection criterion
            if np.any(dists[neig_samples] < spacing):
                return False
            else:
                return True

    # perform sampling
    max_candidates = 100 * N  # stop if the samples don't fit with this spacing
    n_candidates = 0
    while len(samples) < num_samples:
        if n_candidates == max_candidates:
            raise RuntimeError(
                f"Only {len(samples)} of {num_samples} samples fit after "
                f"{max_candidates} candidates. Decrease num_samples or spacing."
            )
        n_candidates += 1
        c_sub = rng.integers(0, N)  # new vertex candidate on subsampled surface
        c_full = vertno[c_sub]  # index on full surface
        if test_sample(c_full):
            samples.append(c_full)

    return samples


def get_neighbors_within_radius(center_vertex, radius, dist_matrix):

    radius_m = radius / 1000
    row = dist_matrix[center_vertex, :]
    non_zero_indices = row.nonzero()[0]
    non_zero_distances = row.data
    neighbors_indices = non_zero_indices[non_zero_distances <= radius_m]
    neighbors_indices = np.append(neighbors_indices, center_vertex)

    return neighbors_indices


def compute_geodesic_distances(src_space, dist_limit):
    """Sparse geodesic distances (m) between used sources, like MNE's src["dist"].

    Same result as mne.add_source_space_distances, but without its dense
    (nuse, nuse) array, which does not fit in memory for the dense cerebellum.
    Indexed by vertex number with shape (np, np). Zero distances (the diagonal) and
    distances beyond dist_limit (m) are not stored.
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
