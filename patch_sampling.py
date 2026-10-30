import mne
import numpy as np
from mne.io.constants import FIFF
from mne.surface import mesh_dist
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from tqdm import tqdm


def sample_patches(
    src_cb: dict,
    dist_matrix: csr_array,
    num_patches: int,
    subject: str,
    radius: float = 5.0,
    seed_spacing: float = 5.0,
    random_seed: int = 11,
):
    """Sample circular cerebellar patches with Poisson disc sampled centers.

    Parameters
    ----------


    src_cb is the cerebellum source space dict with geodesic distances in "dist"
    (see compute_geodesic_distances). radius and seed_spacing are in mm. Returns
    one label per patch, named by its center vertex.
    """
    print(
        f"Sampling {num_patches} cerebellar patches with {radius}-mm "
        f"radius and {seed_spacing}-mm seed spacing."
    )
    # Sample source space to get seed vertices for patches.
    center_vertno = _sample_centers(
        src_space=src_cb,
        dist_matrix=dist_matrix,
        spacing_m=seed_spacing / 1000,
        num_samples=num_patches,
        random_seed=random_seed,
    )
    # Construct the patches.
    coord_frame = {FIFF.FIFFV_COORD_HEAD: "head", FIFF.FIFFV_COORD_MRI: "mri"}[
        src_cb["coord_frame"]
    ]
    patches = []
    for center_vertex in center_vertno:
        vertices = _get_neighbors_within_radius(
            center_vertex, radius_m=radius / 1000, dist_matrix=src_cb["dist"]
        )
        np.append(vertices, center_vertex)  # include the center vertex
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


def _sample_centers(
    src_space: dict,
    dist_matrix: csr_array,
    spacing_m: float,
    num_samples: int,
    random_seed: int = 11,
) -> list[int]:
    """Sample vertices from a source space with a minimum spacing."""
    vertno = src_space["vertno"]  # vertices used in the source space
    rng = np.random.default_rng(random_seed)

    verts_randomized = rng.permutation(vertno)
    chosen_centers = []
    for vert in verts_randomized:
        if _should_accept_sample(
            vert, dist_matrix, spacing_m, chosen_vertices=chosen_centers
        ):
            chosen_centers.append(vert)
        if len(chosen_centers) >= num_samples:
            # already enough samples
            break

    return chosen_centers


def _should_accept_sample(
    vertex: int,
    dist_matrix: csr_array,
    spacing_m: float,
    chosen_vertices: list,
) -> bool:
    """Determine whether a vertex should be accepted as a sample."""
    # Reject vertices already sampled (distance to self is not stored in dist).
    if vertex in chosen_vertices:
        return False

    # distances from the candidate vertex to other vertices (within the distance limit)
    row = dist_matrix[vertex, :]
    inds, dists = row.nonzero()[0], row.data  # close vertices and distances

    is_chosen_mask = np.isin(inds, chosen_vertices)
    return not np.any(dists[is_chosen_mask] < spacing_m)


def _get_neighbors_within_radius(
    center_vertex: int, radius_m: float, dist_matrix: csr_array
) -> np.ndarray:
    """Get the vertices within a given radius of a center vertex."""
    row = dist_matrix[center_vertex, :]
    candidate_indices = row.nonzero()[0]
    candidate_distances = row.data

    return candidate_indices[candidate_distances <= radius_m]


def compute_geodesic_distances(src_space: dict, dist_limit: float) -> csr_array:
    """Get sparse geodesic distances (m) between used sources, like MNE's src["dist"].

    Same result as `mne.add_source_space_distances`, but without its dense
    (nuse, nuse) array, which does not fit in memory for the dense cerebellum.
    Indexed by vertex number with shape (np, np). Zero distances (the diagonal) and
    distances beyond dist_limit (m) are not stored.

    Parameters
    ----------
    src_space : dict
        Source space dict with "tris" and "rr" keys.
    dist_limit : float
        Maximum distance (m) to store in the sparse matrix.

    Returns
    -------
    csr_array
        Sparse geodesic distances.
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
