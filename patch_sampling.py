import os
import os.path as op

import mne
import numpy as np


class PoissonDiscPatches:
    def __init__(
        self,
        subject,
        dense=False,
        num_patches=[1500, 700],
        subjects_dir=None,
        src=None,
        radius=5,
        seed_spacing=5,
    ):

        if subjects_dir is None:
            subjects_dir = os.environ.get("SUBJECTS_DIR")

        self.subject = subject
        self.subjects_dir = subjects_dir

        # get random seed from subject ID
        id = subject[5:7]
        if id[0] == "0":
            id = id[1]

        # sample source space to get seed vertices for patches
        if src is None:
            src_name = "sparse_surface-src.fif"
            if dense:
                src_name = "dense_surface-src.fif"
            src = mne.read_source_spaces(
                op.join(subjects_dir, "../forward", subject, src_name), verbose="ERROR"
            )

        seed_vertno = []
        print(
            f"{subject}: Sampling {num_patches[0]} cortical and {num_patches[1]} cerebellar patches with {radius}-mm radius and {seed_spacing}-mm seed spacing."
        )
        for i in range(2):
            seed_vertno.append(
                sample_sources(
                    src[i],
                    num_samples=num_patches[i],
                    random_seed=int(id),
                    spacing=seed_spacing,
                )
            )

        # construct patches
        cortex, cerebellum = [], []
        patches = [cortex, cerebellum]
        cog = []  # center-of-gravity of each patch
        hemi_id = ["lh", "rh"]

        for i in range(2):
            for center_vertex in seed_vertno[i]:
                vertices = get_neighbors_within_radius(
                    center_vertex, radius, src[i]["dist"]
                )
                vertices = np.sort(vertices)
                pos = src[i]["rr"][vertices]
                values = np.ones(len(vertices))
                patches[i].append(
                    mne.Label(
                        vertices,
                        pos,
                        values,
                        hemi=hemi_id[i],
                        name=str(center_vertex),
                        comment="coord frame: mri",
                        subject=self.subject,
                    )
                )
                cog.append(src[i]["rr"][center_vertex])

        self.cortex = cortex
        self.cerebellum = cerebellum
        self.full = self.cortex + self.cerebellum
        self.cog = np.array(cog)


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
    while len(samples) < num_samples:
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
