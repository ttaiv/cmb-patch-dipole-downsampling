import pickle
import warnings
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from typing import Literal

import cmb
import joblib
import mne
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


# Function by Seela
def get_subsampled_cerebellum_labels(
    cb_data, subsampling="sparse", set_hemi_cerebellum=True, copy_labels=True
) -> list[mne.Label]:
    """Get list of patch labels for subsampled cerebellum."""
    labels = cb_data["dw_data"][f"labels {subsampling}"]
    if set_hemi_cerebellum:
        labels = deepcopy(labels)  # Avoid modifying original labels.
        for label in labels:
            label.hemi = "cerebellum"
    elif copy_labels:
        labels = deepcopy(labels)

    return labels


def load_simulation_patches(
    patch_set: Literal["cmb", "poisson"],
    cmb_dir: Path,
    cerebellum_subsampling: str,
    simulation_patches_file: Path,
) -> list[mne.Label]:
    """Load the cerebellar patches simulated as ground truth, in patch order.

    "cmb" gives the CMB atlas patches (hemi "rh"), "poisson" the Poisson disc patches
    saved by make_simulation_patches.py.
    """
    if patch_set == "cmb":
        with open(cmb_dir / "data" / "cerebellum_geo", "rb") as f:
            cerebellum_geo = pickle.load(f)
        return get_subsampled_cerebellum_labels(
            cerebellum_geo,
            cerebellum_subsampling,
            set_hemi_cerebellum=False,
            copy_labels=True,
        )
    if patch_set == "poisson":
        return joblib.load(simulation_patches_file)
    raise ValueError(f"Unknown patch set {patch_set!r}")


# Also by Seela
def get_mean_triangle_side_length(rr: np.ndarray, tris: np.ndarray) -> float:
    # vertices
    v1, v2, v3 = rr[tris[:, 0], :], rr[tris[:, 1], :], rr[tris[:, 2], :]
    # triangle side length
    tsl = np.concatenate(
        (
            np.linalg.norm(v1 - v2, axis=1, keepdims=True),
            np.linalg.norm(v1 - v3, axis=1, keepdims=True),
            np.linalg.norm(v2 - v3, axis=1, keepdims=True),
        ),
        axis=1,
    )
    return np.mean(tsl)


def print_stats_for_source_space(space: dict) -> None:
    """Print number of vertices and triangles in a source space."""
    print(f"Number of vertices: {space['rr'].shape[0]:,}")
    print(f"Number of triangles: {space['tris'].shape[0]:,}")
    print(f"Number of vertices in subsampled surface: {len(space['vertno']):,}")
    if space.get("use_tris") is not None:
        print(
            f"Number of triangles in subsampled surface: {space['use_tris'].shape[0]:,}"
        )
    else:
        print(
            "No information about triangles in subsampled surface. (use_tris is None)"
        )
    print(
        f"Mean triangle side length: {get_mean_triangle_side_length(space['rr'], space['tris']) * 1000:.4f} mm"
    )
    if space.get("use_tris") is not None:
        print(
            f"Mean triangle side length in subsampled surface: {get_mean_triangle_side_length(space['rr'], space['use_tris']) * 1000:.4f} mm"
        )
    else:
        print(
            "No information about triangles in subsampled surface. (use_tris is None)"
        )


def get_patch_activation_data_for_plotting(
    patch_index: int,
    fwd: mne.Forward,
    cb_data: dict,
    cerebellum_subsampling: Literal["sparse", "dense"],
    mixed_source_space: bool = False,
) -> np.ndarray:
    """Get activation data for a specific cerebellum patch, ready to be plotted."""
    if mixed_source_space:
        # Handle modern mixed source space with cerebellum and cortex.
        cb_src = fwd["src"][2]
    else:
        # Fall back to hack.
        cb_src = fwd["src"][1]

    cerebellum_labels = get_subsampled_cerebellum_labels(
        cb_data, subsampling=cerebellum_subsampling, set_hemi_cerebellum=True
    )
    # These indices are within specified subsampling.
    patch_vertices = cerebellum_labels[patch_index].vertices
    cb_fwd_vertices = cb_src["vertno"]

    active_vertices_mask = np.isin(cb_fwd_vertices, patch_vertices)
    cerebellum_active_mask = np.zeros(cb_src["nuse"])
    cerebellum_active_mask[active_vertices_mask] = 1

    cb_plot_data = cmb.visualization.morph_cerebellum_data(
        cerebellum_active_mask, cb_src, cb_data, cerebellum_subsampling
    )
    return cb_plot_data


def calculate_cerebellum_patch_areas(
    cerebellum_src: dict,
    cb_data: dict,
    cerebellum_subsampling: Literal["sparse", "dense"],
    only_used_verts: bool = False,
) -> np.ndarray:
    """Calculate the area of each cerebellum patch in the subsampled source space.

    Parameters
    ----------
    cerebellum_src : dict
        The cerebellum source space.
    cb_data : dict
        The cerebellum geometry data.
    cerebellum_subsampling : Literal["sparse", "dense"]
        The subsampling strategy for the cerebellum.
    only_used_verts : bool, optional
        Whether to only sum the areas of vertices that are in use in the source space. Default is False, which sums all vertices in the patch.

    Returns
    -------
    patch_areas : np.ndarray
        The area of each cerebellum patch.
    """
    cerebellum_labels = get_subsampled_cerebellum_labels(
        cb_data, subsampling=cerebellum_subsampling, set_hemi_cerebellum=True
    )
    # Get areas for all vertices in the cerebellum source space.
    cerebellum_vert_areas = calculate_vertex_areas(
        cerebellum_src["rr"], cerebellum_src["tris"]
    )
    # Sum the areas for each patch based on the vertices in that patch.
    patch_areas = []
    for label in cerebellum_labels:
        if only_used_verts:
            patch_indices = np.intersect1d(label.vertices, cerebellum_src["vertno"])
        else:
            patch_indices = label.vertices
        patch_area = np.sum(cerebellum_vert_areas[patch_indices])
        patch_areas.append(patch_area)

    return np.array(patch_areas, dtype=np.float64)


def get_plot_data_from_stc(
    stc: mne.SourceEstimate | mne.MixedSourceEstimate,
    fwd_src: mne.SourceSpaces,
    time: float,
    cerebellum_geo: dict,
    cerebellum_subsampling: Literal["sparse", "dense"],
    cerebellum_idx: int = 1,
):
    if cerebellum_idx not in [1, 2]:
        raise ValueError(
            f"Invalid cerebellum index: {cerebellum_idx}. Must be 1 or 2 for mixed source space."
        )
    if cerebellum_idx == 1:
        n_cortex_verts = fwd_src[0]["nuse"]
        fwd_cortex_src = fwd_src[0]
        fwd_cerebellum_src = fwd_src[1]
    else:
        n_cortex_verts = fwd_src[0]["nuse"] + fwd_src[1]["nuse"]
        fwd_cortex_src = cmb.join_cortical_source_spaces(fwd_src[:2])
        fwd_cerebellum_src = fwd_src[2]
    assert isinstance(fwd_cortex_src, dict)
    assert isinstance(fwd_cerebellum_src, dict)

    stc_data = stc.data
    assert isinstance(stc_data, np.ndarray)

    time_idx = stc.time_as_index(time)[0]

    cortex_data = stc_data[:n_cortex_verts, time_idx]
    cerebellum_data = stc_data[n_cortex_verts:, time_idx]

    cortex_data = cmb.visualization.morph_cortex_data(
        cort_data=cortex_data,
        fwd_cortex_src=fwd_cortex_src,
        smooth=None,
    )
    cerebellum_data = cmb.visualization.morph_cerebellum_data(
        data=cerebellum_data,
        fwd_cerebellum_src=fwd_cerebellum_src,
        cerebellum_geo=cerebellum_geo,
        subsampling=cerebellum_subsampling,
        smoothing_steps=0,
    )

    return cortex_data, cerebellum_data


def convert_to_dipole_source_space(
    src: mne.SourceSpaces,
    src_index: int,
    dipole_vertex_indices: np.ndarray,
    dipole_orientations: np.ndarray,
    copy: bool = True,
) -> mne.SourceSpaces:
    """Convert the source space on specific index to consist of dipoles.

    Parameters
    ----------
    src : mne.SourceSpaces
        The source spaces containing the source to convert.
    src_index : int
        The index on which the source space to convert exists.
    dipole_vertex_indices : np.ndarray
        The vertex indices of the target source space to which place the dipoles.
        Shape (n_dipoles,).
    dipole_orientations : np.ndarray
        The orientations of the dipoles. Will be normalized to unit length vectors.
        Shape (n_dipoles, 3).
    copy : bool, optional
        If True (default), a copy of the source space is returned. If False, the source space is modified in place.

    Returns
    -------
    mne.SourceSpaces
        The source spaces with the specified source space converted to dipoles.
    """
    if dipole_vertex_indices.shape[0] != dipole_orientations.shape[0]:
        raise ValueError(
            "The number of dipole vertex indices must match the number of dipole orientations. "
            f"Got {dipole_vertex_indices.shape[0]} vertex indices and {dipole_orientations.shape[0]} orientations."
        )
    # Ensure unit vectors.
    amplitudes = np.linalg.norm(dipole_orientations, axis=1)
    amplitude_zero_mask = amplitudes == 0
    if np.any(amplitude_zero_mask):
        zero_count = np.sum(amplitude_zero_mask)
        warnings.warn(
            f"{zero_count} dipole orientations have zero magnitude. Dropping these dipoles.",
            category=UserWarning,
            stacklevel=2,
        )
        dipole_orientations = dipole_orientations[~amplitude_zero_mask, :]
        dipole_vertex_indices = dipole_vertex_indices[~amplitude_zero_mask]

    dipole_unit_normals = dipole_orientations / np.linalg.norm(
        dipole_orientations, axis=1, keepdims=True
    )
    unique_verts, unique_idx = np.unique(
        dipole_vertex_indices, return_index=True, sorted=True
    )
    if len(unique_verts) < len(dipole_vertex_indices):
        duplicate_count = len(dipole_vertex_indices) - len(unique_verts)
        warnings.warn(
            f"{duplicate_count} dipoles will be ignored because they share a vertex with another dipole. Choosing first unique dipole for each vertex.",
            category=UserWarning,
            stacklevel=2,
        )
    dipole_vertex_indices = unique_verts.astype(np.int32)  # int32 for MNE compatibility
    dipole_unit_normals = dipole_unit_normals[unique_idx]

    src_dipole = src.copy() if copy else src
    src_to_convert = src_dipole[src_index]
    assert isinstance(src_to_convert, dict)

    # Set vertices
    src_to_convert["vertno"] = dipole_vertex_indices
    src_to_convert["nuse"] = len(dipole_vertex_indices)
    verts_in_use = np.zeros(src_to_convert["np"], dtype=np.int32)
    verts_in_use[dipole_vertex_indices] = 1
    src_to_convert["inuse"] = verts_in_use

    # Set used triangulation
    src_to_convert["use_tris"] = None
    src_to_convert["nuse_tri"] = 0

    # Set normals to be dipole normals
    src_to_convert["nn"][dipole_vertex_indices] = dipole_unit_normals

    return src_dipole


# By Seela
def triangle_normals(rr, tris, normalize=True):
    """Compute unit normals of the triangle faces."""
    i1, i2, i3 = tris.T  # indices of triangle vertices

    # calculate vertex normals
    r1, r2, r3 = rr[i1, :], rr[i2, :], rr[i3, :]
    tri_nn = mne.surface.fast_cross_3d((r2 - r1), (r3 - r1))

    if normalize:
        mne.surface._normalize_vectors(tri_nn)

    return tri_nn


# By Seela
def vertex_areas(src):
    """The area represented by each vertex in the source space.
    Defined as 1/3 of the total area of triangles connected to the vertex."""
    areas = []

    for s in src:
        rr, tris = s["rr"], s["use_tris"]
        nn = triangle_normals(rr, tris, normalize=False)
        tris_areas = 1 / 2 * np.linalg.norm(nn, axis=1)

        # mapping from each vertex to connected faces
        v2t = [[] for _ in range(rr.shape[0])]
        for i, (a, b, c) in enumerate(tris):
            v2t[a].append(i)
            v2t[b].append(i)
            v2t[c].append(i)
        v2t = [np.array(lst, dtype=int) for lst in v2t]

        # calculate desired areas
        s_areas = np.array(
            [1 / 3 * np.sum(tris_areas[v2t[v]]) for v in range(rr.shape[0])]
        )

        # select used vertices (unused have 0 area)
        areas.append(s_areas[s["vertno"]])

    return np.concatenate(areas)


# By Seela
def forward_to_current_density(fwd):
    # ensure normal constraint
    fwd = mne.convert_forward_solution(fwd, force_fixed=True, verbose="ERROR")

    # scale lead field with vertex areas
    vert_areas = vertex_areas(fwd["src"])
    vert_areas_free = np.repeat(vert_areas, repeats=3)
    fwd["sol"]["data"] *= vert_areas
    fwd["_orig_sol"] *= vert_areas_free

    return fwd


def calculate_triangle_areas(rr: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """
    Calculate the area of each triangle in a FreeSurfer mesh.

    Parameters
    ----------
    rr : np.ndarray
        Array of shape (n_vertices, 3) containing the 3D coordinates of the vertices.
    tris : np.ndarray
        Array of shape (n_triangles, 3) containing the indices of the vertices forming each triangle.

    Returns
    -------
    np.ndarray
        Array of shape (n_triangles,) containing the area of each triangle in same units as the input coordinates.
    """
    # Get indices of triangle vertices.
    verts_1 = tris[:, 0].astype(np.int32, copy=False)
    verts_2 = tris[:, 1].astype(np.int32, copy=False)
    verts_3 = tris[:, 2].astype(np.int32, copy=False)
    # Extract the 3D coordinates for the three vertices of each triangle.
    r1 = rr[verts_1, :]
    r2 = rr[verts_2, :]
    r3 = rr[verts_3, :]

    # Calculate the area of each triangle using the cross product.
    tri_normals = np.cross((r2 - r1), (r3 - r1))
    return 0.5 * np.linalg.norm(tri_normals, axis=1)


def normalize_stc(stc: mne.SourceEstimate, divisors: np.ndarray) -> mne.SourceEstimate:
    """Divide the data in a SourceEstimate by a 1D array of divisors.

    Parameters
    ----------
    stc : mne.SourceEstimate
        The source estimate to normalize.
    divisors : np.ndarray
        A 1D array of divisors with length equal to the number of dipoles in the source estimate.

    Returns
    -------
    mne.SourceEstimate
        A new SourceEstimate with the data normalized by the divisors.
    """
    data = stc.data
    assert isinstance(data, np.ndarray)
    n_dipoles = data.shape[0]

    if divisors.shape[0] != n_dipoles:
        raise ValueError(
            f"Length of divisors ({divisors.shape[0]}) does not match number of dipoles in stc ({n_dipoles})."
        )

    normalized_stc = stc.copy()  # deepcopy
    normalized_stc.data = data / divisors[:, None]

    return normalized_stc


def calculate_vertex_areas(rr: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Calculate the area represented by each vertex in a source space.

    The area for each vertex is defined as 1/3 of the total area of triangles connected
    to that vertex.
    """
    assert isinstance(rr, np.ndarray) and isinstance(tris, np.ndarray)
    triangle_areas = calculate_triangle_areas(rr, tris)
    divided_areas = triangle_areas / 3.0

    vertex_areas = np.zeros(rr.shape[0], dtype=triangle_areas.dtype)
    # Accumulate vertex areas using np.add.at to handle repeated indices correctly.
    np.add.at(vertex_areas, tris[:, 0], divided_areas)
    np.add.at(vertex_areas, tris[:, 1], divided_areas)
    np.add.at(vertex_areas, tris[:, 2], divided_areas)

    return vertex_areas


def calculate_source_areas_with_patch_info(src_space: dict) -> np.ndarray:
    """Calculate the area represented by each source vertex using patch information."""
    if "pinfo" not in src_space or "patch_inds" not in src_space:
        raise ValueError(
            "Source space must contain 'pinfo' and 'patch_inds' for patch area calculation."
        )
    if len(src_space["vertno"]) != len(src_space["patch_inds"]):
        raise ValueError(
            "Length of 'vertno' must match length of 'patch_inds' in source space."
        )
    vertex_areas = calculate_vertex_areas(src_space["rr"], src_space["tris"])
    assert vertex_areas.shape[0] == len(src_space["rr"]), (
        "Vertex areas array length should match number of vertices in source space."
    )
    source_vert_to_dense_verts = src_space["pinfo"]

    patch_areas = []
    # Loop over retained patch indices
    for patch_idx in src_space["patch_inds"]:
        # Get vertices corresponding to the current patch index
        dense_verts = source_vert_to_dense_verts[patch_idx]

        patch_area = vertex_areas[dense_verts].sum()
        patch_areas.append(patch_area)

    return np.array(patch_areas)


def calculate_source_areas(src_space: dict) -> np.ndarray:
    """Get the area represented by each **used** source vertex."""
    if src_space.get("use_tris") is None:
        raise ValueError(
            "Source space must have 'use_tris' defined to calculate source areas."
        )
    vert_areas = calculate_vertex_areas(
        rr=src_space["rr"],
        tris=src_space["use_tris"],  # Using the subsampled triangles!
    )
    # Select used vertices in the subsampled source space (others have area 0)
    return vert_areas[src_space["vertno"]]


def apply_source_weights_to_forward(fwd, weights: np.ndarray, copy=True) -> mne.Forward:
    """Apply source weights to the forward solution.

    Parameters
    ----------
    fwd : mne.Forward
        The forward solution to which the weights will be applied.
    weights : np.ndarray
        A 1D array of source weights to apply. The length must match the number of dipoles in the forward solution.
    copy : bool, optional
        If True (default), a copy of the forward solution is returned. If False, the forward solution is modified in place.

    Returns
    -------
    mne.Forward
        The forward solution with the source weights applied.
    """
    fwd = fwd.copy() if copy else fwd  # fwd.copy() is a deep copy
    n_cols = fwd["sol"]["data"].shape[1]

    # Handle fixed vs. free orientations
    if n_cols == len(weights) * 3:
        print("Free orientation detected. Repeating weights for each dipole.")
        weights_fwd = np.repeat(weights, 3)
    elif n_cols == len(weights):
        print("Fixed orientation detected. Using weights as is.")
        weights_fwd = weights
    else:
        raise ValueError("Mismatch between forward columns and dipole count.")

    # Scale the leadfield matrix columns
    fwd["sol"]["data"] *= weights_fwd

    return fwd


def convert_source_areas_to_source_weights(
    areas: np.ndarray, depth: float | None = 0.8, inverse_params: dict | None = None
) -> np.ndarray:
    """Convert source areas to source weights for current density scaling.

    In the case of no depth weighting, the weights are simply the square root of the areas.
    If depth weighting is applied, the weights are scaled by the depth prior computed from the forward solution and inverse parameters.

    Parameters
    ----------
    areas : np.ndarray
        Array of source areas for each dipole.
    depth : float | None, optional
        Depth weighting exponent. If None, no depth weighting is applied. Default is 0.8.
    inverse_params : dict | None, optional
        Dictionary containing the parameters needed to compute the depth prior. Must contain keys:
        'forward', 'info', 'noise_cov', 'fixed', 'rank', 'use_cps'. Required if depth is not None.

    Returns
    -------
    np.ndarray
        Array of source weights for each dipole. Shape is the same as `areas`.
    """
    from mne.minimum_norm.inverse import _prepare_forward

    if depth is None:
        return np.sqrt(areas)

    if inverse_params is None or not all(
        key in inverse_params
        for key in ["forward", "info", "noise_cov", "fixed", "rank", "use_cps"]
    ):
        raise ValueError(
            "inverse_params must be provided with keys: 'forward', 'info', 'noise_cov', 'fixed', 'rank', 'use_cps' to compute depth weighting."
        )
    # Put custom depth weighting exponent and otherwise use defaults from make_inverse_operator.
    depth_weighting_params = {
        "exp": depth,
        "limit": 10.0,
        "limit_depth_chs": True,
        "combine_xyz": "spectral",
        "allow_fixed_depth": False,
    }
    print(
        "Calling MNE's _prepare_forward to compute depth prior for current density scaling..."
    )
    result = _prepare_forward(
        loose=0 if inverse_params["fixed"] else 0.2,  # default in make_inverse_operator
        pca="white",  # always pca="white" in make_inverse_operator
        **inverse_params,
        **depth_weighting_params,
    )
    depth_prior = np.asarray(result[3])  # extract just the depth prior from the result

    # Handle free orientations case.
    if len(depth_prior) == len(areas) * 3:
        print(
            "Handling free orientation: extracting depth weights for X, Y, Z orientations."
        )
        # Extract the weights for X, Y, and Z orientations
        x_weights = depth_prior[0::3]
        y_weights = depth_prior[1::3]
        z_weights = depth_prior[2::3]
        if not (
            np.allclose(x_weights, y_weights) and np.allclose(x_weights, z_weights)
        ):
            raise ValueError(
                "Safety check failed: The depth weights for the X, Y, and Z "
                "orientations of the dipoles are not identical."
            )
        depth_prior = x_weights
    elif len(depth_prior) != len(areas):
        raise ValueError(
            f"Shape mismatch: depth_prior has {len(depth_prior)} elements, "
            f"but areas has {len(areas)} elements."
        )

    return np.sqrt(depth_prior) * np.sqrt(areas)


def simulate_stc_data(
    fwd: mne.Forward,
    label: mne.Label,
    cerebellum_areas: np.ndarray,
    waveform: np.ndarray,
    current_density: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate source time courses for a given cerebellum patch.

    Calculates current dipole moments for each vertex in the label by multiplying the vertex area
    by the source current density and applying the provided waveform over time.

    Parameters
    ----------
    fwd : mne.Forward
        The forward solution containing the source space.
    label : mne.Label
        The label corresponding to the cerebellum patch to simulate.
    cerebellum_areas : np.ndarray
        The area of each source vertex in the cerebellum source space.
    waveform : np.ndarray
        The time course waveform to apply to the active vertices.
    current_density : float, optional
        The source current density in Am/m^2. Default is 1e-3.

    Returns
    -------
    data : np.ndarray
        Simulated source time course data of shape (n_sources, n_times), where n_sources
        is the number of sources in the forward solution and n_times is the length of the waveform. Has many zeros!
    data_label : np.ndarray
        The simulated source time course data for the label, of shape (n_label_vertices, n_times).
    """
    if fwd["src"][1]["nuse"] != cerebellum_areas.shape[0]:
        raise ValueError(
            "Mismatch between cerebellum areas and forward solution source space."
        )
    # Get the vertices in the forward solution that correspond to the label.
    verts_idx, vertices_mask = cerebellum_label_to_forward_indices(
        label, fwd["src"], cerebellum_idx=1
    )
    # Convert cerebellum source areas to vertex amplitudes using the source current density.
    vertex_amplitudes = cerebellum_areas[vertices_mask] * current_density

    # shape of data: (n_sources, n_times)
    data_label = vertex_amplitudes[:, np.newaxis] * waveform[np.newaxis, :]

    data = np.zeros((fwd["nsource"], waveform.shape[0]), dtype=np.float64)
    data[verts_idx, :] = data_label

    return data, data_label


def cerebellum_label_to_forward_indices(
    label: mne.Label, fwd_src: mne.SourceSpaces, cerebellum_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    """Get the indices of the forward solution corresponding to a given label.

    Parameters
    ----------
    label : mne.Label
        The label for which to find the corresponding forward solution indices.
    fwd_src : mne.SourceSpaces
        The source spaces in the forward solution.
    cerebellum_idx : int
        The index of the cerebellum source space in the forward solution.

    Returns
    -------
    fwd_indices : np.ndarray
        The indices in the forward solution corresponding to the vertices in the label.
    vertices_mask : np.ndarray
        A boolean of shape (n_cerebellum_vertices,) indicating which vertices in the cerebellum source space are in the label.
    """
    if cerebellum_idx != 1:
        raise ValueError(
            f"Only implemented for cerebellum_idx=1. Got {cerebellum_idx}."
        )
    cb_src = fwd_src[1]
    cb_fwd_vertices = cb_src["vertno"]
    vertices_mask = np.isin(cb_fwd_vertices, label.vertices)
    n_cortex_verts = fwd_src[0]["nuse"]

    fwd_indices = np.nonzero(vertices_mask)[0] + n_cortex_verts

    return fwd_indices, vertices_mask


def remove_outliers_iqr(
    arr: ArrayLike, multiplier: float = 1.5
) -> tuple[NDArray, NDArray]:
    """Remove outliers from an array using the interquartile range (IQR) method.

    Parameters
    ----------
    arr: array-like
        Input array from which to remove outliers.
    multiplier: float, optional
        The multiplier for the IQR to define the outlier threshold. Default is 1.5.

    Returns
    -------
    cleaned_array: np.ndarray
        The array with outliers removed.
    not_outlier_mask: np.ndarray
        A boolean array indicating which elements are not outliers.

    """
    arr = np.asarray(arr)

    q1 = np.percentile(arr, 25)
    q3 = np.percentile(arr, 75)
    iqr = q3 - q1

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    not_outlier_mask = (arr >= lower) & (arr <= upper)

    return arr[not_outlier_mask], not_outlier_mask


def calculate_snr(
    evoked_clean: mne.Evoked, cov: mne.Covariance, time: float
) -> tuple[float, float]:
    """
    Calculates the theoretical Signal-to-Noise Ratio (SNR) at a specific time point.

    Computes the SNR in 'whitened' space, where the noise variance
    is normalized to 1 across all channels based on the noise covariance matrix.

    Parameters
    ----------
    evoked_clean : mne.Evoked
        The simulated evoked data WITHOUT noise added (nave=1).
    cov : mne.Covariance
        The noise covariance matrix used for the simulation.
    time : float
        The time in seconds to evaluate the SNR.

    Returns
    -------
    power_snr : float
        The Power SNR (mean squared amplitude of the whitened signal).
    amplitude_snr : float
        The Amplitude SNR (square root of Power SNR).
    """
    # 1. Ensure we only evaluate MEG channels
    evoked_meg = evoked_clean.copy().pick("meg")

    # 2. Compute the whitener matrix from the noise covariance
    whitener_result = mne.cov.compute_whitener(
        evoked_meg.info, cov, picks="meg", verbose=False
    )
    whitener = whitener_result[0]
    ch_names = whitener_result[1]

    # 3. Align channels and apply the whitener
    evoked_meg = evoked_meg.pick(ch_names)
    whitened_data = np.dot(whitener, evoked_meg.data)

    # 4. Extract the data at the exact peak time
    peak_idx = evoked_meg.time_as_index(time)[0]
    peak_amplitudes = whitened_data[:, peak_idx]

    # 5. Calculate SNR
    # In whitened space, the baseline noise variance is exactly 1.0.
    # Therefore, the mean squared signal amplitude IS the Power SNR.
    power_snr = np.mean(peak_amplitudes**2)
    amplitude_snr = np.sqrt(power_snr)

    return power_snr, amplitude_snr


def patch_values_to_surface(
    patch_df: pd.DataFrame,
    values_column: str,
    fwd_cerebellum_src: dict,
    cerebellum_geo: dict,
    cerebellum_subsampling: Literal["sparse", "dense"],
) -> np.ndarray:
    """Spread each patch's value to its sources and morph to the cerebellar mesh.

    Parameters
    ----------
    patch_df : pd.DataFrame
        DataFrame containing patch information, including the vertices and values.
    values_column : str
        The name of the column in the DataFrame that contains the values to be spread.
    fwd_cerebellum_src : dict
        The cerebellum source space from the forward solution.
    cerebellum_geo : dict
        The cerebellum geometry data.
    cerebellum_subsampling : "sparse" | "dense"
        The subsampling strategy for the cerebellum.
    """
    source_values = np.zeros(fwd_cerebellum_src["nuse"])
    patch_to_vertices = patch_df["patch_vertices"]
    values = patch_df[values_column]

    for vertices, value in zip(patch_to_vertices, values):
        source_values[np.isin(fwd_cerebellum_src["vertno"], vertices)] = value

    return cmb.visualization.morph_cerebellum_data(
        source_values, fwd_cerebellum_src, cerebellum_geo, cerebellum_subsampling
    )


def check_outputs_do_not_exist(
    output_files: Iterable[Path], overwrite: bool, n_shown: int = 5
) -> None:
    """Raise if any output file already exists and overwrite is False.

    Call this before any computation, so that a rerun fails immediately instead of
    only when the results are written.

    Parameters
    ----------
    output_files : Iterable[Path]
        The files the script writes.
    overwrite : bool
        If True, existing files are allowed and nothing is checked.
    n_shown : int, optional
        How many of the existing files to list in the error message. Default is 5.
    """
    if overwrite:
        return
    existing = [str(f) for f in output_files if Path(f).exists()]
    if existing:
        shown = existing[:n_shown]
        if len(existing) > n_shown:
            shown.append(f"... and {len(existing) - n_shown} more")
        raise FileExistsError(
            f"{len(existing)} output files already exist and overwrite is False: "
            f"{shown}"
        )
