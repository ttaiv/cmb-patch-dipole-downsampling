import logging
import warnings
from typing import TYPE_CHECKING, Literal, NamedTuple

import mne
import numpy as np

if TYPE_CHECKING:
    from pyvista import Plotter

logger = logging.getLogger(__name__)


class DipoleFitResult(NamedTuple):
    dipole: mne.Dipole
    residual: mne.Evoked
    sources: np.ndarray
    evoked: mne.Evoked


def activate_patch_and_fit_dipole(
    fwd: mne.Forward,
    bem: mne.bem.ConductorModel,
    info: mne.Info,
    cerebellum_label: mne.Label,
    min_dist: float = 2.0,
    source_amplitude: float = 100e-9,
    accuracy: Literal["normal", "accurate"] = "accurate",
    n_jobs: int = 1,
) -> DipoleFitResult:
    """Activate a cerebellum patch and fit a dipole to the resulting sensor data.

    Parameters
    ----------
    fwd : mne.Forward
        The forward solution containing the source space and leadfield.
    bem : mne.bem.ConductorModel
        The BEM model used for dipole fitting.
    info : mne.Info
        The measurement info containing channel information.
    cerebellum_label : mne.Label
        The label representing the cerebellum patch to activate.
    min_dist : float, optional
        Minimum distance from the dipole to the inner skull surface, by default 2.0 mm.
        This is important for cerebellum!
    source_amplitude : float, optional
        The amplitude of the source activation in Amperes, by default 100e-9
    accuracy : {'normal', 'accurate'}, optional
        The accuracy level for dipole fitting, by default 'accurate'.
    n_jobs : int, optional
        The number of parallel jobs to run for dipole fitting, by default 1.
        Increasing this might not help because we are fitting only one time point.
    """
    info = info.copy()  # Avoid modifying the original info object.
    info["bads"] = []  # Clear bad channels.

    # Use fixed orientation for simulating the patch activation.
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, copy=True)

    # Get vector of source activations where patch vertices have value 'source_amplitude'
    # and rest are zeros.
    sources = get_cerebellar_patch_activation_vector(
        fwd,
        cerebellum_label,
        source_amplitude=source_amplitude,
        cerebellum_src_index=1,
    )
    # Project to sensor space.
    leadfield = fwd["sol"]["data"]
    measurement = leadfield @ sources
    evoked = mne.EvokedArray(measurement[:, None], info)
    # Remove projections to avoid affecting dipole fitting.
    evoked.del_proj("all")
    info = evoked.info  # Update info to match evoked.

    # Get diagonal covariance matrix.
    cov = mne.make_ad_hoc_cov(info)

    # Fit the Equivalent Current Dipole.
    dipole, residual = mne.fit_dipole(
        evoked,
        cov,
        bem,
        trans=fwd["mri_head_t"],
        min_dist=min_dist,
        n_jobs=n_jobs,
        accuracy=accuracy,
        rank="full",  # because ad-hoc cov is full rank
    )
    assert isinstance(dipole, mne.Dipole), (
        "Returned dipole should be an instance of mne.Dipole."
    )
    return DipoleFitResult(
        dipole=dipole, residual=residual, sources=sources, evoked=evoked
    )


class PosRestrictedDipoleFitResult(NamedTuple):
    dipole_fwd_idx: int
    dipole_cerebellum_idx: int
    dipole_pos: np.ndarray
    dipole_moment: np.ndarray
    dipole_gof: float
    sources: np.ndarray
    measurement: np.ndarray


def activate_patch_and_fit_dipole_with_pos_restriction(
    fwd_free_ori: mne.Forward,
    fwd_fixed_ori: mne.Forward,
    cerebellum_label: mne.Label,
    dipole_pos_restriction: Literal["cerebellum", "patch"] = "patch",
    source_amplitude: float = 100e-9,
) -> PosRestrictedDipoleFitResult:
    """Activate a cerebellum patch and fit a dipole to the resulting sensor data.

    The dipole position is restricted to either the entire cerebellum or just the patch.
    Fixed orientation forward solution is used project patch activation to sensor space,
    while free orientation forward solution is used for dipole fitting.

    Parameters
    ----------
    fwd_free_ori : mne.Forward
        The free orientation forward solution. Should contain only one channel type (e.g., magnetometers).
    fwd_fixed_ori : mne.Forward
        The fixed orientation forward solution. Should be exactly the same as `fwd_free_ori`
        except for the orientation of the sources.
    cerebellum_label : mne.Label
        The label representing the cerebellum patch to activate.
    dipole_pos_restriction : {'cerebellum', 'patch'}, optional
        Whether to restrict the dipole position to the entire cerebellum or just the patch,
        by default 'patch'.
    source_amplitude : float, optional
        The amplitude of the source activation in Amperes, by default 100e-9

    Returns
    -------
    dipole_fwd_idx : int
        The index of the fitted dipole in the forward solution source space (cortex + cerebellum).
    dipole_cerebellum_idx : int
        The index of the fitted dipole in the full cerebellum source space (full mesh vertex index).
    dipole_pos : np.ndarray
        The 3D position of the fitted dipole in head coordinates.
    dipole_moment : np.ndarray
        The moment of the fitted dipole.
    dipole_gof : float
        The goodness-of-fit of the fitted dipole.
    sources : np.ndarray
        The source activation vector used to generate the sensor measurement.
    measurement : np.ndarray
        The sensor measurement generated from the source activation vector.
    """
    fwd_channel_types = fwd_free_ori["info"].get_channel_types(unique=True)
    if len(fwd_channel_types) != 1:
        raise ValueError(
            "Only forward solutions with single channel type (e.g. mag) is currently supported. "
            f"Got {fwd_channel_types}."
        )
    # Get vector of source activations where patch vertices have value 'source_amplitude'
    # and rest are zeros.
    sources = get_cerebellar_patch_activation_vector(
        fwd_fixed_ori,
        cerebellum_label,
        source_amplitude=source_amplitude,
        cerebellum_src_index=1,
    )
    # Project to sensor space.
    leadfield = fwd_fixed_ori["sol"]["data"]
    measurement = leadfield @ sources

    n_cortex_vertices = len(fwd_free_ori["src"][0]["vertno"])
    n_cerebellum_vertices = len(fwd_free_ori["src"][1]["vertno"])

    if dipole_pos_restriction == "cerebellum":
        cerebellum_vertex_indices = np.arange(n_cerebellum_vertices) + n_cortex_vertices
        dipole_fwd_idx, dipole_moment, gof = _fit_dipole_with_pos_restriction(
            sensor_data=measurement,
            leadfield=fwd_free_ori["sol"]["data"],
            vertex_indices=cerebellum_vertex_indices,
        )
    elif dipole_pos_restriction == "patch":
        patch_mask = np.isin(
            fwd_free_ori["src"][1]["vertno"], cerebellum_label.vertices
        )
        patch_indices = np.nonzero(patch_mask)[0] + n_cortex_vertices
        dipole_fwd_idx, dipole_moment, gof = _fit_dipole_with_pos_restriction(
            sensor_data=measurement,
            leadfield=fwd_free_ori["sol"]["data"],
            vertex_indices=patch_indices,
        )
    else:
        raise ValueError(
            "dipole_pos_restriction must be either 'cerebellum' or 'patch'. "
            f"Got {dipole_pos_restriction}."
        )
    # dipole_fwd_idx is the index in the forward solution's source space, in which
    # first n_cortex_vertices are cortex, next n_cerebellum_vertices are cerebellum

    # index in forward solution's cerebellum source space
    cerebellum_fwd_src_idx = dipole_fwd_idx - n_cortex_vertices
    # index in the full cerebellum source space
    cerebellum_src_idx = fwd_free_ori["src"][1]["vertno"][cerebellum_fwd_src_idx]

    dipole_pos = fwd_free_ori["src"][1]["rr"][cerebellum_src_idx, :]

    return PosRestrictedDipoleFitResult(
        dipole_fwd_idx=dipole_fwd_idx,
        dipole_cerebellum_idx=cerebellum_src_idx,
        dipole_pos=dipole_pos,
        dipole_moment=dipole_moment,
        dipole_gof=gof,
        sources=sources,
        measurement=measurement,
    )


def get_cerebellar_patch_activation_vector(
    fwd: mne.Forward,
    cerebellum_label: mne.Label,
    source_amplitude: float = 1e-7,
    cerebellum_src_index: int = 1,
) -> np.ndarray:
    """Get an activation vector for a specific cerebellum patch in the forward solution."""
    if cerebellum_src_index != 1:
        raise ValueError(
            "Currently, only cerebellum_src_index=1 is supported. "
            f"Got cerebellum_src_index={cerebellum_src_index}."
        )
    n_sources = fwd["nsource"]
    cerebellum_fwd_src = fwd["src"][cerebellum_src_index]
    # Mask that selects vertices in the forward solution that are part of the cerebellum label.
    label_vertices_mask = np.isin(
        cerebellum_fwd_src["vertno"], cerebellum_label.vertices
    )
    # Translate the mask to global indices in the forward solution.
    n_cortex_vertices = fwd["src"][0]["nuse"]
    label_vertices_global = np.nonzero(label_vertices_mask)[0] + n_cortex_vertices

    # Create an activation vector with 1s for the label vertices and 0s elsewhere.
    activation = np.zeros(n_sources)
    activation[label_vertices_global] = 1 * source_amplitude

    return activation


def add_dipole_to_plot(
    plotter: "Plotter",
    dipole: mne.Dipole | tuple[np.ndarray, np.ndarray],
    scale: float | Literal["auto"] = "auto",
    color: str = "red",
    label: str = "Dipole",
) -> None:
    import pyvista as pv

    if isinstance(dipole, mne.Dipole):
        start = dipole.pos
        direction = dipole.ori * dipole.amplitude
    else:
        start, direction = dipole

    dipole_arrow = pv.Arrow(start=start, direction=direction, scale=scale)
    plotter.add_mesh(dipole_arrow, color=color, label=label)


def evaluate_dipole_position(
    dipole_pos: np.ndarray, label: mne.Label, fwd_src: dict
) -> tuple[float, float, np.ndarray]:
    """Get dipole distance from patch center and closest patch vertex.

    Parameters
    ----------
    dipole_pos : np.ndarray
        The position of the dipole in 3D space (shape should be (3,)).
    label : mne.Label
        The label representing the cerebellum patch.
    fwd_src : dict
        The source space dictionary from the forward solution.

    Returns
    -------
    dist_from_center : float
        The Euclidean distance from the dipole position to the center of the patch.
    min_dist_from_patch_surf : float
        The minimum Euclidean distance from the dipole position to the closest vertex of the patch.
    label_center : np.ndarray
        The 3D coordinates of the center of the patch.
    """
    if dipole_pos.shape != (3,):
        raise ValueError(
            "Dipole should contain only one time point. "
            f"Expected pos.shape to be (3, ), got {dipole_pos.shape}."
        )

    label_verts = np.intersect1d(label.vertices, fwd_src["vertno"])
    n_dropped_verts = len(label.vertices) - len(label_verts)
    if n_dropped_verts > 0:
        warnings.warn(
            f"{n_dropped_verts} vertices from the label were not found in the forward source space. "
            "These vertices will be ignored in distance calculations."
        )
    assert isinstance(label_verts, np.ndarray)

    # Get all vertex coordinates of the source space (head coordinates).
    rr = fwd_src["rr"]
    # Filter to the ones in label
    rr_label = rr[label_verts, :]

    label_center = rr_label.mean(axis=0)
    dist_from_center = np.linalg.norm(label_center - dipole_pos)

    dist_from_each_surf_vert = np.linalg.norm(rr_label - dipole_pos, axis=1)
    min_dist_from_patch_surf = dist_from_each_surf_vert.min()

    return float(dist_from_center), float(min_dist_from_patch_surf), label_center


def evaluate_dipoles_positions(
    dipole_positions: list[np.ndarray],
    cerebellum_labels: list[mne.Label],
    cerebellum_fwd_src: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate dipole positions for multiple fit results."""
    if len(dipole_positions) != len(cerebellum_labels):
        raise ValueError(
            "The number of dipole positions and cerebellum labels must be the same. "
            f"Got {len(dipole_positions)} positions§ and {len(cerebellum_labels)} labels."
        )
    distances_from_center = []
    distances_from_surf = []
    for label, dipole_pos in zip(cerebellum_labels, dipole_positions):
        dist_from_center, dist_from_surf, _ = evaluate_dipole_position(
            dipole_pos.squeeze(), label, cerebellum_fwd_src
        )
        distances_from_center.append(dist_from_center)
        distances_from_surf.append(dist_from_surf)

    return np.array(distances_from_center), np.array(distances_from_surf)


def _fit_dipole_with_pos_restriction_mne(
    evoked: mne.Evoked,
    cov: mne.Covariance,
    bem: mne.bem.ConductorModel,
    fwd: mne.Forward,
    positions: np.ndarray,
    min_dist: float,
    n_jobs: int,
    accuracy: Literal["normal", "accurate"],
) -> tuple[mne.Dipole, mne.Evoked]:
    best_dipole = None
    best_residual = None
    best_gof = -np.inf
    """Fit a dipole to the evoked data, restricting the dipole position to a set of candidate positions.
    
    Uses MNE's dipole fitting function for each candidate position and selects the one with the best
    goodness-of-fit (GOF). Is SLOW!
    """

    with mne.use_log_level("error"):
        for pos_candidate in positions:
            dipole, residual = mne.fit_dipole(
                evoked,
                cov,
                bem,
                pos=pos_candidate,
                trans=fwd["mri_head_t"],
                min_dist=min_dist,
                n_jobs=n_jobs,
                accuracy=accuracy,
                rank="full",  # because ad-hoc cov is full rank
            )
            assert isinstance(dipole, mne.Dipole), (
                "Fitted dipole should be instance of mne.Dipole"
            )
            if dipole.gof[0] > best_gof:
                best_gof = dipole.gof[0]
                best_dipole = dipole
                best_residual = residual

    if best_dipole is None or best_residual is None:
        raise RuntimeError("No dipole was fitted")

    return best_dipole, best_residual


def _fit_dipole_with_pos_restriction(
    sensor_data: np.ndarray, leadfield: np.ndarray, vertex_indices: np.ndarray
) -> tuple[int, np.ndarray, float]:
    if sensor_data.shape[0] != leadfield.shape[0]:
        raise ValueError("Shape mismatch between sensor data and leadfield.")

    sensor_var = np.sum(sensor_data**2)

    best_gof = -np.inf
    best_vertex_idx = None
    best_dipole_moment = None

    logger.debug("Starting the loop over %d vertices...", len(vertex_indices))
    for vertex_idx in vertex_indices:
        col_start = vertex_idx * 3
        col_end = col_start + 3

        source_leadfield = leadfield[:, col_start:col_end]
        # Basicly just linear regression
        moment, residuals, rank, _ = np.linalg.lstsq(
            source_leadfield, sensor_data, rcond=None
        )
        if rank != 3:
            warnings.warn(
                f"Leadfield for vertex {vertex_idx} is rank deficient (rank={rank}). Skipping."
            )
            continue

        # Compute Goodness of Fit
        predicted_sensor_data = source_leadfield @ moment
        residual_var = np.sum((sensor_data - predicted_sensor_data) ** 2)

        assert np.isclose(residual_var, np.sum(residuals)), (
            "Residual variance computed from residuals does not match "
            "the variance computed from the difference between sensor data and predicted data."
        )

        gof = (1 - residual_var / sensor_var) * 100

        if gof > best_gof:
            best_gof = gof
            best_vertex_idx = vertex_idx
            best_dipole_moment = moment

    return best_vertex_idx, best_dipole_moment, best_gof
