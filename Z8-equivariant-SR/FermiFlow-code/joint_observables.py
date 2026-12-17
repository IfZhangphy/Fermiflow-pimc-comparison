"""Equal-time geometry and chain-preserving signed block statistics."""

from __future__ import annotations

import numpy as np


RADIAL_EDGES = np.linspace(0.0, 6.0, 81)
PAIR_EDGES = np.linspace(0.0, 12.0, 121)
ANGLE_EDGES = np.linspace(0.0, 180.0, 46)
JOINT_EDGES = np.linspace(0.0, 6.0, 41)
GAP_EDGES = np.linspace(0.0, 6.0, 81)


def signed_geometry(paths, signs, strength=8.0):
    """Return sums over measurements after averaging beads, never over labels."""
    paths = np.asarray(paths, dtype=np.float64)
    signs = np.asarray(signs, dtype=np.float64)
    if paths.ndim != 4 or paths.shape[-1] != 2 or len(paths) != len(signs):
        raise ValueError("expected paths (measurement, bead, particle, 2) and one sign per measurement")
    time_count, beads, n, _ = paths.shape
    if n < 3 or not np.isfinite(paths).all() or not np.isin(signs, [-1, 1]).all():
        raise ValueError("finite coordinates, at least three particles, and +/-1 signs required")
    x = paths.reshape(time_count * beads, n, 2)
    weights = np.repeat(signs, beads) / beads
    radii = np.linalg.norm(x, axis=-1)
    order = np.argsort(radii, axis=1)
    ranked = np.take_along_axis(radii, order, axis=1)
    ranked_x = np.take_along_axis(x, order[:, :, None], axis=1)
    pair_i, pair_j = np.triu_indices(n, 1)
    pairs = np.linalg.norm(x[:, pair_i] - x[:, pair_j], axis=-1)
    if np.any(pairs == 0):
        raise ValueError("coincident particles")
    outer = ranked_x[:, 1:]
    angles = np.arctan2(outer[:, :, 1], outer[:, :, 0])
    outer_i, outer_j = np.triu_indices(n - 1, 1)
    angular_difference = np.degrees(np.abs(np.angle(np.exp(
        1j * (angles[:, outer_i] - angles[:, outer_j])
    ))))

    def average(values):
        return np.tensordot(weights, values, axes=(0, 0))

    inner_number = (radii < 1.65).sum(axis=1)
    result = {
        "rank_radial_counts": np.stack([
            np.histogram(ranked[:, k], RADIAL_EDGES, weights=weights)[0]
            for k in range(n)
        ]),
        "rank_shell_counts": average(((ranked > 1.0) & (ranked < 2.0)).astype(float)),
        "rank_shoulder_counts": average(((ranked > 1.0) & (ranked < 1.65)).astype(float)),
        "rank_mean_radius": average(ranked),
        "inner_occupancy": np.bincount(inner_number, weights=weights, minlength=n + 1),
        "joint_r1_r2": np.histogram2d(
            ranked[:, 0], ranked[:, 1], bins=(JOINT_EDGES, JOINT_EDGES), weights=weights,
        )[0],
        "pair_probability": np.histogram(
            pairs.ravel(), PAIR_EDGES, weights=np.repeat(weights, len(pair_i)),
        )[0] / len(pair_i),
        "outer_angle_probability": np.histogram(
            angular_difference.ravel(), ANGLE_EDGES,
            weights=np.repeat(weights, len(outer_i)),
        )[0] / len(outer_i),
        "radial_gap_probability": np.histogram(
            ranked[:, 1] - ranked[:, 0], GAP_EDGES, weights=weights,
        )[0],
        "shell_count": average(((radii > 1.0) & (radii < 2.0)).sum(axis=1)),
        "shoulder_count": average(((radii > 1.0) & (radii < 1.65)).sum(axis=1)),
        "inner_count": average(inner_number),
        "outer_peak_count": average(((radii > 2.4) & (radii < 3.3)).sum(axis=1)),
        "tail_count": average((radii > 3.3).sum(axis=1)),
        "close_pair_count": average((pairs < 1.0).sum(axis=1)),
        "mean_radius": average(radii.mean(axis=1)),
        "mean_radius_squared": average((radii**2).mean(axis=1)),
        "center_of_mass_R2": average(np.sum(x.mean(axis=1)**2, axis=1)),
        "trap_potential": average(0.5 * np.sum(x**2, axis=(1, 2))),
        "coulomb_potential": average(strength * np.sum(1.0 / pairs, axis=1)),
        "outer_fivefold_order": average(np.abs(np.exp(5j * angles).mean(axis=1))**2),
        "radial_gap": average(ranked[:, 1] - ranked[:, 0]),
    }
    return {key: np.asarray(value) for key, value in result.items()}


def pack(values):
    keys = list(values)
    shapes = [list(values[key].shape) for key in keys]
    vector = np.concatenate([values[key].ravel() for key in keys])
    return vector, {"keys": keys, "shapes": shapes}


def unpack(vector, layout):
    offset, result = 0, {}
    for key, shape in zip(layout["keys"], layout["shapes"]):
        size = int(np.prod(shape, dtype=int))
        result[key] = np.asarray(vector[offset:offset + size]).reshape(shape)
        offset += size
    if offset != len(vector):
        raise ValueError("vector and layout disagree")
    return result


def ratio_statistics(numerators, denominators):
    """Delete-one-block jackknife; caller supplies equal-sized independent groups."""
    numerators = np.asarray(numerators, dtype=float)
    denominators = np.asarray(denominators, dtype=float)
    if len(numerators) < 2 or len(numerators) != len(denominators):
        raise ValueError("at least two equal-sized blocks required")
    denominator = denominators.sum()
    leave_denominator = denominator - denominators
    if abs(denominator) < 1e-12 or np.any(np.abs(leave_denominator) < 1e-12):
        raise ValueError("unresolved signed denominator")
    estimate = numerators.sum(axis=0) / denominator
    replicas = (numerators.sum(axis=0) - numerators) / leave_denominator[:, None]
    variance = (len(replicas) - 1) / len(replicas) * np.sum(
        (replicas - replicas.mean(axis=0))**2, axis=0,
    )
    return estimate, np.sqrt(variance)


def reblock_chains(chains, factor):
    """Join consecutive blocks separately in each chain, never across seeds."""
    numerators, denominators = [], []
    for chain in chains:
        count = len(chain["denominators"])
        if count % factor:
            raise ValueError("each chain's base blocks must divide the reblocking factor")
        numerators.append(chain["numerators"].reshape(
            count // factor, factor, -1,
        ).sum(axis=1))
        denominators.append(chain["denominators"].reshape(count // factor, factor).sum(axis=1))
    return np.concatenate(numerators), np.concatenate(denominators)
