"""Numerical helpers for the Blender MCP arm-versus-torso repair workflow."""

import math

import numpy as np


def cubic_basis(frames, start, end, spacing=12):
    """Evaluate a uniform cubic B-spline on one timeline window."""
    frames = np.atleast_1d(np.asarray(frames, dtype=float))
    if spacing <= 0 or end < start or np.any((frames < start) | (frames > end)):
        raise ValueError("Spline frames must be inside a valid window")
    position = (frames - start) / spacing
    segment = np.floor(position).astype(int)
    u = position - segment
    weights = np.column_stack((
        (1 - u) ** 3,
        3 * u ** 3 - 6 * u ** 2 + 4,
        -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1,
        u ** 3,
    )) / 6
    basis = np.zeros((len(frames), math.floor((end - start) / spacing) + 4))
    basis[np.arange(len(frames))[:, None], segment[:, None] + np.arange(4)] = weights
    return basis


def solve_contacts(initial, hessian, rhs, contacts, iterations=12):
    """Minimize the quadratic motion cost with squared hinge contact terms.

    Each contact is (indices, jacobian, target, weight). The hinge is active
    where jacobian @ controls[indices] is smaller than target. Supply a
    positive definite hessian, including a small diagonal if needed.
    """
    controls = np.array(initial, dtype=float, copy=True)
    contacts = tuple(contacts)

    def objective(values):
        cost = float(values @ hessian @ values - 2 * rhs @ values)
        for indices, jacobian, target, weight in contacts:
            deficit = np.maximum(0, target - jacobian @ values[indices]) * weight
            cost += float(deficit @ deficit)
        return cost

    for _ in range(iterations):
        local_hessian = hessian.copy()
        local_rhs = rhs.copy()
        for indices, jacobian, target, weight in contacts:
            active = target > jacobian @ controls[indices]
            if not active.any():
                continue
            rows = jacobian[active] * weight
            goals = target[active] * weight
            local_hessian[np.ix_(indices, indices)] += rows.T @ rows
            local_rhs[indices] += rows.T @ goals
        step = np.linalg.solve(local_hessian, local_rhs) - controls
        if np.max(np.abs(step)) < 1e-6:
            break
        before = objective(controls)
        for fraction in (1, .5, .25, .125, .0625, .03125):
            candidate = controls + fraction * step
            if objective(candidate) < before - 1e-13:
                controls = candidate
                break
        else:
            break
    return controls