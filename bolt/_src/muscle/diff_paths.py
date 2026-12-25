"""Differentiable batched muscle paths using Bolt's fitted polynomial coefficients."""

import numpy as np
import torch
import warp as wp

from bolt.tools.generate_polynomial_evaluator import polynomial_exponents
from bolt.types import Model


def check_polynomial_paths(model: Model):
    if not model.nmuscle or sum(group.size for group in model.muscle_fn_groups) != model.nmuscle:
        raise ValueError("PolynomialPaths requires function-based paths for every muscle")


class PolynomialPaths:
    """Share monomials between muscles and between lengths and their partial derivatives."""

    def __init__(self, model: Model):
        self.nq = model.nq
        self.nmuscle = model.nmuscle
        check_polynomial_paths(model)
        self.device = torch.device(wp.device_to_torch(model.fn_path_term_coeffs.device))
        coefficients = model.fn_path_term_coeffs.numpy()
        starts = model.fn_path_term_start.numpy()
        dimensions = model.fn_path_dimension.numpy()
        orders = model.fn_path_order.numpy()
        addresses = model.fn_path_qpos_adr.numpy()

        # A sorted tuple of qpos indices represents a monomial. Repeated
        # indices encode powers and dropping one factor gives a partial.
        terms = set()
        entries = []
        arm_indices = []
        for i in range(model.nmuscle):
            dim = int(dimensions[i])
            axes = addresses[i, :dim].tolist()
            offset = self.nmuscle + len(arm_indices)
            arm_indices.extend(i * self.nq + axis for axis in axes)
            for j, powers in enumerate(polynomial_exponents(dim, int(orders[i]))):
                coeff = coefficients[starts[i] + j]
                term = tuple(sorted(a for a, p in zip(axes, powers) for _ in range(p)))
                terms.add(term)
                entries.append((term, i, coeff))
                for k, degree in enumerate(powers):
                    if degree:
                        partial = list(term)
                        partial.remove(axes[k])
                        entries.append((tuple(partial), offset + k, -degree * coeff))

        # Generate each degree by one multiply from the preceding degree.
        # This stays differentiable at zero coordinates without division by q.
        self.levels = []
        rows = {}
        previous = {}
        for degree in range(max(map(len, terms)) + 1):
            level = sorted(t for t in terms if len(t) == degree)
            if degree:
                parent = [previous[t[:-1]] for t in level]
                axis = [t[-1] for t in level]
                self.levels.append((torch.tensor(parent, device=self.device), torch.tensor(axis, device=self.device)))
            previous = {t: j for j, t in enumerate(level)}
            for t in level:
                rows[t] = len(rows)

        weights = np.zeros((len(terms), self.nmuscle + len(arm_indices)), dtype=np.float32)
        for term, column, value in entries:
            weights[rows[term], column] += value
        self.weights = torch.as_tensor(weights, device=self.device)
        self.arm_indices = torch.tensor(arm_indices, device=self.device, dtype=torch.long)

        self.muscle = self.arm_indices // self.nq
        self.coordinate = self.arm_indices % self.nq

    def compact(self, q: torch.Tensor, qdot: torch.Tensor):
        """Return lengths, speeds and one arm per fitted muscle-coordinate pair."""
        if q.ndim != 2 or q.shape[1] != self.nq or qdot.shape != q.shape:
            raise ValueError(f"q and qdot must have shape (nworld, {self.nq})")
        if q.device != self.device or qdot.device != self.device or q.dtype != qdot.dtype or not q.is_floating_point():
            raise ValueError("q and qdot must have the same floating dtype and be on the model device")

        nworld = q.shape[0]
        basis = [q.new_ones((nworld, 1))]
        for parent, axis in self.levels:
            basis.append(basis[-1].index_select(1, parent) * q.index_select(1, axis))
        values = torch.cat(basis, dim=1) @ self.weights.to(dtype=q.dtype)
        length = values[:, :self.nmuscle]
        arms = values[:, self.nmuscle:]
        velocity = q.new_zeros(length.shape)
        velocity.index_add_(1, self.muscle, -arms * qdot.index_select(1, self.coordinate))
        return length, velocity, arms

    def generalized_force(self, arms, force):
        """Reduce compact moment arms times muscle tensions into q-space forces."""
        torque = arms * force.index_select(1, self.muscle)
        return force.new_zeros((force.shape[0], self.nq)).index_add_(1, self.coordinate, torque)

    def evaluate(self, q: torch.Tensor, qdot: torch.Tensor):
        """Expand the compact arms to Bolt's (world, muscle, nq) layout for inspection."""
        length, velocity, arms = self.compact(q, qdot)
        flat = q.new_zeros((q.shape[0], self.nmuscle * self.nq))
        flat.index_copy_(1, self.arm_indices, arms)
        return length, velocity, flat.view(q.shape[0], self.nmuscle, self.nq)
