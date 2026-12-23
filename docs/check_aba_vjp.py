"""Independent float64 check of the body-level formulas in aba_vjp.md. Run with Python and NumPy."""
import numpy as np


def check(constrained):
    rng = np.random.default_rng(42)
    rand = rng.standard_normal
    parent = [0, 0, 1, 1, 2, 3]
    nb = len(parent)
    widths = [0, 3, 0, 1, 2, 1]
    nv = sum(widths)
    dofs = [slice(sum(widths[:i]), sum(widths[:i + 1])) for i in range(nb)]
    bodies = range(1, nb)
    nc = int(constrained)
    x = {'phi': rand((nb, 3)), 'H': rand((6, nv)), 'c': rand((nb, 6)), 'gyro': rand((nb, 6)),
         'F': rand((nb, 6)), 'tau': rand(nv), 'R': rand(nv)**2 + 1, 'C': rand((nc, nv)), 'b': rand(nc)}
    L = rand((nb, 6, 6))
    x['I'] = L @ L.transpose(0, 2, 1) + np.eye(6)
    seed = rand(nv)
    ground = rand(6)

    def evaluate(phi, H, c, gyro, F, tau, R, C, b, I, backward=False):
        X = np.tile(np.eye(6), (nb, 1, 1))
        for i in bodies:
            X[i, 3:, :3] = np.cross(np.eye(3), phi[i]).T
        J = np.zeros((nb, 6, nv))
        bias = np.zeros((nb, 6))
        bias[0] = ground
        for i in bodies:
            J[i] = X[i] @ J[parent[i]]
            J[i, :, dofs[i]] += H[:, dofs[i]]
            bias[i] = X[i] @ bias[parent[i]] + c[i]
        M = np.diag(R) + sum(J[i].T @ I[i] @ J[i] for i in bodies)
        rhs = tau - sum(J[i].T @ (I[i] @ bias[i] + gyro[i] - F[i]) for i in bodies)
        K = np.block([[M, C.T], [C, np.zeros((nc, nc))]])
        sol = np.linalg.solve(K, np.r_[rhs, b])
        a, mu = sol[:nv], sol[nv:]
        if not backward:
            return seed @ a
        adj = np.linalg.solve(K.T, np.r_[seed, np.zeros(nc)])
        lam, eta = adj[:nv], adj[nv:]
        A, B = J @ a + bias, J @ lam
        W, T = np.zeros_like(A), np.zeros_like(A)
        g = {k: np.zeros_like(v) for k, v in x.items()}
        g.update(tau=lam, F=B, gyro=-B, R=-lam*a, C=-np.outer(mu, lam)-np.outer(eta, a), b=eta)
        for i in reversed(bodies):
            p, d = parent[i], dofs[i]
            W[i] += I[i] @ A[i] + gyro[i] - F[i]
            T[i] += I[i].T @ B[i]
            g['c'][i] = -T[i]
            g['I'][i] = -np.outer(B[i], A[i])
            g['H'][:, d] = -np.outer(W[i], lam[d]) - np.outer(T[i], a[d])
            g['phi'][i] = np.cross(B[p, :3], W[i, 3:]) + np.cross(A[p, :3], T[i, 3:])
            W[p] += X[i].T @ W[i]
            T[p] += X[i].T @ T[i]
        return g

    grads = evaluate(**x, backward=True)
    errors = []
    for key, value in x.items():
        for _ in range(8):
            direction = rand(value.shape)
            if key == 'I':
                direction += direction.transpose(0, 2, 1)
            plus = evaluate(**{**x, key: value + 1e-5 * direction})
            minus = evaluate(**{**x, key: value - 1e-5 * direction})
            fd = (plus - minus) / 2e-5
            pred = np.sum(grads[key] * direction)
            if value.size:
                errors.append(abs(fd - pred) / max(1, abs(fd), abs(pred)))
                np.testing.assert_allclose(pred, fd, rtol=1e-6, atol=1e-6, err_msg=key)
    print(f'{nc} constraints, {len(errors)} checks, max scaled error {max(errors):.3g}')


if __name__ == '__main__':
    check(False)
    check(True)
