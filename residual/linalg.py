"""From-scratch linear algebra used by Residual.

Only array arithmetic and norms come from NumPy; no library least-squares,
QR, eigenvalue or clustering routines are used here.
"""
from __future__ import annotations

import numpy as np


def mgs_qr(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Modified Gram–Schmidt QR: ``X = Q R`` with orthonormal ``Q`` and upper-triangular ``R``."""
    V = np.array(X, dtype=float, copy=True)
    m, n = V.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    size = np.linalg.norm(V, axis=0)                       # original column lengths, so the rank test is scale-free
    for k in range(n):
        R[k, k] = np.linalg.norm(V[:, k])
        if R[k, k] <= 1e-12 * size[k]:
            raise np.linalg.LinAlgError(f"column {k} is (nearly) linearly dependent on earlier columns")
        Q[:, k] = V[:, k] / R[k, k]
        for j in range(k + 1, n):
            R[k, j] = Q[:, k] @ V[:, j]
            V[:, j] -= R[k, j] * Q[:, k]
    return Q, R


def back_sub(R: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve the upper-triangular system ``R x = b``."""
    n = len(b)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x


def least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ordinary least squares via our QR: solve ``R θ = Qᵀ y``."""
    Q, R = mgs_qr(X)
    return back_sub(R, Q.T @ y)


def augmented_system(X: np.ndarray, y: np.ndarray, w: np.ndarray, ridge=None) -> tuple[np.ndarray, np.ndarray]:
    """Rewrite a weighted ridge problem as plain least squares ``min ‖A θ − b‖²``.

    Rows are scaled by ``√w``. The ridge penalty ``λ`` (one value per column, 0 = unpenalised) becomes
    extra rows ``√λⱼ eⱼ`` with target 0.
    """
    s = np.sqrt(np.asarray(w, dtype=float))
    A, b = X * s[:, None], np.asarray(y, dtype=float) * s
    if ridge is not None:
        lam = np.asarray(ridge, dtype=float)
        A = np.vstack([A, np.diag(np.sqrt(lam))])
        b = np.r_[b, np.zeros(len(lam))]
    return A, b


def weighted_least_squares(X: np.ndarray, y: np.ndarray, w: np.ndarray, ridge=None) -> np.ndarray:
    """Minimise ``Σ wᵢ (yᵢ − xᵢᵀθ)² + Σ λⱼ θⱼ²`` with QR on the augmented system.

    The ridge term keeps the problem well-posed when, early in a month, some weekday has not happened yet.
    """
    return least_squares(*augmented_system(X, y, w, ridge))


def huber_irls(X: np.ndarray, y: np.ndarray, w: np.ndarray, c: float = 1.345, iters: int = 6, ridge=None):
    """Robust (Huber) regression by iteratively re-weighted least squares.

    Large one-off spends (a trip, new clothes) would otherwise drag the everyday
    spending level upwards. Returns ``(theta, residual_scale, robust_weights)``.
    """
    w = np.asarray(w, dtype=float)
    theta = weighted_least_squares(X, y, w, ridge)
    scale, h = 1.0, np.ones_like(w)
    for _ in range(iters):
        r = y - X @ theta
        mad = np.median(np.abs(r - np.median(r)))
        scale = max(1.4826 * mad, 1e-6)
        u = np.abs(r) / (c * scale)
        h = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
        theta = weighted_least_squares(X, y, w * h, ridge)
    return theta, scale, h


def jacobi_eigh(S: np.ndarray, tol: float = 1e-12, sweeps: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (largest first) and orthonormal eigenvectors (columns) of a symmetric matrix.

    Cyclic Jacobi method: each plane rotation zeroes one off-diagonal pair, and repeated sweeps
    drive the matrix to diagonal form, ``S = V diag(λ) Vᵀ``.
    """
    A = np.array(S, dtype=float, copy=True)
    n = len(A)
    V = np.eye(n)
    size = max(np.linalg.norm(A), 1e-300)
    for _ in range(sweeps):
        if np.linalg.norm(A - np.diag(np.diag(A))) <= tol * size:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if A[p, q] == 0.0:
                    continue
                tau = (A[q, q] - A[p, p]) / (2 * A[p, q])
                t = (1.0 if tau >= 0 else -1.0) / (abs(tau) + np.hypot(1.0, tau))
                c = 1 / np.hypot(1.0, t)
                G = np.array([[c, t * c], [-t * c, c]])
                A[:, [p, q]] = A[:, [p, q]] @ G
                A[[p, q], :] = G.T @ A[[p, q], :]
                V[:, [p, q]] = V[:, [p, q]] @ G
    lam = np.diag(A)
    order = np.argsort(-lam)
    return lam[order], V[:, order]


def pca(X: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principal components from the eigenvectors of the covariance matrix.

    Returns ``(scores, directions, explained)``: each row's coordinates on the top ``k`` directions, the
    directions as columns, and the share of variance each one explains. The sign of an eigenvector is
    arbitrary, so each is flipped to make its largest entry positive.
    """
    Z = np.asarray(X, dtype=float)
    Z = Z - Z.mean(axis=0)
    lam, V = jacobi_eigh(Z.T @ Z / max(len(Z) - 1, 1))
    V = V * np.where(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])] < 0, -1.0, 1.0)
    total = max(float(lam.sum()), 1e-300)
    return Z @ V[:, :k], V[:, :k], np.maximum(lam[:k], 0.0) / total


def cosine_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine similarity between every row of ``A`` and every row of ``B``."""
    na = np.linalg.norm(A, axis=1, keepdims=True)
    nb = np.linalg.norm(B, axis=1, keepdims=True)
    return (A @ B.T) / np.maximum(na, 1e-12) / np.maximum(nb, 1e-12).T


def kmeans(X: np.ndarray, k: int, seed: int = 946, iters: int = 100):
    """k-means with k-means++ initialisation. Returns ``(labels, centroids, inertia)``."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    n = len(X)
    C = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in C], axis=0)
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1 / n)
        C.append(X[rng.choice(n, p=p)])
    C = np.array(C)
    labels = np.zeros(n, dtype=int)
    for it in range(iters):
        D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = D.argmin(axis=1)
        if it > 0 and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if np.any(labels == j):
                C[j] = X[labels == j].mean(axis=0)
    inertia = float(((X - C[labels]) ** 2).sum())
    return labels, C, inertia
