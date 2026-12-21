"""The cone test of PREREG-CLOSURE-CHI2MIN-001 (sdf-lab/probes/prereg_closure_chi2min.json).

Null H0: on an arithmetic grid t_k = t_0 + k*Delta, k = 0..K (K even), the sampled curve is a
Hausdorff moment sequence, c_k = integral of x^k d nu(x) with nu >= 0 on [0, 1]
(x = exp(-lambda*Delta)). For K = 2n that holds exactly when
    H = [c_(i+j)]_(i,j=0..n)                       is PSD, and
    L = [c_(i+j+1) - c_(i+j+2)]_(i,j=0..n-1)       is PSD.

Statistic: chi2_min = min over c' in the cone of (c_hat - c')^T Sigma^-1 (c_hat - c'), solved
two ways:
  * SDP  : the exact cone, through cvxpy and Clarabel at tolerance 1e-10;
  * grid : nonnegative weights on 2,000 atoms x = exp(-u), u log-spaced over [1e-3, 1e3],
           plus the atoms x = 1 (rate 0) and x = 0 (rate infinity), through scipy's NNLS.
           Every grid point is inside the cone, so chi2_grid >= chi2_min (inner approximation).
The decision value is D = min(chi2_SDP, chi2_grid).

Options, as the plan fixes them:
  fixed0  : the model's c'_0 is held at this value (P31: c_0 = 1 by construction).
  offset  : the model is c' + b with b a free constant of either sign (P31 robustness).
            The infimum over b need not be attained (b -> -infinity with mass piling up at
            x -> 1), which makes a free-b SDP fail. It is computed instead on the closure of
            the same set: m is in it exactly when the differences d_k = m_k - m_(k+1),
            k = 0..K-1, are a Hausdorff moment sequence (d_k = integral x^k (1-x) d nu). For the
            odd length K - 1 = 2n'+1 that is [d_(i+j+1)] PSD and [d_(i+j) - d_(i+j+1)] PSD,
            i, j = 0..n'. Same infimum, attained.
  idx     : the indices of the fitted points (P31: 1..12, because c_0 is not data; K6: 0..K).

Nothing in this module reads data. It is tested on synthetic curves only (test_cone.py).
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp
from scipy.optimize import nnls
from scipy.stats import chi2 as chi2d

SOLVER_TOL = 1e-10
U_GRID = np.logspace(-3.0, 3.0, 2000)          # lambda * Delta
X_GRID = np.exp(-U_GRID)
CLARABEL_OPTS = dict(tol_gap_abs=SOLVER_TOL, tol_gap_rel=SOLVER_TOL, tol_feas=SOLVER_TOL,
                     tol_ktratio=1e-8, max_iter=400)


# ── the cone, on exact sequences ───────────────────────────────────────────
def hankel_pair(c):
    c = np.asarray(c, float)
    K = len(c) - 1
    if K % 2:
        raise ValueError("K must be even (an odd number of grid points)")
    n = K // 2
    H = np.array([[c[i + j] for j in range(n + 1)] for i in range(n + 1)])
    L = np.array([[c[i + j + 1] - c[i + j + 2] for j in range(n)] for i in range(n)])
    return H, L


def min_eigs(c):
    """Smallest eigenvalues of H and L, divided by max|c|."""
    H, L = hankel_pair(c)
    s = float(np.max(np.abs(c))) or 1.0
    return float(np.linalg.eigvalsh(H).min() / s), float(np.linalg.eigvalsh(L).min() / s)


def logconvex_violations(c):
    """Number of k with c_k^2 > c_(k-1) c_(k+1) (discrete log-convexity). Not decisive."""
    c = np.asarray(c, float)
    return int(sum(c[k] ** 2 > c[k - 1] * c[k + 1] for k in range(1, len(c) - 1)))


def pairwise_violations(c):
    """Number of (a, b), a <= b, a, b >= 1, with c_(a+b) c_0 < c_a c_b. Not decisive."""
    c = np.asarray(c, float)
    K = len(c) - 1
    return int(sum(c[a + b] * c[0] < c[a] * c[b]
                   for a in range(1, K + 1) for b in range(a, K + 1 - a)))


def odd_pair(d):
    """Hausdorff conditions for an odd degree K' = 2n'+1 (len(d) = K' + 1, even)."""
    d = np.asarray(d, float)
    Kp = len(d) - 1
    if Kp % 2 == 0:
        raise ValueError("odd degree expected")
    n = (Kp - 1) // 2
    A = np.array([[d[i + j + 1] for j in range(n + 1)] for i in range(n + 1)])
    B = np.array([[d[i + j] - d[i + j + 1] for j in range(n + 1)] for i in range(n + 1)])
    return A, B


def _odd_masks(Kp):
    n = (Kp - 1) // 2
    E = [np.zeros((n + 1, n + 1)) for _ in range(Kp + 1)]
    F = [np.zeros((n + 1, n + 1)) for _ in range(Kp + 1)]
    for i in range(n + 1):
        for j in range(n + 1):
            E[i + j + 1][i, j] = 1.0
            F[i + j][i, j] += 1.0
            F[i + j + 1][i, j] -= 1.0
    return E, F


def _masks(K):
    n = K // 2
    E = [np.zeros((n + 1, n + 1)) for _ in range(K + 1)]
    F = [np.zeros((n, n)) for _ in range(K + 1)]
    for i in range(n + 1):
        for j in range(n + 1):
            E[i + j][i, j] = 1.0
    for i in range(n):
        for j in range(n):
            F[i + j + 1][i, j] += 1.0
            F[i + j + 2][i, j] -= 1.0
    return E, F


def whitener(Sigma):
    """W with W Sigma W^T = I (inverse of the lower Cholesky factor)."""
    R = np.linalg.cholesky(np.asarray(Sigma, float))
    return np.linalg.solve(R, np.eye(len(R))), R


# ── the fit ────────────────────────────────────────────────────────────────
class ConeFit:
    """One curve's fitting problem, built once and re-solved for new data (the bootstrap).

    K       : grid has K + 1 points, K even.
    idx     : indices of the fitted points; len(idx) = m.
    Sigma   : m x m covariance of the fitted points.
    scale   : data are divided by this before solving (chi2 is unchanged by it).
    """

    def __init__(self, K, idx, Sigma, scale, fixed0=None, offset=False):
        self.K, self.idx = int(K), np.asarray(idx, int)
        self.m = len(self.idx)
        self.scale = float(scale)
        self.fixed0 = None if fixed0 is None else float(fixed0)
        self.offset = bool(offset)
        W, self.R = whitener(Sigma)
        self.W = W
        self.Ws = W * self.scale                     # whitener for scaled data
        n = self.K // 2
        # SDP
        if not self.offset:
            E, F = _masks(self.K)
            c = cp.Variable(self.K + 1)
            Hv = cp.Variable((n + 1, n + 1), PSD=True)
            Lv = cp.Variable((n, n), PSD=True)
            cons = [Hv == sum(c[k] * E[k] for k in range(self.K + 1)),
                    Lv == sum(c[k] * F[k] for k in range(self.K + 1))]
            model = c
            if self.fixed0 is not None:
                cons.append(model[0] == self.fixed0 / self.scale)
        else:
            Kp = self.K - 1
            E, F = _odd_masks(Kp)
            c = cp.Variable(Kp + 1)                     # the differences d_0..d_(K-1)
            Av = cp.Variable((n, n), PSD=True)
            Bv = cp.Variable((n, n), PSD=True)
            cons = [Av == sum(c[j] * E[j] for j in range(Kp + 1)),
                    Bv == sum(c[j] * F[j] for j in range(Kp + 1))]
            m0 = (cp.Constant(self.fixed0 / self.scale) if self.fixed0 is not None
                  else cp.Variable())
            T = np.tril(np.ones((self.K, self.K)))     # m_k = m_0 - sum_(j<k) d_j
            model = cp.hstack([cp.reshape(m0, (1,), order="C"), m0 - T @ c])
        b = None
        self._yw = cp.Parameter(self.m)
        obj = cp.Minimize(cp.sum_squares(self._yw - self.Ws @ model[self.idx]))
        self._prob, self._c, self._b, self._model = cp.Problem(obj, cons), c, b, model
        # grid (inner approximation): columns x^k, x = 1, x = 0, and +-1 for the offset
        k = np.arange(self.K + 1)
        cols = [X_GRID[None, :] ** k[:, None], np.ones((self.K + 1, 1)),
                np.eye(self.K + 1)[:, :1]]
        if self.offset:
            cols += [np.ones((self.K + 1, 1)), -np.ones((self.K + 1, 1))]
        self.A = np.hstack(cols)                    # (K+1) x ncols, model = A @ w
        self._Ad = self.Ws @ self.A[self.idx, :]
        if self.fixed0 is not None:
            self._pen = 1e6 * max(1.0, float(np.abs(self.Ws).max()))
            self._Ad = np.vstack([self._Ad, self._pen * self.A[:1, :]])

    # chi2 of a model point (unscaled), on the fitted points
    def chi2_of(self, y, model):
        r = self.W @ (np.asarray(y, float) - np.asarray(model, float)[self.idx])
        return float(r @ r)

    def solve_sdp(self, y):
        ys = np.asarray(y, float) / self.scale
        self._yw.value = self.Ws @ ys
        try:
            self._prob.solve(solver=cp.CLARABEL, **CLARABEL_OPTS)
            status = self._prob.status
        except cp.error.SolverError as e:                       # recorded, never hidden
            return dict(chi2=np.inf, model=None, status=f"solver_error: {e}")
        if self._model.value is None:
            return dict(chi2=np.inf, model=None, status=status)
        model = np.asarray(self._model.value, float) * self.scale
        point = np.asarray(self._c.value, float) * self.scale     # the cone point itself
        return dict(chi2=self.chi2_of(y, model), model=model, point=point, status=status)

    def solve_grid(self, y):
        ys = np.asarray(y, float) / self.scale
        rhs = self.Ws @ ys
        if self.fixed0 is not None:
            rhs = np.concatenate([rhs, [self._pen * self.fixed0 / self.scale]])
        w, _ = nnls(self._Ad, rhs, maxiter=50 * self._Ad.shape[1])
        model = (self.A @ w) * self.scale
        if self.fixed0 is not None:        # remove the penalty's residue so the point is exact
            model[0] = self.fixed0
        return dict(chi2=self.chi2_of(y, model), model=model, status="nnls")

    def fit(self, y):
        s, g = self.solve_sdp(y), self.solve_grid(y)
        if s["chi2"] <= g["chi2"]:
            D, centre, by = s["chi2"], s["model"], "sdp"
        else:
            D, centre, by = g["chi2"], g["model"], "grid"
        return dict(D=float(D), chi2_sdp=float(s["chi2"]), chi2_grid=float(g["chi2"]),
                    sdp_status=s["status"], decided_by=by, centre=centre,
                    sdp_point=s.get("point"), gap=float(g["chi2"] - s["chi2"]))

    def p_cons(self, D):
        return float(chi2d.sf(D, self.m))

    def bootstrap(self, centre, D, B, rng):
        """Gaussian replicas around the projected point, refitted with the same D."""
        mu = np.asarray(centre, float)[self.idx]
        ge = 0
        Ds = np.empty(B)
        for i in range(B):
            yb = mu + self.R @ rng.standard_normal(self.m)
            f = self.fit(yb)
            Ds[i] = f["D"]
            ge += Ds[i] >= D
        return float((1 + ge) / (B + 1)), Ds


def point_min_eig(point, offset):
    """min eigenvalue / max|point| of the solver's cone point (feasibility check)."""
    if point is None:
        return float("nan")
    P, Q = odd_pair(point) if offset else hankel_pair(point)
    s = float(np.max(np.abs(point))) or 1.0
    return float(min(np.linalg.eigvalsh(P).min(), np.linalg.eigvalsh(Q).min()) / s)


def cone_report(c):
    """The non-decisive descriptors of a raw sequence."""
    h, l = min_eigs(c)
    return dict(min_eig_H=h, min_eig_L=l, logconvex_violations=logconvex_violations(c),
                pairwise_violations=pairwise_violations(c))


# ── P31: the observable and its covariance ──────────────────────────────────
def p31_observable(Z, N, arm):
    """P31's preregistered observable for one qubit, with its delta-method covariance.

    Z[k], N[k] : <Z> and shots at delay k (k = 0 is the zero delay); var(Z_k) = (1-Z_k^2)/N_k.
    echo    : c_k = Z_k / Z_0                (A = Z_0)
    t1ref*  : c_k = (A - Z_k) / (2A), A = -Z_0, i.e. c_k = 1/2 + Z_k / (2 Z_0)
    Returns A, c (c_0 = 1), and the covariance of c_1..c_K (dense: Z_0 is shared).
    """
    Z, N = np.asarray(Z, float), np.asarray(N, float)
    v = np.clip(1.0 - Z ** 2, 1e-9, None) / N
    Z0 = Z[0]
    if arm == "echo":
        A = Z0
        c = Z / Z0
        dk = 1.0 / Z0                          # dc_k/dZ_k
        d0 = -Z[1:] / Z0 ** 2                  # dc_k/dZ_0
    elif arm.startswith("t1ref"):
        A = -Z0
        c = (A - Z) / (2 * A)
        dk = 1.0 / (2 * Z0)
        d0 = -Z[1:] / (2 * Z0 ** 2)
    else:
        raise ValueError(arm)
    Sigma = np.diag(dk ** 2 * v[1:]) + np.outer(d0, d0) * v[0]
    c = c.copy()
    c[0] = 1.0
    return float(A), c, Sigma


# ── K6: parsing, tail window, blocks ────────────────────────────────────────
def decode_text(raw: bytes) -> str:
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", "replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def parse_counts(raw: bytes):
    """A data line is one whose tokens (split on whitespace, ',' or ';') all parse as numbers;
    its counts are its last token. Every other line is a header line and is skipped.
    Returns (counts, reason): counts is None when the file is inadmissible."""
    import re
    vals = []
    for line in decode_text(raw).splitlines():
        toks = [t for t in re.split(r"[\s,;]+", line.strip()) if t]
        if not toks:
            continue
        try:
            nums = [float(t) for t in toks]
        except ValueError:
            continue
        vals.append(nums[-1])
    y = np.asarray(vals, float)
    if len(y) < 256:
        return None, f"fewer than 256 bins ({len(y)})"
    if not np.isfinite(y).all():
        return None, "non-finite value"
    if (y < 0).any():
        return None, "negative count"
    if np.abs(y - np.round(y)).max() > 1e-6:
        return None, "non-integer count"
    return np.round(y), "ok"


BLOCK_CHOICES = (25, 21, 17, 13)
MIN_BLOCK_COUNTS = 100


def tail_window(y, frac):
    """(start, end) inclusive. start: first bin after the peak with count <= frac * peak.
    end: the last bin minus 5 % of the record length (floor)."""
    y = np.asarray(y, float)
    n = len(y)
    p = int(np.argmax(y))
    below = np.nonzero(y[p + 1:] <= frac * y[p])[0]
    end = (n - 1) - int(np.floor(0.05 * n))
    if len(below) == 0:
        return p, None, end
    return p, p + 1 + int(below[0]), end


def blocks(y, start, end):
    """Sum the window into M equal blocks of whole bins (remainder dropped at the end), with
    M the first of 25, 21, 17, 13 whose blocks all hold >= 100 counts. None if none does."""
    y = np.asarray(y, float)
    if start is None or start > end:
        return None, None
    Lw = end - start + 1
    for M in BLOCK_CHOICES:
        w = Lw // M
        if w < 1:
            continue
        S = y[start:start + M * w].reshape(M, w).sum(axis=1)
        if (S >= MIN_BLOCK_COUNTS).all():
            return S, dict(M=M, width=w, dropped=Lw - M * w)
    return None, None
