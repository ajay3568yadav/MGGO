"""Zero fill-in incomplete Cholesky preconditioner, a baseline.
"""
import numpy as np
from scipy.sparse import csr_matrix, tril
from scipy.sparse.linalg import LinearOperator, splu


def _ic0_factor(indptr, indices, data, diag_idx, n):
    """Row-oriented IC(0).  Returns False if a non-positive pivot appears.

    `data` is modified in place and holds tril(A) in CSR with sorted indices;
    diag_idx[i] points at the diagonal entry of row i.
    """
    work = np.zeros(n)
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        cols_i = indices[s:e]
        work[cols_i] = data[s:e]

        for p in range(s, diag_idx[i]):
            j = indices[p]
            sj, ej = indptr[j], diag_idx[j]
            # dot(L[i, :j], L[j, :j]) gathered through the dense scratch row
            val = work[j] - np.dot(data[sj:ej], work[indices[sj:ej]])
            val /= data[diag_idx[j]]
            work[j] = val

        piv = work[i] - np.dot(work[cols_i[:-1]], work[cols_i[:-1]])
        if piv <= 0:
            work[cols_i] = 0.0
            return False
        work[i] = np.sqrt(piv)

        data[s:e] = work[cols_i]
        work[cols_i] = 0.0
    return True


def ic0(A, max_shift_tries=12):
    """Return a LinearOperator applying (L L^T)^-1, plus the shift used."""
    n = A.shape[0]
    L0 = tril(A, format="csr")
    L0.sort_indices()
    indptr = L0.indptr.astype(np.int64)
    indices = L0.indices.astype(np.int64)
    diag_idx = (indptr[1:] - 1).astype(np.int64)  # diagonal is last in each row
    base = L0.data.astype(np.float64)
    d = A.diagonal().astype(np.float64)

    alpha = 0.0
    for attempt in range(max_shift_tries):
        data = base.copy()
        if alpha > 0.0:
            data[diag_idx] = d * (1.0 + alpha)
        if _ic0_factor(indptr, indices, data, diag_idx, n):
            break
        alpha = 1e-3 if alpha == 0.0 else alpha * 4.0
    else:
        raise RuntimeError("IC(0) failed even with maximal diagonal shift")

    L = csr_matrix((data, indices, indptr), shape=(n, n))
    lu_l = splu(L.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0)
    lu_lt = splu(L.T.tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0)

    def apply(r):
        return lu_lt.solve(lu_l.solve(r))

    op = LinearOperator(A.shape, apply, dtype=np.float64)
    op.shift = alpha
    op.nnz = L.nnz
    return op
