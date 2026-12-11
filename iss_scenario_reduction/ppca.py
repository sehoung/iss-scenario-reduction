"""G-GMDM PPCA: low-rank loading matrices of the ground-motion / damage model.

For one rupture the standardized damage limit-state of the sites is

    g = Wt x + c_sigma e,   x ~ N(0, I_tmax),  e ~ N(0, I_n)

with Wt (n, tmax) built from the top-tmax eigenpairs of

    AAt = I + (B tau)(B tau)^T + D_{phi/beta} C D_{phi/beta}

(tau, phi: between/within-event standard deviations, B = diag(1/beta), C: within-event
correlation). Damage state k is exceeded when g + (ln theta_k - mu) / beta_k <= 0.

Two ways to get Wt (same as the paper's code):
    'exact'     : eigsh of AAt for every rupture             (calc_loading_matrices_full)
    'reference' : Rayleigh-Ritz update of precomputed reference eigenpairs on a
                  (lat, lon, M) grid, with a PCA basis of phi   (calc_loading_matrices_perturbation)
"""
import numpy as np
import numba
from scipy.linalg import eigh as scipy_eigh
from scipy.sparse.linalg import eigsh


# ----------------------------------------------------------------------------
# Exact eigendecomposition (ds_ppca_determ.py, ppca_input_full.py)
# ----------------------------------------------------------------------------
def construct_AAT(tau, phi, C, beta):
    inv_beta = 1.0 / beta[:, 0]
    ratio_tau, ratio_phi = inv_beta * tau, inv_beta * phi
    return np.eye(len(tau)) + np.outer(ratio_tau, ratio_tau) + ratio_phi[:, None] * C * ratio_phi[None, :]


def _extrapolate_expon(modes, s_sq, s_floor, n):
    """s(k) = s_floor + A k^-alpha, fitted in log-log; extrapolated to modes tmax+1..n."""
    s_mod = s_sq - s_floor
    valid = s_mod > 0
    if valid.sum() < 2 or s_floor <= 0:
        return None, None
    coeffs = np.polyfit(np.log(modes[valid].astype(float)), np.log(s_mod[valid]), 1)
    alpha, A = -float(coeffs[0]), np.exp(float(coeffs[1]))
    if alpha <= 0:
        return None, None
    k = np.arange(int(modes[-1]) + 1, n + 1)
    if len(k) == 0:
        return None, None
    return k, s_floor + A * k.astype(float) ** (-alpha)


def _extrapolate_hyperbola(modes, s_sq, s_floor, n):
    """s(k) = s_floor + C / (k + D); extrapolated to modes tmax+1..n."""
    s_mod = s_sq - s_floor
    valid = s_mod > 0
    if valid.sum() < 2:
        return None, None
    coeffs = np.polyfit(modes[valid].astype(float), 1.0 / s_mod[valid], 1)
    if coeffs[0] <= 0:
        return None, None
    Cc = 1.0 / coeffs[0]
    D = coeffs[1] * Cc
    k = np.arange(int(modes[-1]) + 1, n + 1)
    if len(k) == 0:
        return None, None
    return k, s_floor + Cc / (k.astype(float) + D)


def calc_c_sigma(rho_max, phi, beta, s_sq):
    """Noise level c_sigma: mean of the extrapolated trailing eigenvalues ('average_extra')."""
    average = (1 + (1 - rho_max) * np.mean(phi) ** 2 / np.mean(beta) ** 2) ** 0.5
    if s_sq is None or len(s_sq) < 2:
        return average
    floor = 1 + (1 - rho_max) * np.min(phi) ** 2 / np.max(beta) ** 2
    modes = np.arange(1, len(s_sq) + 1)
    _, s_expon = _extrapolate_expon(modes, s_sq, floor, len(phi))
    _, s_hyper = _extrapolate_hyperbola(modes, s_sq, floor, len(phi))
    if s_expon is None or s_hyper is None:
        return average
    return np.mean(np.sqrt(s_expon * s_hyper)) ** 0.5


def _loading_matrix(U, s_sq, c_sigma):
    """Wt = U diag(sqrt(s^2 - c_sigma^2)), largest-|entry| of every column positive."""
    Wt = U * np.sqrt(np.maximum(s_sq - c_sigma ** 2, 0.0))[None, :]
    for k in range(Wt.shape[1]):
        if Wt[np.argmax(np.abs(Wt[:, k])), k] < 0:
            Wt[:, k] *= -1
    return Wt


def loading_matrices_exact(tau, phi, C, beta, tmax):
    """Wt and c_sigma of every rupture (rows of tau, phi) by eigsh of AAt."""
    rho_max = np.max(C)
    Wt_list, c_list = [], []
    for i in range(len(tau)):
        s_sq, U = eigsh(construct_AAT(tau[i], phi[i], C, beta), k=tmax, which='LM')
        s_sq, U = s_sq[::-1], U[:, ::-1]
        c_sigma = calc_c_sigma(rho_max, phi[i], beta, s_sq)
        Wt_list.append(_loading_matrix(U, s_sq, c_sigma))
        c_list.append(c_sigma)
    return Wt_list, c_list


# ----------------------------------------------------------------------------
# Reference update (ppca_input_low_rank_update.py)
# ----------------------------------------------------------------------------
def pick_best_reference(la, lo, M, references):
    """Reference whose cell [ref +- window] contains (la, lo, M); else the nearest cell centre."""
    best_key, best_d = None, np.inf
    for key, ref in references.items():
        dla, dlo, dM = la - ref['la'], lo - ref['lo'], M - ref['mag']
        if abs(dla) <= ref['la_window'] and abs(dlo) <= ref['lo_window'] and abs(dM) <= ref['mag_window']:
            return key
        d = (dla / ref['la_window']) ** 2 + (dlo / ref['lo_window']) ** 2 + (dM / ref['mag_window']) ** 2
        if d < best_d:
            best_d, best_key = d, key
    return best_key


def build_pca_basis(references, pn_train_by_key, C, r_max=20):
    """Per reference cell: PCA of training pn = phi/beta and W = C (mode * U_ref)."""
    pca_basis = {}
    for key, pn_list in pn_train_by_key.items():
        if len(pn_list) < 3:
            continue
        U_ref = references[key]['U']
        N, tmax = U_ref.shape
        Phi = np.stack(pn_list, axis=1)
        pn_mean = Phi.mean(axis=1)
        Phi_c = Phi - pn_mean[:, None]
        w_g, v_g = np.linalg.eigh(Phi_c.T @ Phi_c)
        desc = np.argsort(w_g)[::-1]
        w_g, v_g = w_g[desc], v_g[:, desc]
        r = min(r_max, int(np.sum(w_g > 1e-10 * max(float(w_g[0]), 1e-30))))
        s_r = np.sqrt(np.maximum(w_g[:r], 0.0))
        modes = Phi_c @ v_g[:, :r]
        nz = s_r > 0
        modes[:, nz] /= s_r[nz][None, :]
        P = (modes[:, :, None] * U_ref[:, None, :]).reshape(N, r * tmax)
        pca_basis[key] = {'pn_mean': pn_mean, 'modes': modes,
                          'W_mean': C @ (pn_mean[:, None] * U_ref),
                          'W_modes': (C @ P).reshape(N, r, tmax).transpose(0, 2, 1)}
    return pca_basis


def build_pca_M_tensors(pca_basis, references, tmax, r=None):
    """Precompute M00, M_lin, M11 so that M_phi = U^T D_pn C D_pn U costs O(r^2 T^2) per rupture."""
    for key, b in pca_basis.items():
        U_ref = references[key]['U']
        N, T = U_ref.shape[0], min(tmax, U_ref.shape[1])
        U_ref = U_ref[:, :T]
        r_use = b['modes'].shape[1] if r is None else min(r, b['modes'].shape[1])
        V_r, W_mean = b['modes'][:, :r_use], b['W_mean'][:, :T]
        W_m = b['W_modes'][:, :T, :r_use]
        pnU = b['pn_mean'][:, None] * U_ref
        V_r_U = V_r[:, :, None] * U_ref[:, None, :]
        M00 = pnU.T @ W_mean
        M01 = (pnU.T @ W_m.reshape(N, T * r_use)).reshape(T, T, r_use)
        M10 = (V_r_U.reshape(N, r_use * T).T @ W_mean).reshape(r_use, T, T)
        M11 = (V_r_U.reshape(N, r_use * T).T @ W_m.reshape(N, T * r_use)).reshape(r_use, T, T, r_use)
        b['M_tensors'] = {'M00_flat': M00.ravel(),
                          'M_lin': M01.reshape(T * T, r_use) + M10.reshape(r_use, T * T).T,
                          'M11_quad': M11.transpose(0, 3, 1, 2).reshape(r_use * r_use, T * T).T,
                          'T': T, 'r': r_use}
    return pca_basis


def loading_matrices_reference(tau, phi, M, hyp_lat, hyp_lon, C, beta, references, tmax,
                               pca_basis=None, pca_r=10, chunk_size=1000):
    """Wt and c_sigma of every rupture by Rayleigh-Ritz on the reference eigenvectors."""
    inv_beta = 1.0 / beta[:, 0]
    rho_max = float(np.max(C))
    groups = {}
    for i in range(len(tau)):
        groups.setdefault(pick_best_reference(float(hyp_lat[i]), float(hyp_lon[i]), float(M[i]), references),
                          []).append(i)
    Wt_list, c_list = [None] * len(tau), [None] * len(tau)

    for key, obs in groups.items():
        ref = references[key]
        U_ref, s_ref_sq = ref['U'][:, :tmax], ref['s_sq'][:tmax]
        N, T = U_ref.shape
        rt_ref, rp_ref = inv_beta * ref['tau'], inv_beta * ref['phi']
        C_pr_U = C @ (rp_ref[:, None] * U_ref)
        tr_U = rt_ref @ U_ref
        b = None if pca_basis is None else pca_basis.get(key)

        for c0 in range(0, len(obs), chunk_size):
            chunk = obs[c0:c0 + chunk_size]
            pn, tn = phi[chunk] * inv_beta, tau[chunk] * inv_beta
            if b is not None:            # PCA path: H for the whole chunk at once
                tn_U = tn @ U_ref
                M_tau = tn_U[:, :, None] * tn_U[:, None, :]
                mt = b.get('M_tensors')
                if mt is not None and mt['T'] == T and mt['r'] >= 1:
                    c = (pn - b['pn_mean']) @ b['modes'][:, :mt['r']]
                    cc = (c[:, :, None] * c[:, None, :]).reshape(len(chunk), -1)
                    M_phi = (mt['M00_flat'] + c @ mt['M_lin'].T + cc @ mt['M11_quad'].T).reshape(-1, T, T)
                else:
                    r_use = min(pca_r, b['modes'].shape[1])
                    c = (pn - b['pn_mean']) @ b['modes'][:, :r_use]
                    CpnU = (b['W_mean'][:, :T].ravel() + c @ b['W_modes'][:, :T, :r_use].reshape(N * T, r_use).T)
                    M_phi = (pn[:, None, :] * U_ref.T[None]) @ CpnU.reshape(-1, N, T)
                H = (np.diag(s_ref_sq) + M_tau - np.outer(tr_U, tr_U)
                     + M_phi - U_ref.T @ (rp_ref[:, None] * C_pr_U))
                w, V = np.linalg.eigh(H)
                s_new = w[:, ::-1]
                U_new = U_ref[None] @ V[:, :, ::-1]
            else:                        # exact C-multiply, batched
                CP = C @ (pn[:, :, None] * U_ref[None]).transpose(1, 0, 2).reshape(N, -1)
                s_new, U_new = [], []
                for j in range(len(chunk)):
                    DU = (np.outer(tn[j], tn[j] @ U_ref) - np.outer(rt_ref, tr_U)
                          + pn[j][:, None] * CP[:, j * T:(j + 1) * T] - rp_ref[:, None] * C_pr_U)
                    w, V = scipy_eigh(np.diag(s_ref_sq) + U_ref.T @ DU)
                    idx = np.argsort(w)[::-1]
                    s_new.append(w[idx])
                    U_new.append(U_ref @ V[:, idx])
            for j, i in enumerate(chunk):
                c_sigma = calc_c_sigma(rho_max, phi[i], beta, s_new[j])
                Wt_list[i] = _loading_matrix(np.array(U_new[j]), s_new[j], c_sigma)
                c_list[i] = c_sigma
    return Wt_list, c_list


# ----------------------------------------------------------------------------
# Damage states (sim_ppca.py)
# ----------------------------------------------------------------------------
@numba.njit
def simulate_ds(X, Wt_list, c_sigma_list, mu, beta, theta):
    """Damage state of every site: X (Nobs, tmax + Nb) = [site latents, noise]; returns int8 (Nobs, Nb)."""
    Nb, Nobs, Nds = len(Wt_list[0]), len(mu), theta.shape[1]
    inv_beta, log_theta = 1 / beta, np.log(theta)
    ds = np.empty((Nobs, Nb), dtype=np.int8)
    for i in range(Nobs):
        Wt = Wt_list[i]
        g = Wt @ np.ascontiguousarray(X[i, :Wt.shape[1]]) + c_sigma_list[i] * X[i, Wt.shape[1]:]
        for b in range(Nb):
            d = 0
            for k in range(Nds):
                if g[b] + (log_theta[b, k] - mu[i, b]) * inv_beta[b, k] > 0:
                    d = k
                    break
                d += 1
            ds[i, b] = d
    return ds
