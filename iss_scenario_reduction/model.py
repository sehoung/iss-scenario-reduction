"""Regional seismic risk model: UCERF3 ruptures -> ASK14 ground motion -> G-GMDM PPCA damage.

A damage map is a deterministic function of a standard-normal vector
    x = [u_s, u_lat, u_lon, u_M,  u_1 ... u_tmax,  e_1 ... e_n]
        (rupture, 4)              (site PPCA latents) (independent noise, drawn inside)
as in sim_ppca.simulate_DS_probablistic_ppca of the paper's code.
"""
import math

import numba
import numpy as np
import pandas as pd
from numba.typed import List
from scipy.stats import norm
from scipy.sparse.linalg import eigsh

from .ask14 import compute_ask14_fast
from .correlation import coord_to_corr_mat_loth2013
from .ppca import (build_pca_basis, build_pca_M_tensors, construct_AAT, loading_matrices_exact,
                   loading_matrices_reference, pick_best_reference, simulate_ds)
from .rrup import rrup_top_trace
from .ucerf3 import sample_ucerf3, local_rate


class RegionalModel:
    """
    sites  : DataFrame with columns lat, lon and optionally vs30 [m/s] (one row per site / asset).
             A site whose vs30 is empty (or every site, if there is no vs30 column) gets
             default_vs30 and is treated as an inferred Vs30 in ASK14 (larger within-event sigma).
    theta  : (n_sites, n_ds) median Sa(period) [g] of the lognormal fragility of each damage state
    beta   : (n_sites, n_ds) lognormal dispersion of each damage state
    period : spectral period [s] of the intensity measure Sa(period) (paper: 1.0)
    tmax   : number of PPCA latent variables per map (paper: 20)
    la_lim, lo_lim, mag_lim : box of rupture hypocentres and magnitudes sampled from UCERF3
             (default: the sites' bounding box +- 2 degrees, M 6-9)
    method : 'exact' (eigendecomposition per rupture) or 'reference' (Rayleigh-Ritz update of
             precomputed reference eigenpairs; call build_references() first)
    default_vs30 : Vs30 [m/s] used where vs30 is not given (default 760, the B/C boundary)
    """

    def __init__(self, sites, theta, beta, period=1.0, tmax=20, la_lim=None, lo_lim=None,
                 mag_lim=(6.0, 9.0), method='exact', default_vs30=760.0):
        sites = pd.DataFrame(sites)
        self.coord = np.c_[sites['lat'].to_numpy(float), sites['lon'].to_numpy(float), np.zeros(len(sites))]
        vs30 = pd.to_numeric(sites['vs30'], errors='coerce').to_numpy(float) if 'vs30' in sites \
            else np.full(len(sites), np.nan)
        measured = np.isfinite(vs30)
        self.vs30 = np.where(measured, vs30, float(default_vs30))
        self.vs_source = np.where(measured, 'measured', 'inferred')
        if not measured.all():
            print(f"vs30 not given for {np.count_nonzero(~measured)} of {len(sites)} sites: "
                  f"using {default_vs30:g} m/s as an inferred Vs30")
        self.theta, self.beta = np.asarray(theta, float), np.asarray(beta, float)
        if self.theta.shape != self.beta.shape or self.theta.shape[0] != len(sites):
            raise ValueError("theta and beta must both be (n_sites, n_damage_states)")
        self.n_sites = len(sites)
        self.period, self.tmax, self.method = float(period), int(tmax), method
        self.la_lim = list(la_lim) if la_lim is not None else [self.coord[:, 0].min() - 2, self.coord[:, 0].max() + 2]
        self.lo_lim = list(lo_lim) if lo_lim is not None else [self.coord[:, 1].min() - 2, self.coord[:, 1].max() + 2]
        self.mag_lim = list(mag_lim)
        self.C = coord_to_corr_mat_loth2013(self.coord[:, :2], period=self.period, cholesky=False)[0]
        self.references, self.pca_basis, self.pca_r = None, None, 10000

    @property
    def n_dim(self):
        """Number of latent variables of a map apart from the noise: 4 rupture + tmax site."""
        return 4 + self.tmax

    def eq_rate(self):
        """Annual rate of the UCERF3 earthquakes in the box (background + fault)."""
        return local_rate(self.la_lim, self.lo_lim, self.mag_lim)

    def ruptures(self, X_eq):
        return sample_ucerf3(X_eq, la_lim=self.la_lim, lo_lim=self.lo_lim, mag_lim=self.mag_lim)

    def ground_motion(self, rup):
        """ASK14 ln-median, tau, phi of Sa(period) at every site, (Nobs, n_sites) each."""
        rrup = np.array([rrup_top_trace(t[0], self.coord) for t in rup['trace_geometry']]).reshape(len(rup), -1)
        mu, tau, phi = compute_ask14_fast(mag=rup['magnitude'].to_numpy(float), dist_rup=rrup, v_s30=self.vs30,
                                          periods=np.array([self.period]), dip=np.full(len(rup), 90),
                                          mechanism="SS", vs_source=self.vs_source)
        return mu[:, :, 0], tau[:, :, 0], phi[:, :, 0]

    def simulate(self, X, return_ruptures=False, batch_size=1000):
        """Damage maps (Nobs, n_sites) int8 for latent X (Nobs, 4 + tmax)."""
        X = np.atleast_2d(X)
        rup = self.ruptures(X[:, :4])
        ds = np.empty((len(X), self.n_sites), dtype=np.int8)
        for i0 in range(0, len(X), batch_size):          # ground motion and damage batch by batch (memory)
            i1 = min(i0 + batch_size, len(X))
            r = rup.iloc[i0:i1]
            mu, tau, phi = self.ground_motion(r)
            if self.method == 'exact':
                Wt, cs = loading_matrices_exact(tau, phi, self.C, self.beta, self.tmax)
            elif self.method == 'reference':
                if self.references is None:
                    raise RuntimeError("method='reference' needs build_references() first")
                Wt, cs = loading_matrices_reference(
                    tau, phi, r['magnitude'].to_numpy(float), r['hyp_lat'].to_numpy(float),
                    r['hyp_lon'].to_numpy(float), self.C, self.beta, self.references, self.tmax,
                    pca_basis=self.pca_basis, pca_r=self.pca_r)
            else:
                raise ValueError(f"unknown method {self.method!r}")
            noise = np.random.normal(size=(i1 - i0, self.n_sites))
            Xb = np.c_[X[i0:i1, 4:4 + self.tmax], noise]
            ds[i0:i1] = simulate_ds(Xb, List(Wt), List(cs), mu, self.beta, self.theta)
        return (ds, rup) if return_ruptures else ds

    def simulate_full(self, X, return_ruptures=False):
        """Standard simulation without PPCA (sim_trad.py), e.g. for a naive Monte Carlo benchmark.

        X (Nobs, 4 + 2 n_sites + 1) standard normals = [rupture (4), within-event xi (n_sites),
        between-event zeta (1), fragility u (n_sites)]:
            ln Sa = mu + tau zeta + phi (L xi),   L L^T = C (Loth and Baker 2013)
            DS of a site = number of damage states k with Phi(u) <= P(DS >= k | Sa)
        """
        X = np.atleast_2d(X)
        n = self.n_sites
        rup = self.ruptures(X[:, :4])
        if getattr(self, 'L', None) is None:
            self.L = np.linalg.cholesky(self.C)
        ds = np.empty((len(X), n), dtype=np.int8)
        for i0 in range(0, len(X), 1000):
            i1 = min(i0 + 1000, len(X))
            mu, tau, phi = self.ground_motion(rup.iloc[i0:i1])
            lny = mu + tau * X[i0:i1, 4 + n:5 + n] + phi * (X[i0:i1, 4:4 + n] @ self.L.T)
            ds[i0:i1] = _ds_from_sa(norm.cdf(X[i0:i1, 5 + n:5 + 2 * n]), lny, self.theta, self.beta)
        return (ds, rup) if return_ruptures else ds

    # ------------------------------------------------------------------
    # Reference eigenpairs for method='reference' (p00_reference_matrices.py)
    # ------------------------------------------------------------------
    def build_references(self, tmax_ref=100, mag_grid=(6.0, 6.5, 7.0, 7.5, 8.0, 8.5), n_sample=1000,
                         mag_match_tol=0.05, n_train=1000, n_oversample=100_000, r_max=200, pca_r=10000,
                         seed=42, seed_train=123):
        """Reference eigenpairs on a 1-degree (lat, lon) x mag_grid grid and the PCA basis of phi.

        Grid: integer lat/lon spanning the rupture box, each cell +- 0.5 deg and +- half the
        magnitude spacing. For every cell the UCERF3 rupture closest to the cell centre (within
        mag_match_tol) is the reference. Then n_train ruptures (k-means of n_oversample draws)
        give the PCA basis of phi / beta per cell.
        """
        from sklearn.cluster import KMeans
        from sklearn.metrics import pairwise_distances_argmin_min
        from sklearn.preprocessing import StandardScaler

        la_grid = np.arange(np.floor(self.la_lim[0]), np.ceil(self.la_lim[1]) + 1)
        lo_grid = np.arange(np.floor(self.lo_lim[0]), np.ceil(self.lo_lim[1]) + 1)
        mag_grid = np.asarray(mag_grid, float)
        la_w, lo_w, mag_w = 0.5, 0.5, (mag_grid[1] - mag_grid[0]) / 2
        tmax_ref = min(tmax_ref, self.n_sites - 1)
        rng = np.random.default_rng(seed)
        refs = {}
        for i_la, la in enumerate(la_grid):
            for i_lo, lo in enumerate(lo_grid):
                for i_m, mag in enumerate(mag_grid):
                    smpl = sample_ucerf3(rng.standard_normal((n_sample, 4)), la_lim=[la - la_w, la + la_w],
                                         lo_lim=[lo - lo_w, lo + lo_w], mag_lim=[mag - mag_w, mag + mag_w])
                    if len(smpl) == 0:
                        continue
                    m = smpl['magnitude'].to_numpy(float)
                    cand = np.flatnonzero(np.abs(m - mag) <= mag_match_tol)
                    if cand.size == 0:
                        continue
                    d = np.hypot(smpl['hyp_lat'].to_numpy(float)[cand] - la, smpl['hyp_lon'].to_numpy(float)[cand] - lo)
                    row = smpl.iloc[[cand[np.argmin(d)]]]
                    _, tau, phi = self.ground_motion(row)
                    s, U = eigsh(construct_AAT(tau[0], phi[0], self.C, self.beta), k=tmax_ref, which='LM')
                    idx = np.argsort(s)[::-1]
                    s, U = s[idx], U[:, idx]
                    for k in range(U.shape[1]):
                        if U[np.argmax(np.abs(U[:, k])), k] < 0:
                            U[:, k] *= -1
                    refs[(i_la, i_lo, i_m)] = {'la': float(la), 'lo': float(lo), 'mag': float(mag),
                                               'M': float(m[cand[np.argmin(d)]]), 'tau': tau[0], 'phi': phi[0],
                                               'U': U, 's_sq': s,
                                               'la_window': la_w, 'lo_window': lo_w, 'mag_window': mag_w}
        print(f"references: {len(refs)} of {la_grid.size * lo_grid.size * mag_grid.size} grid cells")

        # PCA basis of pn = phi / beta from representative training ruptures
        smpl = sample_ucerf3(np.random.default_rng(seed_train).standard_normal((n_oversample, 4)),
                             la_lim=self.la_lim, lo_lim=self.lo_lim)
        Z = StandardScaler().fit_transform(smpl[['magnitude', 'hyp_lat', 'hyp_lon']].to_numpy(float))
        km = KMeans(n_clusters=n_train, random_state=42, n_init='auto').fit(Z)
        train = smpl.iloc[pairwise_distances_argmin_min(km.cluster_centers_, Z)[0]]
        _, _, phi = self.ground_motion(train)
        pn_by_key = {}
        for i in range(len(train)):
            key = pick_best_reference(float(train['hyp_lat'].iloc[i]), float(train['hyp_lon'].iloc[i]),
                                      float(train['magnitude'].iloc[i]), refs)
            pn_by_key.setdefault(key, []).append(phi[i] / self.beta[:, 0])
        basis = build_pca_basis(refs, pn_by_key, self.C, r_max=r_max)
        self.references = refs
        self.pca_basis = build_pca_M_tensors(basis, refs, self.tmax, r=pca_r)
        self.pca_r = pca_r
        self.method = 'reference'
        return self


@numba.njit
def _ds_from_sa(u, lny, theta, beta):
    """Damage states from ln Sa and uniforms u (ds_trad_determ.calc_g_sim_ds)."""
    Nobs, Nb, Nds = lny.shape[0], lny.shape[1], theta.shape[1]
    log_theta = np.log(theta)
    ds = np.empty((Nobs, Nb), dtype=np.int8)
    for i in range(Nobs):
        for b in range(Nb):
            d = 0
            for k in range(Nds):
                if u[i, b] - 0.5 * (1.0 + math.erf((lny[i, b] - log_theta[b, k]) / beta[b, k] / math.sqrt(2.0))) > 0:
                    d = k
                    break
                d += 1
            ds[i, b] = d
    return ds
