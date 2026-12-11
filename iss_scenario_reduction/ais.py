"""Annealed multi-level adaptive importance sampling with a Gaussian mixture (ais_gmm.py,
GaussianMixture.py).

Cross-entropy AIS (Kurtz and Song 2013) on the relaxed events {G(x) <= C_t}, with the
relaxation level C_t lowered from level to level until C_t = 0. Every level t leaves a
mixture g_t; the proposal of the framework is their equal-weight mixture

    q_alpha = (1/T) sum_t g_t                                   (combine_gm_mixtures)
"""
import sys

import numpy as np
from scipy.stats import multivariate_normal
from scipy.stats.qmc import LatinHypercube


class GaussianMixture:
    """Multivariate Gaussian mixture with weights alphas (renormalised to 1)."""

    def __init__(self, mus, sigmas, alphas):
        self.mus = np.atleast_2d(np.array(mus))
        self.sigmas = np.array(sigmas)
        if self.sigmas.ndim == 2:
            self.sigmas = np.tile(self.sigmas, (self.mus.shape[0], 1, 1))
        self.ndim = self.mus.shape[1]
        self.alphas = np.array(alphas, dtype=float) / np.sum(alphas)
        self.components = [multivariate_normal(mean=m, cov=s, allow_singular=True)
                           for m, s in zip(self.mus, self.sigmas)]

    def rvs(self, size=1):
        counts = np.random.multinomial(size, self.alphas)
        out = np.vstack([np.atleast_2d(c.rvs(size=n)).reshape(-1, self.ndim)
                         for c, n in zip(self.components, counts) if n > 0])
        np.random.shuffle(out)
        return out

    def logpdf(self, x):
        x = np.atleast_2d(x)
        return np.logaddexp.reduce([(np.log(a) if a > 0 else -np.inf) + np.atleast_1d(c.logpdf(x))
                                    for a, c in zip(self.alphas, self.components)])


def combine_gm_mixtures(mixtures):
    """Equal-weight mixture of a list of GaussianMixture."""
    n = len(mixtures)
    return GaussianMixture(mus=np.vstack([m.mus for m in mixtures]),
                           sigmas=np.concatenate([m.sigmas for m in mixtures]),
                           alphas=np.concatenate([m.alphas / n for m in mixtures]))


class AnnealedAIS:
    """CE-AIS with a Gaussian mixture and relaxation (AIS_GMMclass with relax=True, method=1).

    LSF(X) -> G (Nobs,): failure (target event) when G < 0. X ~ N(0, I_n).
    After run(): levels (list of GaussianMixture g_t), thresholds C_t, pf and cov per level.
    """

    def __init__(self, LSF, n, Nsmpl_update, Nmixture=None, rho_init=0.3, rho_update=0.4, rho_fin=0.3,
                 rho_relax=0.2, niter_max=10, mu_tol=5e-2, cov_thre=0.05, Nsmpl_est=100,
                 Nsmpl_max_final_sampling=10000, Nfin_max=int(2e5), reg_cov=1e-6):
        self.LSF, self.n, self.Nsmpl_update = LSF, n, Nsmpl_update
        self.Nmixture = n if Nmixture is None else Nmixture
        self.rho_init, self.rho_update, self.rho_fin, self.rho_relax = rho_init, rho_update, rho_fin, rho_relax
        self.niter_max, self.mu_tol, self.cov_thre = niter_max, mu_tol, cov_thre
        self.Nsmpl_est, self.Nsmpl_max_final_sampling, self.Nfin_max = Nsmpl_est, Nsmpl_max_final_sampling, Nfin_max
        self.reg_cov = reg_cov
        # initial means: maximin Latin hypercube on [-2, 2]^n
        lhs = LatinHypercube(d=n, scramble=True, optimization='random-cd', seed=np.random.randint(2 ** 31))
        self.mus_init = -2.0 + 4.0 * lhs.random(self.Nmixture)
        self.model_f = multivariate_normal(mean=np.zeros(n), cov=np.eye(n))
        self.levels, self.thresholds, self.pf, self.cov = [], [], [], []

    # -- importance-sampling estimate of P(G < C) under q (reported per level) --
    def _final_sampling(self, q, N, Crelax):
        X = q.rvs(N)
        return (self.LSF(X) - Crelax < 0).astype(int), np.exp(self.model_f.logpdf(X) - q.logpdf(X))

    @staticmethod
    def _pf_cov(I, W):
        pf = np.mean(I * W)
        return pf, (np.std(I * W) / pf if pf > 0 else np.inf) / np.sqrt(len(I))

    def _estimate(self, q, Crelax):
        Nfin = self.Nsmpl_est
        I, W = self._final_sampling(q, Nfin, Crelax)
        pf, cov = self._pf_cov(I, W)
        if not (cov > self.cov_thre and ~np.isclose(cov, self.cov_thre, rtol=1e-3)):
            return pf, cov
        while (cov > self.cov_thre) or ~np.isclose(cov, self.cov_thre, rtol=5e-3):
            if cov < 0.2:
                target = np.min([int(((cov * Nfin ** 0.5) / self.cov_thre) ** 2), self.Nfin_max])
            else:
                target = np.min([Nfin * 2, self.Nfin_max])
            add = int((target - Nfin) / 1.5)
            if add < 1:
                break
            if add > self.Nsmpl_max_final_sampling:
                add = self.Nsmpl_max_final_sampling - Nfin
            I2, W2 = self._final_sampling(q, add, Crelax)
            I, W = np.append(I, I2), np.append(W, W2)
            Nfin += add
            pf, cov = self._pf_cov(I, W)
            if Nfin >= self.Nsmpl_max_final_sampling:
                break
        return pf, cov

    # -- CE update of the mixture on {G - Crelax < 0} (eqs. 15-17 of Kurtz and Song) --
    def _ce_update(self, q, X, I_R):
        ln_q = q.logpdf(X)
        Gamma = np.exp(np.array([(np.log(a) if a > 0 else -np.inf) + c.logpdf(X) - ln_q
                                 for a, c in zip(q.alphas, q.components)]).T)
        ln_W = self.model_f.logpdf(X) - ln_q
        lnq_fail = ln_q[I_R > 0.5]
        r_bar = 1.0
        if lnq_fail.size > 0 and lnq_fail.max() - lnq_fail.min() > 5:
            r_bar = (lnq_fail.max() - lnq_fail.min()) / 5.0
        W = np.exp(ln_W / r_bar)                       # smoothed weights
        IWG = (I_R * W)[:, None] * Gamma
        s_IWG, s_IW = IWG.sum(axis=0), np.sum(I_R * W)
        alpha = s_IWG / s_IW if s_IW > 0 else np.full(self.Nmixture, 1.0 / self.Nmixture)
        alpha = np.where(np.isfinite(alpha) & (alpha > 0), alpha, 1e-12)
        mu = (IWG.T @ X) / np.where(s_IWG > 0, s_IWG, 1.0)[:, None]
        empty = s_IWG <= 0
        mu[empty] = q.mus[empty]
        sig = np.empty((self.Nmixture, self.n, self.n))
        for k in range(self.Nmixture):
            if s_IWG[k] > 0:
                d = X - mu[k]
                sig[k] = (IWG[:, k][:, None] * d).T @ d / s_IWG[k]
            else:
                sig[k] = q.sigmas[k]
            sig[k] += self.reg_cov * np.eye(self.n)
        return GaussianMixture(mu, sig, alpha / alpha.sum())

    def _update_level(self, q, Crelax, rho):
        prev_mus, niter = None, 0
        while True:
            X = q.rvs(size=self.Nsmpl_update)
            G = self.LSF(X)
            I_R = (G - Crelax < 0).astype(int)
            niter += 1
            rho_cur = np.count_nonzero(I_R) / self.Nsmpl_update
            sys.stdout.write(f"AIS: C = {Crelax:.3e}, iteration {niter}, fraction in event = {rho_cur:.3f}\n")
            stagnant = prev_mus is not None and np.max(np.linalg.norm(q.mus - prev_mus, axis=1)) < self.mu_tol
            if rho_cur > rho or niter == self.niter_max or stagnant:
                break
            prev_mus = q.mus.copy()
            q = self._ce_update(q, X, I_R)
        level = self.rho_relax if rho_cur > self.rho_relax else rho_cur * 0.5
        return q, max(np.percentile(G, level * 100), 0)

    def run(self):
        q = GaussianMixture(self.mus_init, [np.eye(self.n)] * self.Nmixture, np.full(self.Nmixture, 1. / self.Nmixture))
        G = self.LSF(q.rvs(size=self.Nsmpl_update))
        rho0 = np.count_nonzero(G < 0) / len(G)
        Crelax = np.max([0, np.percentile(G, self.rho_relax * 100)])
        while True:
            if rho0 > self.rho_init and rho0 > self.rho_fin and np.isclose(Crelax, 0, rtol=1e-6):
                break
            final = np.isclose(Crelax, 0, rtol=1e-6)
            q, C_new = self._update_level(q, Crelax, self.rho_fin if final else self.rho_update)
            pf, cov = self._estimate(q, Crelax)
            sys.stdout.write(f"AIS: level C = {Crelax:.3e}: P(G < C) = {pf:.3e} (cov {cov:.3f})\n")
            self.levels.append(q)
            self.thresholds.append(Crelax)
            self.pf.append(pf)
            self.cov.append(cov)
            if final:
                break
            Crelax = C_new
        return self
