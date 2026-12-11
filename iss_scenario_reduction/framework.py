"""The proposed scenario-reduction framework (paper Figure 4).

    Step 1  proxy loss l'(damage map), worst case l'_A          (user-defined proxy_loss function)
    Step 2  adapt only the first n_adapt latents (rupture s, lat, lon, M and site u_1)
    Step 3  annealed multi-level AIS on {l' >= l'_A}  ->  q_alpha = (1/T) sum_t g_t
    Step 4  R initial maps from q_alpha with weights w = f / q_alpha
    Step 5  M proxy-loss strata; one map per stratum (prob. w_i / W_k), weight W_k
    Step 6  true loss of the M selected maps                      (user loss function)
    Output  loss curve lambda(l) = rate / R * sum_k W_k 1(L_k > l) and the M scenarios with their rates
"""
import numpy as np
import pandas as pd

from .ais import AnnealedAIS, GaussianMixture, combine_gm_mixtures
from .stratify import optimal_strata


def _with_remaining_latents(model, x):
    """Append N(0, 1) for the latents that are not adapted."""
    return np.c_[x, np.random.normal(size=(len(x), model.n_dim - x.shape[1]))]


def fit_proposal(model, proxy_loss, proxy_loss_worst=0.40, n_adapt=5, n_mixture=2,
                 n_update=10_000, **ais_options):
    """Step 3: annealed multi-level AIS on {proxy_loss(ds) >= proxy_loss_worst}; returns (q_alpha, ais).

    proxy_loss(ds) -> (N,): cheap proxy of the loss of damage maps ds (N, n_sites).
    Paper settings are the defaults.
    """
    options = dict(rho_update=0.4, rho_fin=0.3, rho_relax=0.1, cov_thre=0.1, niter_max=7,
                   Nsmpl_max_final_sampling=10_000)
    options.update(ais_options)

    def lsf(x):
        return proxy_loss_worst - proxy_loss(model.simulate(_with_remaining_latents(model, x)))

    ais = AnnealedAIS(lsf, n_adapt, n_update, Nmixture=n_mixture, **options).run()
    return combine_gm_mixtures(ais.levels), ais


def initial_sample(model, q, proxy_loss, R=100_000):
    """Step 4: R damage maps from q with IS log-weights ln f(x) - ln q(x) and their ruptures."""
    n_adapt = q.ndim
    f = GaussianMixture(mus=[np.zeros(n_adapt)], sigmas=[np.eye(n_adapt)], alphas=[1.0])
    x = q.rvs(size=R)
    lnw = f.logpdf(x) - q.logpdf(x)
    ds, rup = model.simulate(_with_remaining_latents(model, x), return_ruptures=True)
    return {'x': x, 'lnw': lnw, 'ds': ds, 'proxy_loss': proxy_loss(ds), 'ruptures': rup.reset_index(drop=True)}


def select_scenarios(sample, M, proxy_loss_worst=0.40, seed=0):
    """Step 5: one map per proxy-loss stratum (K = M strata), drawn with probability w_i / W_k."""
    st = optimal_strata(sample['proxy_loss'], sample['lnw'], M, l_worst=proxy_loss_worst)
    rng = np.random.default_rng(seed)
    idx = np.array([rng.choice(m, p=p) for m, p in zip(st['members'], st['p'])])
    return {'idx': idx, 'lnW': st['lnW'], 'N': st['N'], 'edges': np.array(st['edges']), 'ds': sample['ds'][idx],
            'ruptures': sample['ruptures'].iloc[idx].reset_index(drop=True)}


def loss_curve(losses, lnW, N, rate, levels):
    """lambda(l) = rate / N * sum_k W_k 1(L_k > l): annual rate of exceeding each loss level."""
    W = np.exp(np.asarray(lnW))
    return rate / N * np.array([(W * (np.asarray(losses) > l)).sum() for l in np.atleast_1d(levels)])


def run(model, loss_function, proxy_loss, M, R=100_000, proxy_loss_worst=0.40, n_adapt=5, rate=None,
        seed=0, **ais_options):
    """Steps 3-6 in one call.

    loss_function(ds) -> (M,) true loss of damage maps ds (M, n_sites) with damage states 0..n_ds.
    proxy_loss(ds)    -> (N,) cheap proxy loss of damage maps; used by AIS and the strata.
    Returns a dict with the M scenarios (table with rupture, proxy loss, true loss and annual rate),
    their damage maps, the proposal and the inputs of loss_curve().
    """
    np.random.seed(seed)
    q, ais = fit_proposal(model, proxy_loss, proxy_loss_worst, n_adapt, **ais_options)
    sample = initial_sample(model, q, proxy_loss, R)
    sel = select_scenarios(sample, M, proxy_loss_worst, seed)
    losses = np.asarray(loss_function(sel['ds']), dtype=float)
    rate = model.eq_rate() if rate is None else rate
    rup = sel['ruptures']
    table = pd.DataFrame({'magnitude': rup['magnitude'].to_numpy(float), 'hyp_lat': rup['hyp_lat'].to_numpy(float),
                          'hyp_lon': rup['hyp_lon'].to_numpy(float), 'source': rup['source'].to_numpy(),
                          'rupture_id': rup['rupture_id'].to_numpy(),
                          'stratum_low': sel['edges'][:, 0], 'stratum_high': sel['edges'][:, 1],
                          'proxy_loss': sample['proxy_loss'][sel['idx']], 'loss': losses,
                          'annual_rate': rate * np.exp(sel['lnW']) / sel['N']})
    return {'scenarios': table, 'ds': sel['ds'], 'traces': rup['trace_geometry'].to_numpy(),
            'lnW': sel['lnW'], 'N': sel['N'], 'rate': rate, 'proposal': q, 'ais': ais}
