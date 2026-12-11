"""
Optimal proxy-loss stratification of an IS initial sample (proxy_loss_stratification.py).

Strata are placed at target proxy-loss levels l'_1 < ... < l'_A (eq. 21):
    Omega_1 = [0, l'_1), Omega_k = [l'_{k-1}, l'_k), ..., Omega_K = [l'_A, inf),  K = A + 1,
with the IS-estimated exceedance probabilities c_a = (1/N) sum_i w_i 1(l'_i >= l'_a)
geometrically spaced from c_1 to c_A (constant ratio r), l'_A = the worst-case proxy loss and,
by default, l'_1 = the smallest positive proxy loss (Omega_1 = the zero-loss maps).
Within stratum k, map i is drawn with probability w_i / W_k and carries W_k = sum_{i in k} w_i.
"""
import numpy as np


def proxy_loss(ds):
    """Fraction of bridges with DS >= 3 for every damage map (rows of ds)."""
    return np.count_nonzero(ds >= 3, axis=1) / ds.shape[1]


def optimal_strata(loss, lnw, n_strata, l_worst, c_top=None, verbose=True):
    """Stratify N maps with proxy loss `loss` and IS log-weights `lnw` into n_strata bands.

    Returns a dict with, for every NON-EMPTY stratum k:
        members[k] : indices of its maps          p[k]    : selection prob. w_i / W_k
        lnW[k]     : ln W_k (original scale)      edges[k]: (lower, upper) proxy-loss bounds
    plus 'sizes', 'boundaries', 'ratio' (r) and 'N'.
    """
    N = loss.size
    lnw_max = lnw.max()
    w = np.exp(lnw - lnw_max)                 # IS weights, scaled by exp(-lnw_max) (overflow-safe)

    # Weighted survival function on the distinct loss values: S(u) = P(L >= u).
    u_vals, inv = np.unique(loss, return_inverse=True)
    S = np.cumsum(np.bincount(inv, weights=w)[::-1])[::-1] * np.exp(lnw_max) / N

    def surv(level):
        j = np.searchsorted(u_vals, level, side='left')
        return S[j] if j < u_vals.size else 0.0

    l_A = l_worst
    if surv(l_A) <= 0:
        l_A = u_vals[-1]
        print(f"  WARNING: no initial map reaches L_WORST={100*l_worst:.1f}% -> "
              f"l'_A capped at the largest sampled loss {100*l_A:.2f}%")
    c_A   = surv(l_A)
    c_top = surv(u_vals[u_vals > 0][0]) if c_top is None else c_top
    A     = n_strata - 1                                                # number of boundaries
    if A <= 0:                       # one stratum: the whole sample, no boundary
        boundaries, r = np.array([]), np.nan
    elif A == 1:                     # two strata: split only at the worst-case level l'_A
        boundaries, r = np.array([l_A]), np.nan
    else:
        c_target = np.geomspace(c_top, c_A, A)                          # c_1 > ... > c_A
        r = (c_top / c_A) ** (1.0 / (A - 1))
        # level l'_a = smallest sampled loss whose exceedance probability is <= c_a
        idx = np.minimum(np.searchsorted(-S, -c_target * (1 + 1e-12), side='left'), u_vals.size - 1)
        boundaries = np.unique(np.append(u_vals[idx][u_vals[idx] < l_A], l_A))
    if verbose:
        if boundaries.size < A:
            print(f"  {A - boundaries.size} target levels fell on the same sampled loss value "
                  f"and were merged (finite N / discrete losses)")
        if A >= 2:
            print(f"  {boundaries.size} boundaries: l'_1={100*boundaries[0]:.3f}% .. l'_A={100*boundaries[-1]:.1f}%, "
                  f"c_1={c_top:.3e} .. c_A={c_A:.3e}, ratio r={r:.3f} "
                  f"-> eq.23 COV bound (r-1)/(2 sqrt r) = {(r - 1) / (2 * np.sqrt(r)):.3f}")
        else:
            print(f"  {boundaries.size} boundary" + (f" at l'_A={100*l_A:.1f}%" if A == 1 else "")
                  + f" -> {boundaries.size + 1} stratum/strata")

    stratum = np.searchsorted(boundaries, loss, side='right')            # 0 .. len(boundaries)
    edges_all = np.r_[0.0, boundaries, np.inf]
    out = {'members': [], 'p': [], 'lnW': [], 'edges': []}
    for k in range(boundaries.size + 1):
        members = np.flatnonzero(stratum == k)
        if members.size == 0:                       # no initial map in this loss band
            continue
        w_k = w[members]
        out['members'].append(members)
        out['p'].append(w_k / w_k.sum())
        out['lnW'].append(np.log(w_k.sum()) + lnw_max)
        out['edges'].append((edges_all[k], edges_all[k + 1]))
    out['lnW'] = np.array(out['lnW'])
    out['sizes'] = np.array([m.size for m in out['members']])
    out.update(boundaries=boundaries, ratio=r, N=N)
    if verbose:
        s = out['sizes']
        print(f"Stratified {N} maps into {s.size} non-empty strata "
              f"(n_k: min={s.min()} median={int(np.median(s))} max={s.max()})")
    return out
