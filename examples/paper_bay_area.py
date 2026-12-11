"""The paper's analysis: San Francisco Bay Area road network, 6,732 bridges, travel-time delay.

Houng and Ceferino, Optimal Sampling-based Scenario Reduction Framework for Regional
Seismic Risk Modeling (pipeline steps p00-p09 of the paper's code, without JB10 and OPS).

    python examples/paper_bay_area.py  path/to/bay_area_drive_fragility_matched_vs30.graphml

Input: the OSM drive network of the Bay Area with bridge fragility (HAZUS) and Vs30 on the
bridge edges, GRAPHML below (bay_area_drive_fragility_matched_vs30.graphml).
Extra packages for this example: osmnx, networkx.

Steps
    1. bridges (sites) and their fragility from the graph; proxy loss = share of bridges with
       DS >= 3, worst case 40 %; true loss = travel-time delay of the network
    2.-3. PPCA model (tmax = 20, reference eigenpairs + PCA basis) and annealed AIS on 5 latents
    4. R = 100,000 initial maps from q_alpha with IS weights
    benchmark: true loss of ALL R initial maps, loss curve by IS (PPCA + IS, as in the paper)
    5.-6. NCASE = 100 reduced sets of M maps for every M; their true loss is that of the selected
       initial maps, so no new network analysis is needed
Outputs (OUT folder): the initial sample with its true losses, the reduced sets, and a figure.
The travel-time delay of 100,000 maps is by far the longest step: it runs on N_WORKERS processes
and is saved every CHUNK maps, so an interrupted run continues where it stopped.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

import iss_scenario_reduction as iss

# --- settings (paper values) -------------------------------------------------------------------
GRAPHML = Path(sys.argv[1] if len(sys.argv) > 1 else 'data/osm/bay_area_drive_fragility_matched_vs30.graphml')
OUT = Path('results_paper')
LA_LIM, LO_LIM, MAG_LIM = [35.89, 39.89], [-124.53, -120.21], [6.0, 9.0]
TMAX, PERIOD = 20, 1.0
PROXY_LOSS_WORST = 0.40          # l'_A
N_UPDATE = 10_000                # maps per AIS iteration
R = 100_000                      # initial maps
M_LIST = [1, 3, 5, 7, 10, 20, 50, 100]
NCASE = 100                      # reduced sets per M
RATE = 0.1536                    # annual earthquake rate used in the paper (p08); model.eq_rate() gives
                                 # 0.198 for this box from the bundled UCERF3 rates
SEED = 0
N_WORKERS, CHUNK = os.cpu_count(), 1000

# travel-time delay (ttdelay_common.py)
N_SOURCES = N_TARGETS = 10       # seeded origin / destination nodes
FUNC_FACTOR = np.array([1.0, 1.0, 0.5, 0.25, 0.10])   # speed factor of a bridge edge by DS
CLOSED_TT = 1e12                 # travel time of a closed (DS 4) bridge edge


# --- 1. network, bridges, losses ---------------------------------------------------------------
def is_bridge(data):
    tag = data.get('bridge', 'no')
    return ('yes' in tag) if isinstance(tag, list) else (tag == 'yes')


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load_network():
    """Road graph with travel times, bridge edges (in graph order) and the bridge table."""
    G = ox.load_graphml(GRAPHML)
    G.graph.setdefault('crs', 'epsg:4326')
    G = ox.routing.add_edge_travel_times(ox.routing.add_edge_speeds(G))
    edges, rows = [], []
    for u, v, k, d in G.edges(keys=True, data=True):
        if is_bridge(d):
            edges.append((u, v, k))
            rows.append({'lat': num(G.nodes[u].get('y')), 'lon': num(G.nodes[u].get('x')), 'vs30': num(d.get('vs30')),
                         **{f'{p}{j}': num(d.get(f'{p}_{ds}')) for p in ('theta', 'beta')
                            for j, ds in enumerate(['slight', 'moderate', 'extensive', 'complete'], 1)}})
    return G, edges, pd.DataFrame(rows)


class TravelTimeDelay:
    """Increase of the characteristic travel time 1/E (s), E = mean of 1/(shortest travel time)
    over N_SOURCES x N_TARGETS seeded node pairs, when the bridges are damaged."""

    def __init__(self):
        self.G, self.edges, _ = load_network()
        rng = np.random.default_rng(0)
        nodes = list(self.G.nodes())
        self.sources = list(rng.choice(nodes, size=N_SOURCES, replace=False))
        self.targets = list(rng.choice(nodes, size=N_TARGETS, replace=False))
        self.inv_E0 = 1.0 / max(self.efficiency(), 1e-30)

    def efficiency(self):
        s = 0.0
        for u in self.sources:
            sp = nx.single_source_dijkstra_path_length(self.G, u, weight='travel_time')
            s += sum(1.0 / sp[v] for v in self.targets if v != u and sp.get(v, 0) > 0)
        return s / (len(self.sources) * len(self.targets))

    def __call__(self, ds):
        out = np.empty(len(ds))
        for i, row in enumerate(ds):
            backup = []
            for (u, v, k), d in zip(self.edges, row):
                if d >= 2:
                    e = self.G[u][v][k]
                    backup.append((e, e['travel_time']))
                    e['travel_time'] = CLOSED_TT if d == 4 else e['travel_time'] / FUNC_FACTOR[d]
            out[i] = 1.0 / max(self.efficiency(), 1e-30) - self.inv_E0
            for e, tt in backup:
                e['travel_time'] = tt
        return out


def proxy_loss(ds):
    return np.count_nonzero(ds >= 3, axis=1) / ds.shape[1]


_engine = None


def _loss_chunk(ds):
    global _engine
    if _engine is None:
        _engine = TravelTimeDelay()
    return _engine(ds)


def true_loss_all(ds, lnw, path):
    """Travel-time delay (s) of every map, CHUNK maps per task, saved after every chunk.
    A saved file is reused only if it belongs to the same initial sample (same IS weights)."""
    loss = np.full(len(ds), np.nan)
    if path.exists():
        saved = np.load(path)
        if np.array_equal(saved['lnw'], lnw):
            loss = saved['loss']
    todo = [i for i in range(0, len(ds), CHUNK) if np.isnan(loss[i:i + CHUNK]).any()]
    with Pool(N_WORKERS) as pool:
        for i, li in zip(todo, pool.imap(_loss_chunk, [ds[i:i + CHUNK] for i in todo])):
            loss[i:i + CHUNK] = li
            np.savez(path, loss=loss, lnw=lnw)
            print(f'travel-time delay: {np.count_nonzero(~np.isnan(loss))} / {len(ds)} maps', flush=True)
    return loss


def main():
    if not GRAPHML.exists():
        sys.exit(f'road graph not found: {GRAPHML}\n'
                 'usage: python examples/paper_bay_area.py path/to/bay_area_drive_fragility_matched_vs30.graphml')
    OUT.mkdir(exist_ok=True)
    np.random.seed(SEED)
    _, _, bridges = load_network()
    bridges.to_csv(OUT / 'bridges.csv', index=False)
    theta = bridges[[f'theta{j}' for j in range(1, 5)]].to_numpy()
    beta = bridges[[f'beta{j}' for j in range(1, 5)]].to_numpy()
    print(f'{len(bridges)} bridges')

    # --- 2.-3. model and AIS proposal ----------------------------------------------------------
    model = iss.RegionalModel(bridges, theta, beta, period=PERIOD, tmax=TMAX,
                              la_lim=LA_LIM, lo_lim=LO_LIM, mag_lim=MAG_LIM)
    model.build_references()                                # reference eigenpairs + PCA basis (p00)
    q, ais = iss.fit_proposal(model, proxy_loss, PROXY_LOSS_WORST, n_update=N_UPDATE)

    # --- 4. initial sample and the PPCA + IS benchmark -----------------------------------------
    sample = iss.initial_sample(model, q, proxy_loss, R=R)
    loss = true_loss_all(sample['ds'], sample['lnw'], OUT / 'initial_sample_loss.npz')
    np.savez(OUT / 'initial_sample.npz', lnw=sample['lnw'], proxy_loss=sample['proxy_loss'], loss=loss,
             x=sample['x'], magnitude=sample['ruptures']['magnitude'].to_numpy(float),
             hyp_lat=sample['ruptures']['hyp_lat'].to_numpy(float),
             hyp_lon=sample['ruptures']['hyp_lon'].to_numpy(float))

    # --- 5.-6. reduced sets (p08): NCASE draws of one map per stratum -------------------------
    sets = {}
    for M in M_LIST:
        st = iss.optimal_strata(sample['proxy_loss'], sample['lnw'], M, l_worst=PROXY_LOSS_WORST)
        rng = np.random.default_rng(0)
        idx = np.array([[rng.choice(m, p=p) for m, p in zip(st['members'], st['p'])] for _ in range(NCASE)])
        sets[M] = {'idx': idx, 'lnW': st['lnW'], 'N': st['N'], 'loss': loss[idx]}
        np.savez(OUT / f'proposed_M{M}.npz', idx_cases=idx, lnW=st['lnW'], N=st['N'], loss=loss[idx],
                 edges=np.array(st['edges']))

    # --- figure: benchmark vs. reduced sets ----------------------------------------------------
    levels = np.linspace(0, np.nanmax(loss) / 60, 400)                        # minutes
    w = np.exp(sample['lnw'])
    bench = RATE / R * np.array([(w * (loss / 60 > l)).sum() for l in levels])
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.8), sharex=True, sharey=True)
    for a, M in zip(axes.flat, M_LIST):
        s = sets[M]
        C = np.array([iss.loss_curve(s['loss'][c] / 60, s['lnW'], s['N'], RATE, levels) for c in range(NCASE)])
        lo, md, hi = np.percentile(C, [5, 50, 95], axis=0)
        a.fill_between(levels, np.maximum(lo, 1e-12), hi, color='C0', alpha=0.2, lw=0, step='post')
        a.plot(levels, md, 'C0', lw=1.2, drawstyle='steps-post')
        a.plot(levels, bench, 'k--', lw=1.0, drawstyle='steps-post')
        a.set_yscale('log')
        a.set_ylim(1e-6, 0.3)
        a.grid(which='major', alpha=0.3)
        a.grid(which='minor', alpha=0.15)
        a.tick_params(labelsize=10)
        a.text(0.95, 0.88, f'M = {M}', transform=a.transAxes, ha='right', fontsize=10)
    axes[0, 0].text(0.95, 0.75, 'PPCA + IS,\nall R maps', transform=axes[0, 0].transAxes, ha='right', va='top', fontsize=10)
    axes[0, 1].text(0.95, 0.75, 'proposed', color='C0', transform=axes[0, 1].transAxes, ha='right', va='top', fontsize=10)
    fig.supxlabel('Travel-time delay (min)', fontsize=10)
    fig.supylabel('Annual exceedance rate', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'loss_curves.png', dpi=600)


if __name__ == '__main__':
    main()
