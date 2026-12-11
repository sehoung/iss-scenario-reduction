# iss-scenario-reduction

Optimal sampling-based scenario reduction for regional seismic risk: importance sampling (IS) and stratified sampling (SS), or ISS for short. The code reduces the earthquake scenarios that drive the risk of a spatially distributed portfolio to a small set of M damage maps with weights. The M maps reproduce the portfolio's loss curve. It implements the framework of

> Houng, S. and Ceferino, L. *Optimal Sampling-based Scenario Reduction Framework for Regional Seismic Risk Modeling.*

The package is standalone. The UCERF3 rupture model, the ASK14 ground-motion model, the Loth and Baker (2013) spatial correlation and the PPCA damage model all ship with it. You supply:

* **sites**: latitude, longitude and Vs30 of every asset. Vs30 is optional: an empty `vs30` (or no `vs30` column) means unknown, and that site gets `default_vs30` (760 m/s) as an *inferred* Vs30, for which ASK14 uses a larger within-event standard deviation;
* **fragility curves**: a lognormal median `theta` [g] and dispersion `beta` per site and damage state, in Sa(T);
* **proxy loss function**: a cheap proxy of the loss, `proxy_loss(ds) -> (N,)`, evaluated on every simulated map (AIS and stratification);
* **loss function**: the true loss, `loss(ds) -> (M,)`, evaluated only on the M selected maps.

In both, `ds` is an `(N, n_sites)` array of damage states (0 = none).

## Workflow

| step | what | in the code |
|---|---|---|
| inputs | models (UCERF3 ruptures, ASK14, PPCA) and budget M | `RegionalModel(sites, theta, beta)` |
| 1 | proxy loss l′ (user-defined) and worst case l′_A (default 40%) | `proxy_loss`, `proxy_loss_worst` |
| 2 | dimension reduction: adapt only the rupture latents (s, lat, lon, M) and the first site latent u₁ | `n_adapt=5` |
| 3 | annealed multi-level AIS on {l′ ≥ l′_A}; proposal q_α = (1/T) Σ_t g_t | `fit_proposal` |
| 4 | initial sampling: R maps from q_α with weights w = f/q_α | `initial_sample` |
| 5 | stratified resampling: M proxy-loss strata, one map per stratum, weight W_k | `select_scenarios` |
| 6 | true-loss simulation of the M selected maps only | your `loss` function |
| output | loss curve λ(l) = ν/R Σ_k W_k 1(L_k > l) and the M scenarios with annual rates | `loss_curve`, `run` |

Here ν is the annual rate of UCERF3 earthquakes in the rupture box.

## Install

```bash
git clone https://github.com/sehoung/iss-scenario-reduction.git
cd iss-scenario-reduction
pip install -e .
```

Python ≥ 3.10 with numpy, scipy, pandas, pyarrow, numba, scikit-learn and matplotlib.

## Quick start

```python
import numpy as np, pandas as pd
import iss_scenario_reduction as iss

sites = pd.read_csv('examples/example_sites.csv')            # lat, lon, vs30, theta1-4, beta1-4, ...
theta = sites[['theta1', 'theta2', 'theta3', 'theta4']].to_numpy()
beta  = sites[['beta1', 'beta2', 'beta3', 'beta4']].to_numpy()

def proxy_loss(ds):                                           # your proxy loss: share of sites with DS >= 3
    return np.count_nonzero(ds >= 3, axis=1) / ds.shape[1]

damage_ratio = np.array([0, 0.03, 0.08, 0.25, 1.0])
def loss(ds):                                                 # your true loss
    return (damage_ratio[ds] * sites['replacement_cost'].to_numpy()).sum(axis=1)

model = iss.RegionalModel(sites, theta, beta, period=1.0, tmax=20)
out = iss.run(model, loss, proxy_loss, M=10)                  # R = 100,000 maps by default

out['scenarios']          # rupture, stratum, proxy loss, loss and annual rate of each scenario
out['ds']                 # (M, n_sites) damage maps
iss.loss_curve(out['scenarios']['loss'], out['lnW'], out['N'], out['rate'], levels=[10, 50, 100])
```

`examples/run_example.py` runs this on 300 synthetic bridges with smaller sample sizes and plots the loss curve.

`examples/paper_bay_area.py` reproduces the paper's analysis: 6,732 bridges of the San Francisco Bay Area road network, travel-time delay as the true loss, the paper's settings (R = 100,000, `n_update` = 10,000, M = 1 to 100, 100 reduced sets each), and the PPCA + IS benchmark from the true loss of all R initial maps. It needs the OSM road graph with bridge fragility and Vs30, which is not in this repository (271 MB), and `osmnx`: `python examples/paper_bay_area.py path/to/bay_area_drive_fragility_matched_vs30.graphml`.

The steps can also be called one at a time, for example to keep the initial sample and select sets of several sizes M:

```python
q, ais = iss.fit_proposal(model, proxy_loss, proxy_loss_worst=0.40)
sample = iss.initial_sample(model, q, proxy_loss, R=100_000)
sel    = iss.select_scenarios(sample, M=20, proxy_loss_worst=0.40)
```

## Options

| argument | default (paper value) | meaning |
|---|---|---|
| `period` | 1.0 s | spectral period of the intensity measure Sa(T) used by the fragility curves |
| `tmax` | 20 | PPCA latent variables per map |
| `la_lim`, `lo_lim` | site bounding box ± 2° (paper: 35.89–39.89°N, 124.53–120.21°W) | box of the rupture hypocentres |
| `mag_lim` | (6.0, 9.0) | magnitude range |
| `method` | `'exact'` | `'exact'` eigendecomposes the PPCA matrix for every rupture, which is simple and practical up to a few thousand sites. `'reference'` updates precomputed reference eigenpairs and is fast for large portfolios: call `model.build_references()` once first. |
| `proxy_loss_worst` | 0.40 | worst-case proxy loss l′_A |
| `n_adapt` | 5 | adapted latents (s, lat, lon, M, u₁) |
| `n_update` | 10,000 | maps per AIS iteration |
| `R` | 100,000 | initial maps from q_α |
| `rate` | from UCERF3 inside the box | annual earthquake rate ν |

## Benchmark without PPCA

`model.simulate_full(X)` simulates damage maps the standard way, for example for a naive Monte Carlo benchmark of the loss curve. It samples UCERF3 ruptures by their occurrence rates, computes ASK14 ground motion with between-event and spatially correlated within-event residuals, and draws the damage state of each site from its fragility curves. `X` holds `4 + 2 n_sites + 1` standard normals per map:

```python
X = np.random.standard_normal((100_000, 4 + 2 * model.n_sites + 1))
ds = model.simulate_full(X)
```

## Source model

`iss_scenario_reduction/ucerf3` contains the UCERF3 rupture sampler (UCERF3-TI true mean solution, fault and gridded background sources), stored compactly as about 45 MB of data. The top edge of every fault rupture is rebuilt from its subsection traces with the same algorithm that produced the full rupture database. For a random check of 400 ruptures it agrees with that database to 1e-13.

## Tests

```bash
pip install pytest
pytest tests
```

## Citation

If you use this code, please cite the paper above.

## License

BSD 3-Clause (see LICENSE). UCERF3 data: Field et al. (2014, 2015), distributed with OpenSHA.
