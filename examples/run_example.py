"""Reduce the earthquake scenarios of a small synthetic bridge portfolio to M = 10 maps.

    python examples/run_example.py

Inputs you replace with your own:
    examples/example_sites.csv : lat, lon, vs30, fragility (theta1-4 [g], beta1-4) per site
    proxy_loss(ds)             : cheap proxy loss of damage maps ds (N, n_sites), damage states 0..4
    loss(ds)                   : true loss of the M selected damage maps
Sample sizes are reduced so the example runs in minutes; the paper used
n_update = 10_000 and R = 100_000.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import iss_scenario_reduction as iss

HERE = Path(__file__).parent
sites = pd.read_csv(HERE / 'example_sites.csv')
theta = sites[['theta1', 'theta2', 'theta3', 'theta4']].to_numpy()
beta = sites[['beta1', 'beta2', 'beta3', 'beta4']].to_numpy()

# Proxy loss: share of bridges with DS >= 3 (extensive or complete damage)
def proxy_loss(ds):
    return np.count_nonzero(ds >= 3, axis=1) / ds.shape[1]
#----------------------------------#

# True loss: repair cost = replacement cost x damage ratio of the damage state (HAZUS bridges)
# For illustration, Cheap true loss model is adopted. Users may replace this with expensive network loss model
DAMAGE_RATIO = np.array([0.0, 0.03, 0.08, 0.25, 1.0])        # DS 0 (none) .. 4 (complete)
cost = sites['replacement_cost'].to_numpy()

def loss(ds):
    return (DAMAGE_RATIO[ds] * cost).sum(axis=1)             # million USD per map
#-----------------------------------#

model = iss.RegionalModel(sites, theta, beta, period=1.0, tmax=20)
out = iss.run(model, loss, proxy_loss, M=10, R=100_000, proxy_loss_worst=0.40, n_update=2_000, seed=0)

out['scenarios'].to_csv(HERE / 'scenarios.csv', index=False)
print(out['scenarios'].round(4).to_string())

# Loss curve from the 10 scenarios
levels = np.linspace(0, out['scenarios']['loss'].max() * 1.05, 200)
lam = iss.loss_curve(out['scenarios']['loss'], out['lnW'], out['N'], out['rate'], levels)
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.step(levels, lam, where='post', color='k', lw=1.2)
ax.set_yscale('log')
ax.set_xlabel('Repair cost (million USD)', fontsize=10)
ax.set_ylabel('Annual exceedance rate', fontsize=10)
ax.tick_params(labelsize=10)
ax.text(0.95, 0.9, f'M = {len(out["scenarios"])} scenarios', transform=ax.transAxes, ha='right', fontsize=10)
fig.tight_layout()
fig.savefig(HERE / 'loss_curve.png', dpi=600)
