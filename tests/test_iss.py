import numpy as np
import pandas as pd
import pytest

import iss_scenario_reduction as iss
from iss_scenario_reduction.ais import AnnealedAIS
from iss_scenario_reduction.ucerf3 import sample_ucerf3
from iss_scenario_reduction.ucerf3.geometry import rupture_geometry


def test_fault_geometry_matches_ruptures_db():
    # values of rupture 250000 in ruptures.db (San Andreas, M 8.10)
    g = rupture_geometry(250000, 178.91582009083908)
    assert g['strike_deg'] == pytest.approx(309.13747992203497, abs=1e-12)
    assert g['dip_deg'] == pytest.approx(87.79310344827586, abs=1e-12)
    assert (g['hypo_lat'], g['hypo_lon']) == pytest.approx((34.402927, -117.753579), abs=1e-12)
    assert g['top_edge'][0] == pytest.approx([-115.552535, 32.925506, 0.0])


def test_sampler_inside_box():
    np.random.seed(0)
    rup = sample_ucerf3(np.random.standard_normal((300, 4)), la_lim=[36, 39], lo_lim=[-124, -121], mag_lim=[6, 9])
    assert len(rup) == 300
    assert rup['magnitude'].between(5.95, 9.05).all()
    assert set(rup['source']) <= {'background', 'mappedfault'}


def test_strata_keep_total_weight():
    rng = np.random.default_rng(0)
    loss, lnw = rng.beta(0.3, 3, 5000), rng.normal(0, 0.5, 5000)
    st = iss.optimal_strata(loss, lnw, 10, l_worst=0.4, verbose=False)
    assert np.exp(st['lnW']).sum() == pytest.approx(np.exp(lnw).sum())
    assert sum(m.size for m in st['members']) == 5000


def test_loss_curve_equal_weights():
    lam = iss.loss_curve([1.0, 2.0, 3.0], np.zeros(3), 3, 0.3, [0.5, 1.5, 2.5, 3.5])
    assert lam == pytest.approx([0.3, 0.2, 0.1, 0.0])


def test_ais_toy_problem():
    # P(x1 + x2 > 3.5 sqrt 2) = Phi(-3.5) = 2.33e-4
    np.random.seed(1)
    ais = AnnealedAIS(lambda x: 3.5 - x.sum(1) / np.sqrt(2), 2, 2000, Nmixture=2, rho_relax=0.1, cov_thre=0.1).run()
    assert ais.thresholds[-1] == 0
    assert ais.pf[-1] == pytest.approx(2.33e-4, rel=0.4)


def test_simulate_shape():
    rng = np.random.default_rng(0)
    n = 30
    sites = pd.DataFrame({'lat': 37.6 + 0.3 * rng.random(n), 'lon': -122.2 + 0.3 * rng.random(n), 'vs30': 400.0})
    theta = np.tile([0.3, 0.5, 0.8, 1.2], (n, 1))
    model = iss.RegionalModel(sites, theta, np.full((n, 4), 0.6), tmax=5)
    np.random.seed(0)
    ds = model.simulate(np.random.standard_normal((20, model.n_dim)))
    assert ds.shape == (20, n) and ds.min() >= 0 and ds.max() <= 4


def test_simulate_full_shape():
    rng = np.random.default_rng(0)
    n = 30
    sites = pd.DataFrame({'lat': 37.6 + 0.3 * rng.random(n), 'lon': -122.2 + 0.3 * rng.random(n), 'vs30': 400.0})
    model = iss.RegionalModel(sites, np.tile([0.3, 0.5, 0.8, 1.2], (n, 1)), np.full((n, 4), 0.6))
    np.random.seed(0)
    ds = model.simulate_full(np.random.standard_normal((20, 4 + 2 * n + 1)))
    assert ds.shape == (20, n) and ds.min() >= 0 and ds.max() <= 4


def test_missing_vs30_is_inferred():
    n = 6
    sites = pd.DataFrame({'lat': np.linspace(37.6, 37.9, n), 'lon': -122.2, 'vs30': [400, None, 400, '', 400, np.nan]})
    model = iss.RegionalModel(sites, np.tile([0.3, 0.5, 0.8, 1.2], (n, 1)), np.full((n, 4), 0.6))
    assert list(model.vs_source) == ['measured', 'inferred', 'measured', 'inferred', 'measured', 'inferred']
    assert model.vs30[1] == 760.0
    no_col = iss.RegionalModel(sites.drop(columns='vs30'), model.theta, model.beta, default_vs30=400)
    assert (no_col.vs_source == 'inferred').all() and (no_col.vs30 == 400).all()
    np.random.seed(0)
    rup = model.ruptures(np.random.standard_normal((5, 4)))
    measured = iss.RegionalModel(sites.assign(vs30=400), model.theta, model.beta)
    assert (no_col.ground_motion(rup)[2] > measured.ground_motion(rup)[2]).all()   # inferred: larger phi
