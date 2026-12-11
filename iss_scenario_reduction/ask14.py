"""
Numba-optimized Abrahamson, Silva, & Kamai (2014) NGA-West2 GMPE.

Vectorized batch evaluation over multiple ruptures, sites, and periods.
The output ``ln_med`` array has shape ``(n_rup, n_sites, n_periods)`` so a
problem with 5 ruptures, 10 sites, and 3 periods produces 5*10*3 = 150
intensity-measure values in a single call.

The implementation is based on the reference pyGMM port by Albert Kottke
(see ``abrahamson_silva_kamai_2014.py``). The numerical formulation is
unchanged; the differences are:

* All hot inner loops live in a small set of ``@njit``-compiled helpers so
  the per-(rup, site, period) cost is a tight scalar loop.
* The expensive ``scipy.interpolate.interp1d`` calls used for the Japan
  ``f13`` term and the basin slope have been replaced by inlined linear
  interpolation in the kernel.
* The wrapper performs the broadcasting / default-filling / categorical
  encoding before handing well-shaped float / int / bool ndarrays to the
  numba kernel.
* The full coefficient table is **hardcoded** in this module, so no CSV
  file is required at runtime.

Public entry points
-------------------
``compute_ask14`` - main user-facing function.
``build_coefficient_table`` - if you need the interpolated coefficient
block directly (e.g. for caching across many calls that share the same
period set).
``COEF_TABLE`` - the raw hardcoded ``(24, 46)`` ndarray (period in column 0).
``load_coefficients_csv`` - optional CSV loader if you want to override the
hardcoded table with a custom file.

Examples
--------
>>> import numpy as np
>>> from ask14_numba import compute_ask14
>>> mag = np.array([5.5, 6.5, 7.0, 7.5, 8.0])           # 5 ruptures
>>> dip = np.full(5, 90.0)
>>> v_s30 = np.linspace(200.0, 760.0, 10)               # 10 sites
>>> dist_rup = np.tile(np.linspace(5.0, 200.0, 10), (5, 1))
>>> periods = np.array([0.0, 0.2, 1.0])                  # PGA, Sa(0.2), Sa(1.0)
>>> ln_med, tau, phi = compute_ask14(
...     mag=mag, dip=dip, dist_rup=dist_rup, v_s30=v_s30,
...     periods=periods, mechanism="SS",
... )
>>> ln_med.shape
(5, 10, 3)
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
from numba import njit, prange

__all__ = [
    "V_REF",
    "compute_ask14",
    "compute_ask14_fast",
    "build_coefficient_table",
    "load_coefficients_csv",  # optional, only needed if you supply a custom CSV
    "COEF_TABLE",              # raw hardcoded table (24, 46) - period + 45 coefs
]

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

V_REF = 1180.0  # Reference Vs30 (m/s)

# Mechanism integer codes
MECH_SS = 0
MECH_NS = 1
MECH_RS = 2

# Region integer codes
REG_GLOBAL = 0
REG_CALIFORNIA = 1
REG_CHINA = 2
REG_ITALY = 3
REG_JAPAN = 4
REG_TAIWAN = 5

# Vs-source integer codes
VS_MEASURED = 0
VS_INFERRED = 1

_REGION_CODES = {
    "global": REG_GLOBAL,
    "california": REG_CALIFORNIA,
    "china": REG_CHINA,
    "italy": REG_ITALY,
    "japan": REG_JAPAN,
    "taiwan": REG_TAIWAN,
}
_MECH_CODES = {"SS": MECH_SS, "NS": MECH_NS, "RS": MECH_RS}
_VS_CODES = {"measured": VS_MEASURED, "inferred": VS_INFERRED}

# Coefficient column ordering (must match COEF_TABLE column order after period)
_COEF_NAMES = (
    "m1", "m2", "v_lin", "b", "c", "n", "c4",
    "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8",
    "a10", "a11", "a12", "a13", "a14", "a15", "a17",
    "a43", "a44", "a45", "a46", "a25", "a28", "a29", "a31",
    "a36", "a37", "a38", "a39", "a40", "a41", "a42",
    "s1e", "s2e", "s3", "s4", "s1m", "s2m", "s5", "s6",
)
N_COEF = len(_COEF_NAMES)

# Column indices (must follow _COEF_NAMES order)
(
    IM1, IM2, IV_LIN, IB, IC, IN, IC4,
    IA1, IA2, IA3, IA4, IA5, IA6, IA7, IA8,
    IA10, IA11, IA12, IA13, IA14, IA15, IA17,
    IA43, IA44, IA45, IA46, IA25, IA28, IA29, IA31,
    IA36, IA37, IA38, IA39, IA40, IA41, IA42,
    IS1E, IS2E, IS3, IS4, IS1M, IS2M, IS5, IS6,
) = range(N_COEF)

# Constants from the paper (page 1041 etc.)
_A2HW = 0.2
_H1 = 0.25
_H2 = 1.5
_H3 = -0.75
_PHI_AMP = 0.4

DEFAULT_DIST_CRJB = 15.0


# ---------------------------------------------------------------------------
# Hardcoded coefficient table
# ---------------------------------------------------------------------------
# Source: Abrahamson, Silva, & Kamai (2014), Earthquake Spectra,
# supplementary file ask14_coeffs.m.txt.
# Columns (in order): period, then the 45 coefficients listed in _COEF_NAMES.
# Last two rows are PGA (period = 0.0) and PGV (period = -1.0).

COEF_TABLE = np.array([
    [0.01, 6.75, 5.0, 660.0, -1.47, 2.4, 1.5, 4.5, 0.587, -0.79, 0.275, -0.1, -0.41, 2.1541, 0.0, -0.015, 1.735, 0.0, -0.1, 0.6, -0.3, 1.1, -0.0072, 0.1, 0.05, 0.0, -0.05, -0.0015, 0.0025, -0.0034, -0.1503, 0.265, 0.337, 0.188, 0.0, 0.088, -0.196, 0.044, 0.754, 0.52, 0.47, 0.36, 0.741, 0.501, 0.54, 0.63],
    [0.02, 6.75, 5.0, 680.0, -1.459, 2.4, 1.5, 4.5, 0.598, -0.79, 0.275, -0.1, -0.41, 2.1461, 0.0, -0.015, 1.718, 0.0, -0.1, 0.6, -0.3, 1.1, -0.0073, 0.1, 0.05, 0.0, -0.05, -0.0015, 0.0024, -0.0033, -0.1479, 0.255, 0.328, 0.184, 0.0, 0.088, -0.194, 0.061, 0.76, 0.52, 0.47, 0.36, 0.747, 0.501, 0.54, 0.63],
    [0.03, 6.75, 5.0, 770.0, -1.39, 2.4, 1.5, 4.5, 0.602, -0.79, 0.275, -0.1, -0.41, 2.1566, 0.0, -0.015, 1.615, 0.0, -0.1, 0.6, -0.3, 1.1, -0.0075, 0.1, 0.05, 0.0, -0.05, -0.0016, 0.0023, -0.0034, -0.1447, 0.249, 0.32, 0.18, 0.0, 0.093, -0.175, 0.162, 0.781, 0.52, 0.47, 0.36, 0.769, 0.501, 0.55, 0.63],
    [0.05, 6.75, 5.0, 915.0, -1.219, 2.4, 1.5, 4.5, 0.707, -0.79, 0.275, -0.1, -0.41, 2.0845, 0.0, -0.015, 1.358, 0.0, -0.1, 0.6, -0.3, 1.1, -0.008, 0.1, 0.05, 0.0, -0.05, -0.002, 0.0027, -0.0033, -0.1326, 0.202, 0.289, 0.167, 0.0, 0.133, -0.09, 0.451, 0.81, 0.53, 0.47, 0.36, 0.798, 0.512, 0.56, 0.65],
    [0.075, 6.75, 5.0, 960.0, -1.152, 2.4, 1.5, 4.5, 0.973, -0.79, 0.275, -0.1, -0.41, 2.0285, 0.0, -0.015, 1.258, 0.0, -0.1, 0.6, -0.3, 1.1, -0.0089, 0.1, 0.05, 0.0, -0.05, -0.0027, 0.0032, -0.0029, -0.1353, 0.126, 0.275, 0.173, 0.0, 0.186, 0.09, 0.506, 0.81, 0.54, 0.47, 0.36, 0.798, 0.522, 0.57, 0.69],
    [0.1, 6.75, 5.0, 910.0, -1.23, 2.4, 1.5, 4.5, 1.169, -0.79, 0.275, -0.1, -0.41, 2.0408, 0.0, -0.015, 1.31, 0.0, -0.1, 0.6, -0.3, 1.1, -0.0095, 0.1, 0.05, 0.0, -0.05, -0.0033, 0.0036, -0.0025, -0.1128, 0.022, 0.256, 0.189, 0.0, 0.16, 0.006, 0.335, 0.81, 0.55, 0.47, 0.36, 0.795, 0.527, 0.57, 0.7],
    [0.15, 6.75, 5.0, 740.0, -1.587, 2.4, 1.5, 4.5, 1.442, -0.79, 0.275, -0.1, -0.41, 2.1208, 0.0, -0.022, 1.66, 0.0, -0.1, 0.6, -0.3, 1.1, -0.0095, 0.1, 0.05, 0.0, -0.05, -0.0035, 0.0033, -0.0025, 0.0383, -0.136, 0.162, 0.108, 0.0, 0.068, -0.156, -0.084, 0.801, 0.56, 0.47, 0.36, 0.773, 0.519, 0.58, 0.7],
    [0.2, 6.75, 5.0, 590.0, -2.012, 2.4, 1.5, 4.5, 1.637, -0.79, 0.275, -0.1, -0.41, 2.2241, 0.0, -0.03, 2.22, 0.0, -0.1, 0.6, -0.3, 1.1, -0.0086, 0.1, 0.05, 0.0, -0.03, -0.0033, 0.0027, -0.0031, 0.0775, -0.078, 0.224, 0.115, 0.0, 0.048, -0.274, -0.178, 0.789, 0.565, 0.47, 0.36, 0.753, 0.514, 0.59, 0.7],
    [0.25, 6.75, 5.0, 495.0, -2.411, 2.4, 1.5, 4.5, 1.701, -0.79, 0.275, -0.1, -0.41, 2.3124, 0.0, -0.038, 2.77, 0.0, -0.1, 0.6, -0.24, 1.1, -0.0074, 0.1, 0.05, 0.0, 0.0, -0.0029, 0.0024, -0.0036, 0.0741, 0.037, 0.248, 0.122, 0.0, 0.055, -0.248, -0.187, 0.77, 0.57, 0.47, 0.36, 0.729, 0.513, 0.61, 0.7],
    [0.3, 6.75, 5.0, 430.0, -2.757, 2.4, 1.5, 4.5, 1.712, -0.79, 0.275, -0.1, -0.41, 2.3383, 0.0, -0.045, 3.25, 0.0, -0.1, 0.6, -0.19, 1.03, -0.0064, 0.1, 0.05, 0.03, 0.03, -0.0027, 0.002, -0.0039, 0.2548, -0.091, 0.203, 0.096, 0.0, 0.073, -0.203, -0.159, 0.74, 0.58, 0.47, 0.36, 0.693, 0.519, 0.63, 0.7],
    [0.4, 6.75, 5.0, 360.0, -3.278, 2.4, 1.5, 4.5, 1.662, -0.79, 0.275, -0.1, -0.41, 2.4688, 0.0, -0.055, 3.99, 0.0, -0.1, 0.58, -0.11, 0.92, -0.0043, 0.1, 0.07, 0.06, 0.06, -0.0023, 0.001, -0.0048, 0.2136, 0.129, 0.232, 0.123, 0.0, 0.143, -0.154, -0.023, 0.699, 0.59, 0.47, 0.36, 0.644, 0.524, 0.66, 0.7],
    [0.5, 6.75, 5.0, 340.0, -3.599, 2.4, 1.5, 4.5, 1.571, -0.79, 0.275, -0.1, -0.41, 2.5586, 0.0, -0.065, 4.45, 0.0, -0.1, 0.56, -0.04, 0.84, -0.0032, 0.1, 0.1, 0.1, 0.09, -0.002, 0.0008, -0.005, 0.1542, 0.31, 0.252, 0.134, 0.0, 0.16, -0.159, -0.029, 0.676, 0.6, 0.47, 0.36, 0.616, 0.532, 0.69, 0.7],
    [0.75, 6.75, 5.0, 330.0, -3.8, 2.4, 1.5, 4.5, 1.299, -0.79, 0.275, -0.1, -0.41, 2.6821, 0.0, -0.095, 4.75, 0.0, -0.1, 0.53, 0.07, 0.68, -0.0025, 0.14, 0.14, 0.14, 0.13, -0.001, 0.0007, -0.0041, 0.0787, 0.505, 0.208, 0.129, 0.0, 0.158, -0.141, 0.061, 0.631, 0.615, 0.47, 0.36, 0.566, 0.548, 0.73, 0.69],
    [1.0, 6.75, 5.0, 330.0, -3.5, 2.4, 1.5, 4.5, 1.043, -0.79, 0.275, -0.1, -0.41, 2.763, 0.0, -0.11, 4.3, 0.0, -0.1, 0.5, 0.15, 0.57, -0.0025, 0.17, 0.17, 0.17, 0.14, -0.0005, 0.0007, -0.0032, 0.0476, 0.358, 0.208, 0.152, 0.0, 0.145, -0.144, 0.062, 0.609, 0.63, 0.47, 0.36, 0.541, 0.565, 0.77, 0.68],
    [1.5, 6.75, 5.0, 330.0, -2.4, 2.4, 1.5, 4.5, 0.665, -0.79, 0.275, -0.1, -0.41, 2.8355, 0.0, -0.124, 2.6, 0.0, -0.1, 0.42, 0.27, 0.42, -0.0022, 0.22, 0.21, 0.2, 0.16, -0.0004, 0.0006, -0.002, -0.0163, 0.131, 0.108, 0.118, 0.0, 0.131, -0.126, 0.037, 0.578, 0.64, 0.47, 0.36, 0.506, 0.576, 0.8, 0.66],
    [2.0, 6.75, 5.0, 330.0, -1.0, 2.4, 1.5, 4.5, 0.329, -0.79, 0.275, -0.1, -0.41, 2.8973, 0.0, -0.138, 0.55, 0.0, -0.1, 0.35, 0.35, 0.31, -0.0019, 0.26, 0.25, 0.22, 0.16, -0.0002, 0.0003, -0.0017, -0.1203, 0.123, 0.068, 0.119, 0.0, 0.083, -0.075, -0.143, 0.555, 0.65, 0.47, 0.36, 0.48, 0.587, 0.8, 0.62],
    [3.0, 6.82, 5.0, 330.0, 0.0, 2.4, 1.5, 4.5, -0.06, -0.79, 0.275, -0.1, -0.41, 2.9061, 0.0, -0.172, -0.95, 0.0, -0.1, 0.2, 0.46, 0.16, -0.0015, 0.34, 0.3, 0.23, 0.16, 0.0, 0.0, -0.002, -0.2719, 0.109, -0.023, 0.093, 0.0, 0.07, -0.021, -0.028, 0.548, 0.64, 0.47, 0.36, 0.472, 0.576, 0.8, 0.55],
    [4.0, 6.92, 5.0, 330.0, 0.0, 2.4, 1.5, 4.5, -0.299, -0.79, 0.275, -0.1, -0.41, 2.8888, 0.0, -0.197, -0.95, 0.0, -0.1, 0.0, 0.54, 0.05, -0.001, 0.41, 0.32, 0.23, 0.14, 0.0, 0.0, -0.002, -0.2958, 0.135, 0.028, 0.084, 0.0, 0.101, 0.072, -0.097, 0.527, 0.63, 0.47, 0.36, 0.447, 0.565, 0.76, 0.52],
    [5.0, 7.0, 5.0, 330.0, 0.0, 2.4, 1.5, 4.5, -0.562, -0.765, 0.275, -0.1, -0.41, 2.8984, 0.0, -0.218, -0.93, 0.0, -0.1, 0.0, 0.61, -0.04, -0.001, 0.51, 0.32, 0.22, 0.13, 0.0, 0.0, -0.002, -0.2718, 0.189, 0.031, 0.058, 0.0, 0.095, 0.205, 0.015, 0.505, 0.63, 0.47, 0.36, 0.425, 0.568, 0.72, 0.5],
    [6.0, 7.06, 5.0, 330.0, 0.0, 2.4, 1.5, 4.5, -0.875, -0.711, 0.275, -0.1, -0.41, 2.8955, 0.0, -0.235, -0.91, 0.0, -0.2, 0.0, 0.65, -0.11, -0.001, 0.55, 0.32, 0.2, 0.1, 0.0, 0.0, -0.002, -0.2517, 0.215, 0.024, 0.065, 0.0, 0.133, 0.285, 0.104, 0.477, 0.63, 0.47, 0.36, 0.395, 0.571, 0.7, 0.5],
    [7.5, 7.145, 5.0, 330.0, 0.0, 2.4, 1.5, 4.5, -1.303, -0.634, 0.275, -0.1, -0.41, 2.87, 0.0, -0.255, -0.87, 0.0, -0.2, 0.0, 0.72, -0.19, -0.001, 0.49, 0.275, 0.17, 0.09, 0.0, 0.0, -0.002, -0.14, 0.15, -0.07, 0.0, 0.0, 0.151, 0.329, 0.299, 0.457, 0.63, 0.47, 0.36, 0.378, 0.575, 0.67, 0.5],
    [10.0, 7.25, 5.0, 330.0, 0.0, 2.4, 1.5, 4.5, -1.928, -0.529, 0.275, -0.1, -0.41, 2.8431, 0.0, -0.285, -0.8, 0.0, -0.2, 0.0, 0.8, -0.3, -0.001, 0.42, 0.22, 0.14, 0.08, 0.0, 0.0, -0.002, -0.0216, 0.092, -0.159, -0.05, 0.0, 0.124, 0.301, 0.243, 0.429, 0.63, 0.47, 0.36, 0.359, 0.585, 0.64, 0.5],
    [0.0, 6.75, 5.0, 660.0, -1.47, 2.4, 1.5, 4.5, 0.587, -0.79, 0.275, -0.1, -0.41, 2.1541, 0.0, -0.015, 1.735, 0.0, -0.1, 0.6, -0.3, 1.1, -0.0072, 0.1, 0.05, 0.0, -0.05, -0.0015, 0.0025, -0.0034, -0.1503, 0.265, 0.337, 0.188, 0.0, 0.088, -0.196, 0.044, 0.754, 0.52, 0.47, 0.36, 0.741, 0.501, 0.54, 0.63],
    [-1.0, 6.75, 5.0, 330.0, -2.02, 2400.0, 1.5, 4.5, 5.975, -0.919, 0.275, -0.1, -0.41, 2.3657, 0.0, -0.094, 2.36, 0.0, -0.1, 0.25, 0.22, 0.3, -0.0005, 0.28, 0.15, 0.09, 0.07, -0.0001, 0.0005, -0.0037, -0.1462, 0.377, 0.212, 0.157, 0.0, 0.095, -0.038, 0.065, 0.662, 0.51, 0.38, 0.38, 0.66, 0.51, 0.58, 0.53],
], dtype=np.float64)

# Pre-split views used by build_coefficient_table; computed once at import time.
_PSA_MASK = COEF_TABLE[:, 0] > 0
_PSA_PERIODS = COEF_TABLE[_PSA_MASK, 0]
_PSA_ORDER = np.argsort(_PSA_PERIODS)
_PSA_PERIODS_SORTED = _PSA_PERIODS[_PSA_ORDER]
_LOG_PSA_PERIODS = np.log(_PSA_PERIODS_SORTED)
_PSA_COEFS_SORTED = COEF_TABLE[_PSA_MASK, 1:][_PSA_ORDER]

_PGA_ROW = COEF_TABLE[COEF_TABLE[:, 0] == 0.0, 1:]
_PGV_ROW = COEF_TABLE[COEF_TABLE[:, 0] == -1.0, 1:]


# ---------------------------------------------------------------------------
# Coefficient loading / period interpolation
# ---------------------------------------------------------------------------


def load_coefficients_csv(csv_path: str) -> np.ndarray:
    """Optional: load a custom coefficient CSV that overrides ``COEF_TABLE``.

    The file must follow the column order ``period, m1, m2, ...`` matching
    the original ASK14 supplementary file.  Comment lines beginning with
    ``#`` are ignored.

    Returns a ``(n_rows, N_COEF + 1)`` ndarray (period in column 0).
    """
    rows = []
    with open(csv_path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            rows.append([float(x) for x in s.split(",")])
    arr = np.asarray(rows, dtype=np.float64)
    if arr.shape[1] != N_COEF + 1:
        raise ValueError(
            f"CSV has {arr.shape[1]} columns; expected {N_COEF + 1} "
            f"(period + {N_COEF} coefficients)."
        )
    return arr


def build_coefficient_table(
    periods: Sequence[float],
    coef_table: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return a ``(n_periods, N_COEF)`` array of coefficients at requested periods.

    PSA periods (T > 0) are interpolated linearly in ``log(T)``.  PGA
    (T = 0) and PGV (T = -1) are returned exactly from their dedicated rows.

    Parameters
    ----------
    periods : sequence of float
        Spectral periods (s).  Use 0 for PGA, -1 for PGV.
    coef_table : ndarray, optional
        Custom ``(n_rows, N_COEF + 1)`` table (period in column 0).
        Defaults to the hardcoded ``COEF_TABLE``.
    """
    if coef_table is None:
        log_T_table = _LOG_PSA_PERIODS
        psa_coefs = _PSA_COEFS_SORTED
        pga_rows = _PGA_ROW
        pgv_rows = _PGV_ROW
    else:
        ct = np.asarray(coef_table, dtype=np.float64)
        psa_mask = ct[:, 0] > 0
        psa = ct[psa_mask]
        order = np.argsort(psa[:, 0])
        psa_sorted = psa[order]
        log_T_table = np.log(psa_sorted[:, 0])
        psa_coefs = psa_sorted[:, 1:]
        pga_rows = ct[ct[:, 0] == 0.0, 1:]
        pgv_rows = ct[ct[:, 0] == -1.0, 1:]

    periods = np.asarray(periods, dtype=np.float64).ravel()
    out = np.empty((periods.size, N_COEF), dtype=np.float64)
    for k, T in enumerate(periods):
        if T == 0.0:
            if pga_rows.shape[0] == 0:
                raise ValueError("PGA row (period=0) missing from coefficient table.")
            out[k, :] = pga_rows[0]
        elif T == -1.0:
            if pgv_rows.shape[0] == 0:
                raise ValueError("PGV row (period=-1) missing from coefficient table.")
            out[k, :] = pgv_rows[0]
        elif T > 0:
            log_T = np.log(T)
            for j in range(N_COEF):
                out[k, j] = np.interp(log_T, log_T_table, psa_coefs[:, j])
        else:
            raise ValueError(
                f"Invalid period {T!r}; must be > 0, 0 (PGA), or -1 (PGV)."
            )
    return out


# ---------------------------------------------------------------------------
# Numba kernels - small scalar helpers
# ---------------------------------------------------------------------------


@njit(cache=True, fastmath=True)
def _clip01(x):
    if x < 0.0:
        return 0.0
    elif x > 1.0:
        return 1.0
    return x


@njit(cache=True, fastmath=True)
def _calc_width_default(mag, dip):
    sin_dip = np.sin(np.radians(dip))
    a = 18.0 / sin_dip
    b = 10.0 ** (-1.75 + 0.45 * mag)
    return a if a < b else b


@njit(cache=True, fastmath=True)
def _calc_depth_tor_default(mag):
    # np.interp(mag, [5.0, 7.2], [7.8, 0.0])
    if mag <= 5.0:
        return 7.8
    if mag >= 7.2:
        return 0.0
    return 7.8 * (7.2 - mag) / (7.2 - 5.0)


@njit(cache=True, fastmath=True)
def _calc_depth_1_0_default(v_s30, region):
    """Equations 18 and 19 of ASK14."""
    if region == REG_JAPAN:
        v_ref_loc = 412.0
        num = v_s30 ** 2 + v_ref_loc ** 2
        den = 1360.0 ** 2 + v_ref_loc ** 2
        slope = -5.23 / 2.0
    else:
        v_ref_loc = 610.0
        num = v_s30 ** 4 + v_ref_loc ** 4
        den = 1360.0 ** 4 + v_ref_loc ** 4
        slope = -7.67 / 4.0
    return np.exp(slope * np.log(num / den)) / 1000.0


@njit(cache=True, fastmath=True)
def _v1_at_period(T):
    """``v_1`` used in the site / Taiwan-region terms.

    For T in [0.5, 3.0] this is the published smooth function; for T outside
    that range the period is clipped first (matches the original
    ``np.clip(c.period, 0.5, 3)``).
    """
    if T < 0.5:
        T_c = 0.5
    elif T > 3.0:
        T_c = 3.0
    else:
        T_c = T
    return np.exp(-0.35 * np.log(T_c / 0.5) + np.log(1500.0))


@njit(cache=True, fastmath=True)
def _interp_buckets(x, bins, vals):
    """1D linear interpolation with edge clipping."""
    n = bins.shape[0]
    if x <= bins[0]:
        return vals[0]
    if x >= bins[n - 1]:
        return vals[n - 1]
    for i in range(n - 1):
        if x < bins[i + 1]:
            t = (x - bins[i]) / (bins[i + 1] - bins[i])
            return vals[i] + t * (vals[i + 1] - vals[i])
    return vals[n - 1]


@njit(cache=True, fastmath=True)
def _f13_japan(v_s30, c):
    """Japan region ``f13`` term, interpolated over Vs30 buckets."""
    bins = np.empty(7)
    bins[0] = 150.0; bins[1] = 250.0; bins[2] = 350.0; bins[3] = 450.0
    bins[4] = 600.0; bins[5] = 850.0; bins[6] = 1150.0
    vals = np.empty(7)
    vals[0] = c[IA36]; vals[1] = c[IA37]; vals[2] = c[IA38]; vals[3] = c[IA39]
    vals[4] = c[IA40]; vals[5] = c[IA41]; vals[6] = c[IA42]
    return _interp_buckets(v_s30, bins, vals)


@njit(cache=True, fastmath=True)
def _basin_slope(v_s30, c):
    """Basin slope (a43..a46) interpolated over Vs30 buckets."""
    bins = np.empty(4)
    bins[0] = 150.0; bins[1] = 250.0; bins[2] = 400.0; bins[3] = 700.0
    vals = np.empty(4)
    vals[0] = c[IA43]; vals[1] = c[IA44]; vals[2] = c[IA45]; vals[3] = c[IA46]
    return _interp_buckets(v_s30, bins, vals)


# ---------------------------------------------------------------------------
# Numba kernels - per-period model terms (one rupture, one site, one period)
# ---------------------------------------------------------------------------


@njit(cache=True, fastmath=True)
def _f1_one(mag, dist_rup, c):
    """Magnitude scaling f1."""
    diff = 5.0 - mag
    if diff < 0.0:
        diff = 0.0
    elif diff > 1.0:
        diff = 1.0
    inner = c[IC4] - (c[IC4] - 1.0) * diff
    dist = np.sqrt(dist_rup * dist_rup + inner * inner)
    log_dist = np.log(dist)
    a17_term = c[IA17] * dist_rup

    f1 = c[IA1]
    if mag <= c[IM2]:
        f1 += (
            c[IA4] * (c[IM2] - c[IM1])
            + c[IA8] * (8.5 - c[IM2]) ** 2
            + c[IA6] * (mag - c[IM2])
            + c[IA7] * (mag - c[IM2]) ** 2
            + (c[IA2] + c[IA3] * (c[IM2] - c[IM1])) * log_dist
            + a17_term
        )
    else:
        f1 += (
            c[IA8] * (8.5 - mag) ** 2
            + (c[IA2] + c[IA3] * (mag - c[IM1])) * log_dist
            + a17_term
        )
        if mag <= c[IM1]:
            f1 += c[IA4] * (mag - c[IM1])
        else:
            f1 += c[IA5] * (mag - c[IM1])
    return f1


@njit(cache=True, fastmath=True)
def _f4_one(mag, dip, width, depth_tor, dist_x, dist_y0, has_y0, dist_jb, c):
    """Hanging-wall term f4 for a single (rup, site, period)."""
    t1_arg = 90.0 - dip
    if t1_arg > 60.0:
        t1_arg = 60.0
    t1 = t1_arg / 45.0

    if mag <= 5.5:
        t2 = 0.0
    elif mag < 6.5:
        t2 = 1.0 + _A2HW * (mag - 6.5) - (1.0 - _A2HW) * (mag - 6.5) ** 2
    else:
        t2 = 1.0 + _A2HW * (mag - 6.5)

    cos_dip = np.cos(np.radians(dip))
    r1 = width * cos_dip
    r2 = 3.0 * r1
    if dist_x < r1:
        ratio = dist_x / r1 if r1 != 0.0 else 0.0
        t3 = _H1 + _H2 * ratio + _H3 * ratio * ratio
    elif dist_x < r2:
        t3 = 1.0 - (dist_x - r1) / (r2 - r1)
    else:
        t3 = 0.0

    t4 = 1.0 - depth_tor * depth_tor / 100.0
    t4 = _clip01(t4)

    if not has_y0:
        t5 = 1.0 - dist_jb / 30.0
    else:
        dist_y1 = dist_x * np.tan(np.radians(20.0))
        t5 = 1.0 - (dist_y0 - dist_y1) / 5.0
    t5 = _clip01(t5)

    return c[IA13] * t1 * t2 * t3 * t4 * t5


@njit(cache=True, fastmath=True)
def _site_term_one(resp_ref_k, v_s30, depth_1_0, region, c, T):
    """``f5 + f10`` for one (rup, site, period).

    ``depth_1_0 < 0`` is the sentinel for "missing" (replaces NaN to keep
    ``fastmath=True`` correctness).
    """
    v_1 = _v1_at_period(T)
    v_eff = v_s30 if v_s30 < v_1 else v_1
    vs_ratio = v_eff / c[IV_LIN]
    if vs_ratio < 1.0:
        # Nonlinear branch
        f5 = (
            c[IA10] * np.log(vs_ratio)
            - c[IB] * np.log(resp_ref_k + c[IC])
            + c[IB] * np.log(resp_ref_k + c[IC] * vs_ratio ** c[IN])
        )
    else:
        f5 = (c[IA10] + c[IB] * c[IN]) * np.log(vs_ratio)

    if v_s30 == V_REF or depth_1_0 < 0.0:
        f10 = 0.0
    else:
        depth_default = _calc_depth_1_0_default(v_s30, region)
        ln_dr = np.log((depth_1_0 + 0.01) / (depth_default + 0.01))
        slope = _basin_slope(v_s30, c)
        f10 = slope * ln_dr

    return f5 + f10


@njit(cache=True, fastmath=True)
def _ln_im_one(
    mag, dip, depth_tor, width, mechanism, is_aftershock, on_hw,
    v_s30, depth_1_0,
    dist_rup, dist_jb, dist_x, dist_y0, has_y0, dist_crjb,
    region, c, T, resp_ref_k,
):
    """ln(IM) at one (rup, site, period), mirroring ``_calc_ln_resp``."""
    f1 = _f1_one(mag, dist_rup, c)

    if on_hw:
        f4 = _f4_one(mag, dip, width, depth_tor, dist_x, dist_y0, has_y0, dist_jb, c)
    else:
        f4 = 0.0

    f6 = c[IA15] * _clip01(depth_tor / 20.0)

    if mechanism == MECH_RS:
        f7 = c[IA11] * _clip01(mag - 4.0)
        f8 = 0.0
    elif mechanism == MECH_NS:
        f7 = 0.0
        f8 = c[IA12] * _clip01(mag - 4.0)
    else:  # MECH_SS
        f7 = 0.0
        f8 = 0.0

    if is_aftershock:
        f11 = c[IA14] * _clip01(1.0 - (dist_crjb - 5.0) / 10.0)
    else:
        f11 = 0.0

    site = _site_term_one(resp_ref_k, v_s30, depth_1_0, region, c, T)

    if region == REG_TAIWAN:
        v_1 = _v1_at_period(T)
        v_eff = v_s30 if v_s30 < v_1 else v_1
        vs_ratio = v_eff / c[IV_LIN]
        freg = c[IA31] * np.log(vs_ratio) + c[IA25] * dist_rup
    elif region == REG_CHINA:
        freg = c[IA28] * dist_rup
    elif region == REG_JAPAN:
        f13 = _f13_japan(v_s30, c)
        freg = f13 + c[IA29] * dist_rup
    else:
        freg = 0.0

    return f1 + f4 + f6 + f7 + f8 + f11 + freg + site


@njit(cache=True, fastmath=True)
def _std_one(mag, v_s30, vs_source, region, dist_rup, resp_ref_k, c):
    """(tau, phi) at one (rup, site, period)."""
    if region == REG_JAPAN:
        phi_al = c[IS5] + (c[IS6] - c[IS5]) * _clip01((dist_rup - 30.0) / 50.0)
    else:
        transition = _clip01((mag - 4.0) / 2.0)
        if vs_source == VS_MEASURED:
            phi_al = c[IS1M] + (c[IS2M] - c[IS1M]) * transition
        else:
            phi_al = c[IS1E] + (c[IS2E] - c[IS1E]) * transition

    tau_al = c[IS3] + (c[IS4] - c[IS3]) * _clip01((mag - 5.0) / 2.0)
    tau_b = tau_al

    p2 = phi_al * phi_al - _PHI_AMP * _PHI_AMP
    if p2 < 0.0:
        p2 = 0.0
    phi_b = np.sqrt(p2)

    if v_s30 >= c[IV_LIN]:
        deriv = 0.0
    else:
        deriv = (
            (-c[IB] * resp_ref_k) / (resp_ref_k + c[IC])
            + (c[IB] * resp_ref_k)
            / (resp_ref_k + c[IC] * (v_s30 / c[IV_LIN]) ** c[IN])
        )

    tau = tau_b * (1.0 + deriv)
    phi = np.sqrt(phi_b * phi_b * (1.0 + deriv) ** 2 + _PHI_AMP * _PHI_AMP)
    return tau, phi


# ---------------------------------------------------------------------------
# Numba kernel - batch driver
# ---------------------------------------------------------------------------


@njit(cache=True, fastmath=True)
def _ask14_batch(
    mag, dip, depth_tor, width, mechanism, is_aftershock, on_hw,
    v_s30, depth_1_0, vs_source,
    dist_rup, dist_jb, dist_x, dist_y0, dist_crjb, has_y0,
    coef, periods, region,
):
    n_rup = mag.shape[0]
    n_sites = v_s30.shape[0]
    n_per = coef.shape[0]

    ln_med = np.empty((n_rup, n_sites, n_per))
    tau_out = np.empty((n_rup, n_sites, n_per))
    phi_out = np.empty((n_rup, n_sites, n_per))

    resp_ref = np.empty(n_per)

    for i in range(n_rup):
        m_i = mag[i]
        dip_i = dip[i]
        dtor_i = depth_tor[i]
        wi = width[i]
        mech_i = mechanism[i]
        is_aft_i = is_aftershock[i]
        on_hw_i = on_hw[i]

        for j in range(n_sites):
            v_s30_j = v_s30[j]
            d10_j = depth_1_0[j]
            vs_src_j = vs_source[j]

            d_rup = dist_rup[i, j]
            d_jb = dist_jb[i, j]
            d_x = dist_x[i, j]
            d_y0 = dist_y0[i, j]
            d_crjb = dist_crjb[i, j]
            has_y0_ij = has_y0[i, j]

            # Pass 1: response at the reference Vs30 (no basin term, NaN
            # resp_ref_k - never read because vs_ratio >= 1 at V_REF).
            for k in range(n_per):
                ln_r = _ln_im_one(
                    m_i, dip_i, dtor_i, wi, mech_i, is_aft_i, on_hw_i,
                    V_REF, -1.0,
                    d_rup, d_jb, d_x, d_y0, has_y0_ij, d_crjb,
                    region, coef[k], periods[k], 0.0,
                )
                resp_ref[k] = np.exp(ln_r)

            # Pass 2: response at the actual site
            for k in range(n_per):
                ln_med[i, j, k] = _ln_im_one(
                    m_i, dip_i, dtor_i, wi, mech_i, is_aft_i, on_hw_i,
                    v_s30_j, d10_j,
                    d_rup, d_jb, d_x, d_y0, has_y0_ij, d_crjb,
                    region, coef[k], periods[k], resp_ref[k],
                )
                tau_v, phi_v = _std_one(
                    m_i, v_s30_j, vs_src_j, region, d_rup, resp_ref[k], coef[k]
                )
                tau_out[i, j, k] = tau_v
                phi_out[i, j, k] = phi_v

    return ln_med, tau_out, phi_out


@njit(cache=True, fastmath=True, parallel=True)
def _ask14_batch_fast(
    mag, dip, depth_tor, width, mechanism, is_aftershock, on_hw,
    v_s30, depth_1_0, vs_source,
    dist_rup, dist_jb, dist_x, dist_y0, dist_crjb, has_y0,
    coef, periods, region,
):
    """Parallel + fastmath variant of _ask14_batch.

    Outer rupture loop is `prange`. Each iteration writes to disjoint slices
    of the output arrays so there is no shared-write hazard. A small
    per-thread `resp_ref` scratch is allocated inside the iteration.
    """
    n_rup = mag.shape[0]
    n_sites = v_s30.shape[0]
    n_per = coef.shape[0]

    ln_med = np.empty((n_rup, n_sites, n_per))
    tau_out = np.empty((n_rup, n_sites, n_per))
    phi_out = np.empty((n_rup, n_sites, n_per))

    for i in prange(n_rup):
        m_i = mag[i]
        dip_i = dip[i]
        dtor_i = depth_tor[i]
        wi = width[i]
        mech_i = mechanism[i]
        is_aft_i = is_aftershock[i]
        on_hw_i = on_hw[i]

        resp_ref = np.empty(n_per)

        for j in range(n_sites):
            v_s30_j = v_s30[j]
            d10_j = depth_1_0[j]
            vs_src_j = vs_source[j]

            d_rup = dist_rup[i, j]
            d_jb = dist_jb[i, j]
            d_x = dist_x[i, j]
            d_y0 = dist_y0[i, j]
            d_crjb = dist_crjb[i, j]
            has_y0_ij = has_y0[i, j]

            for k in range(n_per):
                ln_r = _ln_im_one(
                    m_i, dip_i, dtor_i, wi, mech_i, is_aft_i, on_hw_i,
                    V_REF, -1.0,
                    d_rup, d_jb, d_x, d_y0, has_y0_ij, d_crjb,
                    region, coef[k], periods[k], 0.0,
                )
                resp_ref[k] = np.exp(ln_r)

            for k in range(n_per):
                ln_med[i, j, k] = _ln_im_one(
                    m_i, dip_i, dtor_i, wi, mech_i, is_aft_i, on_hw_i,
                    v_s30_j, d10_j,
                    d_rup, d_jb, d_x, d_y0, has_y0_ij, d_crjb,
                    region, coef[k], periods[k], resp_ref[k],
                )
                tau_v, phi_v = _std_one(
                    m_i, v_s30_j, vs_src_j, region, d_rup, resp_ref[k], coef[k]
                )
                tau_out[i, j, k] = tau_v
                phi_out[i, j, k] = phi_v

    return ln_med, tau_out, phi_out


# ---------------------------------------------------------------------------
# Python helpers (default fillers, encoders, broadcasters)
# ---------------------------------------------------------------------------


def _calc_width_default_py(mag, dip):
    return float(min(18.0 / np.sin(np.radians(dip)), 10.0 ** (-1.75 + 0.45 * mag)))


def _calc_depth_tor_default_py(mag):
    return float(np.interp(mag, [5.0, 7.2], [7.8, 0.0]))


def _broadcast_rup_float(value, n_rup, default_filler=None, dip=None, mag=None):
    """Make a (n_rup,) float array; fill NaN entries via ``default_filler``."""
    if value is None:
        if default_filler is None:
            return np.full(n_rup, np.nan, dtype=np.float64)
        if default_filler is _calc_width_default_py:
            return np.array(
                [_calc_width_default_py(mag[i], dip[i]) for i in range(n_rup)],
                dtype=np.float64,
            )
        if default_filler is _calc_depth_tor_default_py:
            return np.array(
                [_calc_depth_tor_default_py(mag[i]) for i in range(n_rup)],
                dtype=np.float64,
            )
        raise AssertionError("Unknown filler")
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 1 and n_rup > 1:
        arr = np.full(n_rup, arr[0], dtype=np.float64)
    if arr.size != n_rup:
        raise ValueError(
            f"Per-rupture array has size {arr.size}, expected {n_rup}."
        )
    if default_filler is not None:
        out = arr.copy()
        for i in range(n_rup):
            if np.isnan(out[i]):
                if default_filler is _calc_width_default_py:
                    out[i] = _calc_width_default_py(mag[i], dip[i])
                elif default_filler is _calc_depth_tor_default_py:
                    out[i] = _calc_depth_tor_default_py(mag[i])
        return out
    return arr


def _broadcast_site_float(value, n_sites, fill_nan_when_missing=True):
    if value is None:
        if fill_nan_when_missing:
            return np.full(n_sites, np.nan, dtype=np.float64)
        raise ValueError("Required site array is None.")
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size == 1 and n_sites > 1:
        arr = np.full(n_sites, arr[0], dtype=np.float64)
    if arr.size != n_sites:
        raise ValueError(
            f"Per-site array has size {arr.size}, expected {n_sites}."
        )
    return arr


def _broadcast_dist_2d(value, default_value, n_rup, n_sites, name):
    if value is None:
        return np.full((n_rup, n_sites), default_value, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (n_rup, n_sites):
        return arr.astype(np.float64, copy=False)
    if arr.shape == (n_sites,) and n_rup == 1:
        return arr.reshape(1, n_sites).astype(np.float64, copy=False)
    if arr.shape == (n_rup,) and n_sites == 1:
        return arr.reshape(n_rup, 1).astype(np.float64, copy=False)
    raise ValueError(
        f"`{name}` shape {arr.shape} cannot be broadcast to ({n_rup}, {n_sites})."
    )


def _broadcast_mechanism(value, n_rup):
    arr = np.empty(n_rup, dtype=np.int64)
    if isinstance(value, str):
        arr[:] = _MECH_CODES[value]
        return arr
    seq = list(value)
    if len(seq) == 1 and n_rup > 1:
        arr[:] = _MECH_CODES[seq[0]]
        return arr
    if len(seq) != n_rup:
        raise ValueError(
            f"`mechanism` length {len(seq)} != n_rup {n_rup}."
        )
    for i, m in enumerate(seq):
        arr[i] = _MECH_CODES[m]
    return arr


def _broadcast_vs_source(value, n_sites):
    arr = np.empty(n_sites, dtype=np.int64)
    if isinstance(value, str):
        arr[:] = _VS_CODES[value]
        return arr
    seq = list(value)
    if len(seq) == 1 and n_sites > 1:
        arr[:] = _VS_CODES[seq[0]]
        return arr
    if len(seq) != n_sites:
        raise ValueError(
            f"`vs_source` length {len(seq)} != n_sites {n_sites}."
        )
    for j, v in enumerate(seq):
        arr[j] = _VS_CODES[v]
    return arr


def _broadcast_bool_rup(value, n_rup, name):
    if np.isscalar(value):
        return np.full(n_rup, bool(value), dtype=np.bool_)
    arr = np.asarray(value, dtype=np.bool_).ravel()
    if arr.size == 1 and n_rup > 1:
        arr = np.full(n_rup, bool(arr[0]), dtype=np.bool_)
    if arr.size != n_rup:
        raise ValueError(f"`{name}` length {arr.size} != n_rup {n_rup}.")
    return arr


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def compute_ask14(
    *,
    mag,
    dip,
    dist_rup,
    v_s30,
    periods,
    mechanism="SS",
    dist_jb=None,
    dist_x=None,
    dist_y0=None,
    dist_crjb=None,
    width=None,
    depth_tor=None,
    depth_1_0=None,
    is_aftershock=False,
    on_hanging_wall=False,
    vs_source="measured",
    region="global",
    coefficients=None,
    coef_table=None,
):
    """Compute ASK14 ground-motion predictions for a batch of inputs.

    Returns
    -------
    ln_med : ndarray, shape (n_rup, n_sites, n_periods)
        Natural log of the median IM.
    tau : ndarray, shape (n_rup, n_sites, n_periods)
        Between-event log standard deviation.
    phi : ndarray, shape (n_rup, n_sites, n_periods)
        Within-event log standard deviation.

    Notes
    -----
    Total log standard deviation is ``np.sqrt(tau**2 + phi**2)``.
    See module docstring for parameter details.
    """
    if region not in _REGION_CODES:
        raise ValueError(
            f"Unknown region {region!r}; choices: {sorted(_REGION_CODES)}"
        )
    region_code = _REGION_CODES[region]

    # Rupture-axis inputs
    mag = np.asarray(mag, dtype=np.float64).ravel()
    n_rup = mag.size
    dip = _broadcast_rup_float(dip, n_rup)
    width = _broadcast_rup_float(
        width, n_rup, default_filler=_calc_width_default_py, mag=mag, dip=dip
    )
    depth_tor = _broadcast_rup_float(
        depth_tor, n_rup, default_filler=_calc_depth_tor_default_py, mag=mag
    )
    mech_arr = _broadcast_mechanism(mechanism, n_rup)
    is_aft_arr = _broadcast_bool_rup(is_aftershock, n_rup, "is_aftershock")
    on_hw_arr = _broadcast_bool_rup(on_hanging_wall, n_rup, "on_hanging_wall")

    # Site-axis inputs
    v_s30 = np.asarray(v_s30, dtype=np.float64).ravel()
    n_sites = v_s30.size
    depth_1_0 = _broadcast_site_float(depth_1_0, n_sites, fill_nan_when_missing=True)
    # Replace NaN with -1.0 sentinel so the fastmath kernel can branch
    # without np.isnan() (which fastmath optimizes away).
    depth_1_0 = np.where(np.isnan(depth_1_0), -1.0, depth_1_0)
    vs_src_arr = _broadcast_vs_source(vs_source, n_sites)

    # (n_rup, n_sites) distance arrays
    dist_rup_arr = np.asarray(dist_rup, dtype=np.float64)
    if dist_rup_arr.shape == (n_sites,) and n_rup == 1:
        dist_rup_arr = dist_rup_arr.reshape(1, n_sites)
    elif dist_rup_arr.shape == (n_rup,) and n_sites == 1:
        dist_rup_arr = dist_rup_arr.reshape(n_rup, 1)
    if dist_rup_arr.shape != (n_rup, n_sites):
        raise ValueError(
            f"`dist_rup` shape {dist_rup_arr.shape} != ({n_rup}, {n_sites})."
        )
    dist_rup_arr = dist_rup_arr.astype(np.float64, copy=False)

    if dist_jb is None:
        dist_jb_arr = dist_rup_arr.copy()
    else:
        dist_jb_arr = _broadcast_dist_2d(dist_jb, np.nan, n_rup, n_sites, "dist_jb")

    if dist_x is None:
        dist_x_arr = dist_rup_arr.copy()
    else:
        dist_x_arr = _broadcast_dist_2d(dist_x, np.nan, n_rup, n_sites, "dist_x")

    if dist_y0 is None:
        dist_y0_arr = np.full((n_rup, n_sites), np.nan, dtype=np.float64)
        has_y0 = np.zeros((n_rup, n_sites), dtype=np.bool_)
    else:
        dist_y0_arr = _broadcast_dist_2d(dist_y0, np.nan, n_rup, n_sites, "dist_y0")
        has_y0 = ~np.isnan(dist_y0_arr)

    if dist_crjb is None:
        dist_crjb_arr = np.full(
            (n_rup, n_sites), DEFAULT_DIST_CRJB, dtype=np.float64
        )
    else:
        dist_crjb_arr = _broadcast_dist_2d(
            dist_crjb, DEFAULT_DIST_CRJB, n_rup, n_sites, "dist_crjb"
        )

    # Coefficient table at requested periods
    periods_arr = np.asarray(periods, dtype=np.float64).ravel()
    if coefficients is None:
        coef = build_coefficient_table(periods_arr, coef_table=coef_table)
    else:
        coef = np.ascontiguousarray(coefficients, dtype=np.float64)
        if coef.shape != (periods_arr.size, N_COEF):
            raise ValueError(
                f"Provided `coefficients` shape {coef.shape} does not match "
                f"({periods_arr.size}, {N_COEF})."
            )

    ln_med, tau, phi = _ask14_batch(
        mag, dip, depth_tor, width, mech_arr, is_aft_arr, on_hw_arr,
        v_s30, depth_1_0, vs_src_arr,
        dist_rup_arr, dist_jb_arr, dist_x_arr,
        dist_y0_arr, dist_crjb_arr, has_y0,
        coef, periods_arr, region_code,
    )
    return ln_med, tau, phi


def compute_ask14_fast(**kwargs):
    """Same API as compute_ask14, but uses the parallel + fastmath kernel.

    Numerically equivalent to compute_ask14 up to fastmath reordering
    (typical max abs diff ~1e-12).
    """
    # Monkeypatch the kernel reference just for this call by replicating
    # the wrapper body. Simpler: call compute_ask14 with a thread-local
    # swap is fragile; just duplicate the lightweight Python prep.
    import sys as _sys
    _mod = _sys.modules[__name__]
    orig = _mod._ask14_batch
    try:
        _mod._ask14_batch = _ask14_batch_fast
        return compute_ask14(**kwargs)
    finally:
        _mod._ask14_batch = orig
