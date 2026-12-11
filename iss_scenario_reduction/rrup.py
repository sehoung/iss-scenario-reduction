"""Distance from sites to the top edge (polyline) of a rupture, in km (rrup.py, rrup_top_traces.py)."""
import numpy as np
import numba
from numba.typed import List

# WGS-84
A = 6378137.0
F = 1 / 298.257223563
E_SQ = F * (2 - F)


@numba.jit(nopython=True)
def geodetic_to_ecef(geo_points_array):
    """
    Converts an array of Geodetic coordinates to an array of ECEF coordinates.

    Args:
        geo_points_array (np.array): A 2D numpy array where each row is a point
                                     [latitude, longitude, altitude].

    Returns:
        np.array: A 2D numpy array where each row is the corresponding
                  ECEF coordinate [x, y, z] in meters.
    """
    num_points = geo_points_array.shape[0]
    ecef_points_array = np.empty_like(geo_points_array)
    
    for i in range(num_points):
        lat, lon, alt = geo_points_array[i]

        # Convert latitude and longitude from degrees to radians
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        
        # Calculate the radius of curvature in the prime vertical
        n = A / np.sqrt(1 - E_SQ * np.sin(lat_rad)**2)
        
        # Calculate ECEF coordinates
        x = (n + alt) * np.cos(lat_rad) * np.cos(lon_rad)
        y = (n + alt) * np.cos(lat_rad) * np.sin(lon_rad)
        z = (n * (1 - E_SQ) + alt) * np.sin(lat_rad)
        
        ecef_points_array[i] = np.array([x, y, z])
        
    return ecef_points_array


@numba.jit(nopython=True, fastmath=True, boundscheck=False, cache=True)
def _distances_to_trace_fast(trace_ecef, site_ecef):
    """Optimized: segments-outer, scalar math, squared dist, single sqrt at end."""
    num_sites = site_ecef.shape[0]
    n_pts = trace_ecef.shape[0]
    distances = np.empty(num_sites, dtype=np.float64)

    if n_pts == 1:
        p0 = trace_ecef[0, 0]
        p1 = trace_ecef[0, 1]
        p2 = trace_ecef[0, 2]
        for i in range(num_sites):
            dx = site_ecef[i, 0] - p0
            dy = site_ecef[i, 1] - p1
            dz = site_ecef[i, 2] - p2
            distances[i] = np.sqrt(dx * dx + dy * dy + dz * dz) * 0.001
        return distances

    min_d2 = np.full(num_sites, np.inf)
    n_seg = n_pts - 1
    for j in range(n_seg):
        p1x = trace_ecef[j, 0]
        p1y = trace_ecef[j, 1]
        p1z = trace_ecef[j, 2]
        vx = trace_ecef[j + 1, 0] - p1x
        vy = trace_ecef[j + 1, 1] - p1y
        vz = trace_ecef[j + 1, 2] - p1z
        vdv = vx * vx + vy * vy + vz * vz
        degenerate = vdv < 1e-9
        inv_vdv = 0.0 if degenerate else 1.0 / vdv

        for i in range(num_sites):
            sx = site_ecef[i, 0]
            sy = site_ecef[i, 1]
            sz = site_ecef[i, 2]
            wx = sx - p1x
            wy = sy - p1y
            wz = sz - p1z
            if degenerate:
                d2 = wx * wx + wy * wy + wz * wz
            else:
                t = (wx * vx + wy * vy + wz * vz) * inv_vdv
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                dx = wx - t * vx
                dy = wy - t * vy
                dz = wz - t * vz
                d2 = dx * dx + dy * dy + dz * dz
            if d2 < min_d2[i]:
                min_d2[i] = d2

    for i in range(num_sites):
        distances[i] = np.sqrt(min_d2[i]) * 0.001
    return distances


@numba.jit(nopython=True, fastmath=True, boundscheck=False, cache=True)
def calc_Rrup_toptrace_numba_fast(top_trace_list, site_coord):
    """Optimized version of calc_Rrup_toptrace_numba."""
    site_ecef = geodetic_to_ecef(site_coord)
    dist_list = List()
    for trace in top_trace_list:
        n_pts = trace.shape[0]
        trace_geo = np.empty((n_pts, 3), dtype=np.float64)
        for k in range(n_pts):
            trace_geo[k, 0] = trace[k, 0]
            trace_geo[k, 1] = trace[k, 1]
            trace_geo[k, 2] = -trace[k, 2] * 1000.0
        trace_ecef = geodetic_to_ecef(trace_geo)
        dist_list.append(_distances_to_trace_fast(trace_ecef, site_ecef))
    return dist_list


def rrup_top_trace(top_edge_lonlatdepth, site_coord):
    """Rrup (km) of every site to one rupture top edge given as (lon, lat, depth_km) rows."""
    t = np.asarray(top_edge_lonlatdepth, dtype=float)
    trace = np.c_[t[:, 1], t[:, 0], t[:, 2]]
    return np.squeeze(calc_Rrup_toptrace_numba_fast(trace[np.newaxis, :, :], site_coord))
