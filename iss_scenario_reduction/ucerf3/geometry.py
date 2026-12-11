"""Fault-rupture geometry rebuilt from the UCERF3 solution.

Copied unchanged from ucerf3_rupture_sampling/code/enumerate_all_fault_ruptures.py (the
code that wrote ruptures.db), so the top edge, strike, dip and hypocentre of every fault
rupture are the same as in ruptures.db without shipping that 36 GB file. Inputs:
fault_sections.xml.gz (UCERF3 subsection traces) and rup_sections_rle.npz (the subsections
of every rupture, run-length encoded from rup_sections.bin).
"""
from __future__ import annotations

import gzip
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np

DATA = Path(__file__).parent / "data"
_R_EARTH_KM = 6371.0088

def _unify_fast(seg_starts: np.ndarray,
                seg_ends:   np.ndarray,
                segments:   list,
                tolerance:  float = 0.02) -> np.ndarray:
    """Stitch a list of subsection traces into one ordered (lon,lat) array.

    Same algorithm as ``modify_ucerf3.unify_rupture_geometry`` but vectorised
    across remaining segments (~10x faster on real ruptures).
    """
    n = len(segments)
    if n == 0:
        return np.empty((0, 2))
    if n == 1:
        s = segments[0]
        return s if isinstance(s, np.ndarray) else np.asarray(s, dtype=float)

    s0 = segments[0]
    if not isinstance(s0, np.ndarray):
        s0 = np.asarray(s0, dtype=float)

    active = np.ones(n, dtype=bool)
    active[0] = False

    chain_left  = s0.tolist()
    chain_left.reverse()                    # use as a deque for prepend
    chain_right: list = []
    chain_start = s0[0]
    chain_end   = s0[-1]

    starts = seg_starts.copy()
    ends   = seg_ends.copy()

    for _ in range(n - 1):
        ds_app  = ((starts - chain_end ) ** 2).sum(axis=1)   # append
        ds_appr = ((ends   - chain_end ) ** 2).sum(axis=1)   # append_rev
        ds_pre  = ((ends   - chain_start) ** 2).sum(axis=1)  # prepend
        ds_prer = ((starts - chain_start) ** 2).sum(axis=1)  # prepend_rev

        ds_app[~active]  = np.inf
        ds_appr[~active] = np.inf
        ds_pre[~active]  = np.inf
        ds_prer[~active] = np.inf

        D = np.stack([ds_app, ds_appr, ds_pre, ds_prer], axis=0)
        flat = int(D.argmin())
        action_idx, idx = divmod(flat, n)
        d2 = float(D[action_idx, idx])
        if not np.isfinite(d2):
            break
        action = ('append', 'append_rev', 'prepend', 'prepend_rev')[action_idx]
        d = d2 ** 0.5

        seg = segments[idx]
        if not isinstance(seg, np.ndarray):
            seg = np.asarray(seg, dtype=float)
        dedup = d < tolerance
        active[idx] = False

        if action == 'append':
            pts = seg[1:] if dedup else seg
            chain_right.extend(pts.tolist())
            chain_end = seg[-1]
        elif action == 'append_rev':
            seg_r = seg[::-1]
            pts = seg_r[1:] if dedup else seg_r
            chain_right.extend(pts.tolist())
            chain_end = seg_r[-1]
        elif action == 'prepend':
            pts = seg[:-1] if dedup else seg
            chain_left.extend(pts[::-1].tolist())
            chain_start = seg[0]
        else:  # prepend_rev
            seg_r = seg[::-1]
            pts = seg_r[:-1] if dedup else seg_r
            chain_left.extend(pts[::-1].tolist())
            chain_start = seg_r[0]

    full = list(reversed(chain_left)) + chain_right
    return np.asarray(full, dtype=float)


def _safe_float(s, default: float) -> float:
    try:
        v = float(s)
        if np.isfinite(v):
            return v
    except (TypeError, ValueError):
        pass
    return default


def _parse_fault_sections(xml_path: Path) -> Dict[int, dict]:
    """Parse UCERF3 legacy ``fault_sections.xml`` (OpenSHA schema)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    sections: Dict[int, dict] = {}
    for elem in root.iter():
        if "sectionId" not in elem.attrib:
            continue
        sec_id = int(elem.attrib["sectionId"])
        trace_el = elem.find("FaultTrace")
        trace: List[List[float]] = []
        if trace_el is not None:
            for loc in trace_el.findall("Location"):
                trace.append(
                    [float(loc.attrib["Longitude"]),
                     float(loc.attrib["Latitude"])]
                )
        if not trace:
            continue
        sections[sec_id] = {
            "trace": trace,
            "aveDip":         _safe_float(elem.attrib.get("aveDip"),         90.0),
            "aveRake":        _safe_float(elem.attrib.get("aveRake"),        0.0),
            "aveUpperDepth":  _safe_float(elem.attrib.get("aveUpperDepth"),  0.0),
            "aveLowerDepth":  _safe_float(elem.attrib.get("aveLowerDepth"),  15.0),
            "dipDirection":   _safe_float(elem.attrib.get("dipDirection"),   0.0),
            "parentSectionName": elem.attrib.get("parentSectionName", ""),
            "parentSectionId":   int(elem.attrib.get("parentSectionId", -1)),
        }
    return sections


def _haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * _R_EARTH_KM * np.arcsin(np.sqrt(a))


def _trace_length_km(trace: np.ndarray) -> float:
    if len(trace) < 2:
        return 0.0
    d = _haversine_km(trace[:-1, 0], trace[:-1, 1],
                      trace[1:, 0], trace[1:, 1])
    return float(d.sum())


def _initial_bearing_deg(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = (np.cos(lat1) * np.sin(lat2)
         - np.sin(lat1) * np.cos(lat2) * np.cos(dlon))
    return (np.degrees(np.arctan2(x, y)) + 360.0) % 360.0


def _trace_strike_deg(trace: np.ndarray) -> float:
    if len(trace) < 2:
        return 0.0
    brs = _initial_bearing_deg(trace[:-1, 0], trace[:-1, 1],
                               trace[1:, 0], trace[1:, 1])
    rad = np.radians(brs)
    return float((np.degrees(np.arctan2(np.sin(rad).mean(),
                                        np.cos(rad).mean())) + 360) % 360)


def _offset_trace_km(trace: np.ndarray, bearing_deg: float,
                     dist_km: float) -> np.ndarray:
    lat = np.radians(trace[:, 1])
    lon = np.radians(trace[:, 0])
    d_over_r = dist_km / _R_EARTH_KM
    br = np.radians(bearing_deg)
    lat2 = np.arcsin(
        np.sin(lat) * np.cos(d_over_r)
        + np.cos(lat) * np.sin(d_over_r) * np.cos(br)
    )
    lon2 = lon + np.arctan2(
        np.sin(br) * np.sin(d_over_r) * np.cos(lat),
        np.cos(d_over_r) - np.sin(lat) * np.sin(lat2),
    )
    return np.column_stack([np.degrees(lon2), np.degrees(lat2)])


def _rupture_surface_info(trace_2d: np.ndarray,
                          dip_deg: float,
                          upper_depth_km: float,
                          lower_depth_km: float,
                          rake_deg: float,
                          dip_direction_deg: float) -> dict:
    info: dict = {
        "strike_deg":           _trace_strike_deg(trace_2d),
        "dip_deg":              float(dip_deg),
        "rake_deg":             float(rake_deg),
        "top_edge_depth_km":    float(upper_depth_km),
        "bottom_edge_depth_km": float(lower_depth_km),
        "length_km":            _trace_length_km(trace_2d),
    }

    sin_dip = max(np.sin(np.radians(dip_deg)), 1e-6)
    width = max(lower_depth_km - upper_depth_km, 0.0) / sin_dip
    info["width_km"] = float(width)
    info["area_km2"] = float(info["length_km"] * width)

    strike = info["strike_deg"]
    dd_dir = dip_direction_deg if dip_direction_deg else (strike + 90.0)
    dd_dir = dd_dir % 360.0
    horiz_width = width * np.cos(np.radians(dip_deg))
    bottom_trace = _offset_trace_km(trace_2d, dd_dir, horiz_width)

    outline = np.vstack([trace_2d, bottom_trace[::-1], trace_2d[:1]])
    info["outline_lonlat"] = outline.tolist()
    info["top_edge"] = [[float(p[0]), float(p[1]), float(upper_depth_km)]
                       for p in trace_2d]
    info["bottom_edge"] = [[float(p[0]), float(p[1]), float(lower_depth_km)]
                           for p in bottom_trace]

    mid = len(trace_2d) // 2
    info["hypo_lon"] = float(trace_2d[mid, 0])
    info["hypo_lat"] = float(trace_2d[mid, 1])
    info["hypo_depth_km"] = float((upper_depth_km + lower_depth_km) / 2.0)
    info["surface_engine"] = "numpy"
    return info


def _build_section_arrays(sections: Dict[int, dict]):
    max_sid = max(sections.keys()) + 1
    sec_traces = [None] * max_sid
    sec_starts = np.full((max_sid, 2), np.nan)
    sec_ends   = np.full((max_sid, 2), np.nan)
    sec_dip       = np.full(max_sid, np.nan)
    sec_upper     = np.full(max_sid, np.nan)
    sec_lower     = np.full(max_sid, np.nan)
    sec_dip_dir   = np.full(max_sid, np.nan)
    sec_parent    = np.full(max_sid, -1, dtype=np.int64)
    sec_parent_name = [""] * max_sid
    for sid, sec in sections.items():
        t = np.asarray(sec["trace"], dtype=float)
        if t.size < 2:
            continue
        sec_traces[sid] = t
        sec_starts[sid] = t[0]
        sec_ends[sid]   = t[-1]
        sec_dip[sid]     = sec["aveDip"]
        sec_upper[sid]   = sec["aveUpperDepth"]
        sec_lower[sid]   = sec["aveLowerDepth"]
        sec_dip_dir[sid] = sec["dipDirection"]
        sec_parent[sid]  = sec["parentSectionId"]
        sec_parent_name[sid] = sec["parentSectionName"]
    return {
        "traces":      sec_traces,
        "starts":      sec_starts,
        "ends":        sec_ends,
        "dip":         sec_dip,
        "upper":       sec_upper,
        "lower":       sec_lower,
        "dip_dir":     sec_dip_dir,
        "parent":      sec_parent,
        "parent_name": sec_parent_name,
        "max_sid":     max_sid,
    }


@lru_cache(maxsize=1)
def _sections():
    with gzip.open(DATA / "fault_sections.xml.gz") as f:
        return _build_section_arrays(_parse_fault_sections(f))


@lru_cache(maxsize=1)
def _runs():
    z = np.load(DATA / "rup_sections_rle.npz")
    start, length = z["run_start"].astype(np.int64), z["run_len"].astype(np.int64)
    offset = np.r_[0, np.cumsum(z["nruns"].astype(np.int64))]
    return start, length, offset


def rupture_subsections(rupture_id):
    """Subsection ids of a fault rupture, in rup_sections.bin order."""
    start, length, offset = _runs()
    return np.concatenate([start[j] + np.sign(length[j]) * np.arange(abs(length[j]))
                           for j in range(offset[rupture_id], offset[rupture_id + 1])])


def rupture_geometry(rupture_id, rake_deg):
    """Same fields as a ruptures.db row: top_edge, bottom_edge, strike/dip/rake, hypocentre."""
    sec = _sections()
    good = [s for s in rupture_subsections(int(rupture_id)).tolist()
            if 0 <= s < sec["max_sid"] and sec["traces"][s] is not None]
    if not good:
        return None
    good_arr = np.asarray(good, dtype=np.int64)
    seg_traces = [sec["traces"][s] for s in good]
    if len(seg_traces) == 1:
        trace = seg_traces[0]
    else:
        trace = _unify_fast(sec["starts"][good_arr], sec["ends"][good_arr], seg_traces, tolerance=0.02)
    if trace.shape[0] < 2:
        return None
    dd = sec["dip_dir"][good_arr]
    rad = np.radians(dd[~np.isnan(dd)])
    avg_dd = float((np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) + 360) % 360) if rad.size else 0.0
    return _rupture_surface_info(
        trace_2d=trace, dip_deg=float(np.nanmean(sec["dip"][good_arr])),
        upper_depth_km=float(np.nanmean(sec["upper"][good_arr])),
        lower_depth_km=float(np.nanmean(sec["lower"][good_arr])),
        rake_deg=float(rake_deg), dip_direction_deg=avg_dd)
