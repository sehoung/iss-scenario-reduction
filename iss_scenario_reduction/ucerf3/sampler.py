"""UCERF3 rupture sampler, vendored from ucerf3_rupture_sampling (sample_custom.py,
sample_ucerf3_fault.py, sample_ucerf3_background.py).

The functions are copied unchanged except that
  * the input tables are read once from the package data (``data/``) and cached,
  * fault-rupture geometry comes from ``geometry.rupture_geometry`` (identical to the
    rows of ruptures.db) instead of the 36 GB SQLite file,
  * the rupture-bin index of the fault catalog is built once and reused,
  * the custom-PDF options of sample_custom (unused by the framework) are left out.

    sample_ucerf3(X, la_lim, lo_lim, mag_lim)   X: (N, 4) standard normals (s, lat, lon, M)
"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import ast
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from .geometry import rupture_geometry

DATA = Path(__file__).parent / "data"


@lru_cache(maxsize=1)
def fault_ruptures():
    """UCERF3 fault ruptures (row order of ucerf3_all_fault_ruptures_summary.parquet)."""
    return pd.read_parquet(DATA / "fault_ruptures.parquet")


@lru_cache(maxsize=1)
def fault_grid():
    return pd.read_parquet(DATA / "fault_grid.parquet")


@lru_cache(maxsize=1)
def background_rates():
    """UCERF3 gridded background rates (unified_gridded_rate.csv)."""
    return pd.read_parquet(DATA / "background_rates.parquet")


@lru_cache(maxsize=1)
def _fault_bin_index():
    return build_rupture_bin_index(fault_ruptures())


@lru_cache(maxsize=1)
def _by_id():
    return fault_ruptures().set_index('rupture_id')


def get_rupture_details_batch(rupture_ids):
    """Same dict as the ruptures.db lookup of sample_custom, rebuilt from the UCERF3 solution."""
    out = {}
    for rid in rupture_ids:
        row = _by_id().loc[int(rid)]
        g = rupture_geometry(int(rid), row['rake_deg'])
        if g is not None:
            out[rid] = {'hyp_lat': g['hypo_lat'], 'hyp_lon': g['hypo_lon'], 'magnitude': float(row['magnitude']),
                        'top_edge': g['top_edge'], 'bottom_edge': g['bottom_edge'],
                        'strike_deg': g['strike_deg'], 'dip_deg': g['dip_deg'], 'rake_deg': g['rake_deg']}
    return out


def sample_ucerf3(smplZ, la_lim=None, lo_lim=None, mag_lim=None):
    """Sample UCERF3 ruptures (background and fault) from standard normals smplZ (N, 4).

    Returns a dataframe with magnitude, hyp_lat, hyp_lon, trace_geometry, SoF, source,
    rupture_id (as sample_custom.sample_ucerf3 with no custom PDFs).
    """
    df = fault_ruptures()
    df_gridded = fault_grid()
    rate_bgr, rate_flt = 2.140185, 0.472723
    if la_lim is not None or lo_lim is not None or mag_lim is not None:
        rate_bgr, rate_flt, df_gridded = _compute_local_rates(
            df_gridded, la_lim=la_lim, lo_lim=lo_lim, mag_lim=mag_lim,
            rate_bgr_global=rate_bgr, rate_flt_global=rate_flt)
        if rate_bgr <= 0 and rate_flt <= 0:
            warnings.warn("No UCERF3 sources within the specified la_lim/lo_lim/mag_lim box.")
            return pd.DataFrame(columns=['magnitude', 'hyp_lat', 'hyp_lon', 'trace_geometry',
                                         'SoF', 'source', 'rupture_id'])

    src_smpl = sample_src(smplZ[:, 0], rate_bgr=rate_bgr, rate_flt=rate_flt)
    Nsmpl_bgr, Nsmpl_flt = src_smpl['bgr'], src_smpl['flt']
    # The first Nsmpl_bgr samples are for background, the rest for fault sources
    Z_bgr = smplZ[:Nsmpl_bgr, 1:]
    Z_flt = smplZ[Nsmpl_bgr:, 1:]

    if Nsmpl_flt > 0 and len(df_gridded) > 0:
        smpl_rupture_flt = sample_ruptures_rvs(sample_from_grid(Z_flt, df_gridded), df,
                                               bin_index=_fault_bin_index())
    else:
        smpl_rupture_flt = pd.DataFrame(columns=list(df.columns) + ['original_rupture_id'])
    smpl_rupture_bgr = ucerf3_background_rvs(Z_bgr, la_lim=la_lim, lo_lim=lo_lim, mag_lim=mag_lim)
    return unify_rupture_dataframes(smpl_rupture_bgr, smpl_rupture_flt)


def local_rate(la_lim=None, lo_lim=None, mag_lim=None):
    """Annual rate of UCERF3 earthquakes (background + fault) inside the box."""
    rate_bgr, rate_flt = 2.140185, 0.472723
    if la_lim is None and lo_lim is None and mag_lim is None:
        return rate_bgr + rate_flt
    rate_bgr, rate_flt, _ = _compute_local_rates(fault_grid(), la_lim=la_lim, lo_lim=lo_lim, mag_lim=mag_lim,
                                                 rate_bgr_global=rate_bgr, rate_flt_global=rate_flt)
    return rate_bgr + rate_flt


def determine_sof(strike, dip, rake):
    """
    Determine Style of Faulting (SoF) from strike, dip, and rake angles.
    R = Reverse, N = Normal, SS = Strike-Slip
    Uses the P-axis and T-axis convention (Stein & Wysession, 2003)
    """
    strike_rad = np.radians(strike)
    dip_rad = np.radians(dip)
    rake_rad = np.radians(rake)

    # Calculate P and T axes plunge angles
    # P-axis is the pressure axis (compression), T-axis is tension
    # Using Aki & Richards (1980) convention

    # Simplified classification based on rake angle
    # Rake: -180 to -90 or 0 to 90 = right-lateral (SS)
    #       -90 to 0 = right-lateral dip-slip
    #       90 to 180 = left-lateral dip-slip
    # More robust: use P and T axis angles

    # Calculate P-axis plunge from rake and dip
    # For pure reverse: rake ~ 90, for pure normal: rake ~ -90, for pure SS: rake ~ 0 or 180

    rake_abs = abs(rake)

    if rake_abs < 30 or rake_abs > 150:  # Strike-slip dominated
        return 'SS'
    elif rake > 30:  # Reverse or thrust faulting
        return 'R'
    else:  # Normal faultingss
        return 'N'


def parse_trace_value(trace_value):
    if trace_value is None:
        return None
    if isinstance(trace_value, str):
        try:
            trace_value = ast.literal_eval(trace_value)
        except (ValueError, SyntaxError):
            return None
    if isinstance(trace_value, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(trace_value, dtype=float)
        except ValueError:
            return None
        if arr.ndim == 1 and arr.size % 3 == 0:
            arr = arr.reshape(-1, 3)
        return arr
    return None


def normalize_trace_geometry(trace_pair):
    if trace_pair is None or len(trace_pair) != 2:
        return None
    upper = parse_trace_value(trace_pair[0])
    lower = parse_trace_value(trace_pair[1])
    if upper is None or lower is None:
        return None
    return (upper, lower)


def sample_src(X, rate_bgr = 2.140185, rate_flt = 0.472723, q_bgr=None): # default rate_bgr is for Mmin=5.0
    # X = 1-dimensional standard normal
    #
    # q_bgr : optional proposal probability of drawing a 'bgr' sample. When None
    #   (default) the NATIVE split p_bgr = rate_bgr/(rate_bgr+rate_flt) is used, so
    #   the source dimension is sampled from its native distribution (weight 1).
    #   When given, the background/fault split is importance-sampled with this
    #   proposal probability; the corresponding per-source IS weight factor
    #   p_native(src)/q(src) must be applied separately (see importance_weights).
    rate_tot = rate_bgr + rate_flt
    if rate_tot <= 0:
        raise ValueError("rate_bgr + rate_flt must be > 0.")
    p_bgr = rate_bgr / rate_tot
    p_flt = rate_flt / rate_tot

    p = [p_bgr, p_flt]

    # Proposal split used for the actual draw (defaults to the native split).
    thr_bgr = p_bgr if q_bgr is None else float(q_bgr)

    u = norm.cdf(X)
    samples = np.where(u < thr_bgr, 'bgr', 'flt')

    unique, counts = np.unique(samples, return_counts=True)
    results = dict(zip(unique, counts))
    # Ensure both keys are always present so callers can index without KeyError
    results.setdefault('bgr', 0)
    results.setdefault('flt', 0)
    return results


def _filter_grid_by_box(df_gridded, la_lim=None, lo_lim=None, mag_lim=None):
    """Return a subset of df_gridded whose Latitude/Longitude/Magnitude bin
    centers fall inside the la_lim/lo_lim/mag_lim box."""
    lat = df_gridded['Latitude'].astype(float).to_numpy()
    lon = df_gridded['Longitude'].astype(float).to_numpy()
    mag = df_gridded['Magnitude'].astype(float).to_numpy()
    mask = np.ones(len(df_gridded), dtype=bool)
    if la_lim is not None:
        la_min, la_max = sorted(la_lim)
        mask &= (lat >= la_min) & (lat <= la_max)
    if lo_lim is not None:
        lo_min, lo_max = sorted(lo_lim)
        mask &= (lon >= lo_min) & (lon <= lo_max)
    if mag_lim is not None:
        m_min, m_max = sorted(mag_lim)
        mask &= (mag >= m_min) & (mag <= m_max)
    return df_gridded.loc[mask].reset_index(drop=True)


def _compute_local_rates(df_gridded, la_lim=None, lo_lim=None, mag_lim=None,
                         ratefile=None, mmin=5.0,
                         rate_bgr_global=2.140185,
                         rate_flt_global=0.472723):
    """
    Recompute (rate_bgr, rate_flt) so they reflect only the rate that lies
    inside the la_lim/lo_lim/mag_lim box.

    Background: read the gridded background rate file directly, restrict to
    cells inside the lat/lon box, and sum the magnitude columns within
    [max(mmin, mag_lim_min), mag_lim_max] to get the in-box rate.

    Fault: scale the global fault rate by the fraction of fault probability
    mass inside the box (df_gridded['Probability'] is normalized).

    Also returns the spatially+magnitude-filtered df_gridded for use in fault
    sampling.
    """
    # --- Fault rate ---
    df_gridded_filtered = _filter_grid_by_box(df_gridded, la_lim, lo_lim, mag_lim)
    prob_total = float(df_gridded['Probability'].astype(float).sum())
    prob_in_box = float(df_gridded_filtered['Probability'].astype(float).sum())
    if prob_total > 0:
        rate_flt_local = rate_flt_global * (prob_in_box / prob_total)
    else:
        rate_flt_local = 0.0

    # --- Background rate ---
    df_bgr = background_rates()
    if la_lim is not None:
        la_min, la_max = sorted(la_lim)
        df_bgr = df_bgr[(df_bgr['Latitude'] >= la_min) & (df_bgr['Latitude'] <= la_max)]
    if lo_lim is not None:
        lo_min, lo_max = sorted(lo_lim)
        df_bgr = df_bgr[(df_bgr['Longitude'] >= lo_min) & (df_bgr['Longitude'] <= lo_max)]

    # Effective magnitude bounds for background mag columns
    if mag_lim is not None:
        m_min, m_max = sorted(mag_lim)
        eff_min = max(mmin, m_min)
        eff_max = m_max
    else:
        eff_min, eff_max = mmin, float('inf')

    if len(df_bgr) == 0:
        rate_bgr_local = 0.0
    else:
        mag_cols = []
        for col in df_bgr.columns:
            try:
                mv = float(col)
            except ValueError:
                continue
            if (mv >= eff_min - 1e-6) and (mv <= eff_max + 1e-6):
                mag_cols.append(col)
        rate_bgr_local = float(df_bgr[mag_cols].sum().sum()) if mag_cols else 0.0

    return rate_bgr_local, rate_flt_local, df_gridded_filtered


def unify_rupture_dataframes(bgr_df, flt_df):
    """
    Combine background and fault rupture samples into unified dataframe with
    standardized columns: magnitude, hyp_lat, hyp_lon, trace_geometry, SoF, source, rupture_id
    """

    expected_cols = ['magnitude', 'hyp_lat', 'hyp_lon', 'trace_geometry',
                     'SoF', 'source', 'rupture_id']

    # Process background ruptures
    if len(bgr_df) == 0:
        bgr_unified = pd.DataFrame(columns=expected_cols)
    else:
        bgr_unified = bgr_df.copy()
        bgr_unified.rename(columns={
            'Latitude': 'hyp_lat',
            'Longitude': 'hyp_lon',
            'Magnitude': 'magnitude',
            'SOF': 'SoF'
        }, inplace=True)
        bgr_unified['source'] = 'background'
        bgr_unified['rupture_id'] = np.nan  # Blank for background
        # Normalize background trace geometry to a consistent (upper, lower) tuple of numpy arrays
        bgr_unified['trace_geometry'] = [normalize_trace_geometry(pair)
                                            for pair in zip(bgr_unified['Upper_Trace'], bgr_unified['Lower_Trace'])]
        bgr_unified = bgr_unified[expected_cols]


    # Process fault ruptures
    if len(flt_df) == 0:
        flt_unified = pd.DataFrame(columns=expected_cols)

        dfs_to_concat = [bgr_unified, flt_unified]
        unified_df = pd.concat(
            [df for df in dfs_to_concat if not df.empty],
            ignore_index=True
        )

        return unified_df

    flt_unified = flt_df.copy()
    flt_unified.rename(columns={
        'hypo_lat': 'hyp_lat',
        'hypo_lon': 'hyp_lon'
    }, inplace=True)
    flt_unified['source'] = 'mappedfault'
    # Use the original rupture ID preserved from sample_ruptures_rvs
    flt_unified['rupture_id'] = flt_df['original_rupture_id']

    # Load trace geometry and SoF from parts files using batch reading
    traces = []
    sofs = []
    hyp_lats = []
    hyp_lons = []
    mags = []

    #print("Batch loading rupture details from part files...")
    rupture_ids = flt_unified['rupture_id'].tolist()
    rupture_details_cache = get_rupture_details_batch(rupture_ids)
    #print(f"Loaded {len(rupture_details_cache)} ruptures from {len(set(rid // 1000 for rid in rupture_ids))} part files")

    #print("Processing fault ruptures...")
    for idx, row in flt_unified.iterrows():
        rupture_id = row['rupture_id']
        rup_details = rupture_details_cache.get(int(rupture_id))
        #print(rup_details)
        if rup_details:
            # append trace
            trace = normalize_trace_geometry((rup_details.get('top_edge'), rup_details.get('bottom_edge')))
            traces.append(trace)

            # append magnitude
            mag = rup_details.get('magnitude')
            mags.append(mag)

            # append hypocentral location
            if trace is not None:
                hyp_lons.append(rup_details.get('hyp_lon'))
                hyp_lats.append(rup_details.get('hyp_lat'))

            # append Style of Faulting
            strike = rup_details.get('strike_deg')
            dip = rup_details.get('dip_deg')
            rake = rup_details.get('rake_deg')
            if strike is not None and dip is not None and rake is not None:
                sof = determine_sof(strike, dip, rake)
            else:
                sof = 'U'
            sofs.append(sof)

        else:
            traces.append(None)
            sofs.append('U')
            #hyp_lons.append(row['hyp_lon'])
            #hyp_lats.append(row['hyp_lat'])
    #print("Finished processing fault ruptures.")

    flt_unified['trace_geometry'] = traces
    flt_unified['SoF'] = sofs
    flt_unified['hyp_lat'] = hyp_lats
    flt_unified['hyp_lon'] = hyp_lons
    if len(mags) > 0:
        flt_unified['magnitude'] = mags

    flt_cols = ['magnitude', 'hyp_lat', 'hyp_lon', 'trace_geometry', 'SoF', 'source', 'rupture_id']
    flt_unified = flt_unified[flt_cols]

    # Combine into single dataframe
    dfs_to_concat = [bgr_unified, flt_unified]
    unified_df = pd.concat(
        [df for df in dfs_to_concat if not df.empty],
        ignore_index=True
    )
    #unified_df = pd.concat([bgr_unified, flt_unified], ignore_index=True)
    return unified_df


def sample_from_grid(Z, grid_df):
    # Z is (n_samples, 3) standard normal: [lat, lon, mag]
    prob_col = grid_df.columns[3]
    U = norm.cdf(Z)
    
    # Initialize output arrays
    sampled_lats = np.zeros(len(Z))
    sampled_lons = np.zeros(len(Z))
    sampled_mags = np.zeros(len(Z))
    
    # --- 1. Marginal CDF: P(Lat) ---
    lat_marg = grid_df.groupby('Latitude')[prob_col].sum()
    lat_vals = lat_marg.index.values
    lat_cdf = (lat_marg / lat_marg.sum()).cumsum().values
    
    # Sample Latitudes discretely
    sampled_lats = lat_vals[np.searchsorted(lat_cdf, U[:, 0])]
    
    # To optimize, we loop over the unique latitudes we just sampled 
    # instead of doing a groupby on every single individual point.
    unique_lats = np.unique(sampled_lats)
    
    for u_lat in unique_lats:
        # Mask to find which samples were assigned this latitude
        mask_lat = (sampled_lats == u_lat)
        
        # Subset the grid to ONLY this latitude
        df_lat = grid_df[grid_df['Latitude'] == u_lat]
        
        # --- 2. Conditional CDF: P(Lon | Lat) ---
        lon_marg = df_lat.groupby('Longitude')[prob_col].sum()
        
        # Safe divide-by-zero check
        if lon_marg.sum() == 0:
            continue
            
        lon_vals = lon_marg.index.values
        lon_cdf = (lon_marg / lon_marg.sum()).cumsum().values
        
        # Sample Longitudes conditionally based on U[:, 1]
        u2_subset = U[mask_lat, 1]
        sampled_lons[mask_lat] = lon_vals[np.searchsorted(lon_cdf, u2_subset)]
        
        # Look at the unique longitudes sampled for this specific latitude
        unique_lons_here = np.unique(sampled_lons[mask_lat])
        
        for u_lon in unique_lons_here:
            # Mask to find which samples have this specific (Lat, Lon) combination
            mask_lat_lon = mask_lat & (sampled_lons == u_lon)
            
            # Subset the grid to ONLY this (Lat, Lon) combination
            df_lat_lon = df_lat[df_lat['Longitude'] == u_lon]
            
            # --- 3. Conditional CDF: P(Mag | Lat, Lon) ---
            mag_marg = df_lat_lon.groupby('Magnitude')[prob_col].sum()
            
            if mag_marg.sum() == 0:
                continue
                
            mag_vals = mag_marg.index.values
            mag_cdf = (mag_marg / mag_marg.sum()).cumsum().values
            
            # Sample Magnitudes conditionally based on U[:, 2]
            u3_subset = U[mask_lat_lon, 2]
            sampled_mags[mask_lat_lon] = mag_vals[np.searchsorted(mag_cdf, u3_subset)]
            
    return np.column_stack((sampled_lats, sampled_lons, sampled_mags))


def quantize_grid_bin(values, step=0.1):
    """Quantize coordinates or magnitudes into the 0.1-grid bin center."""
    values = np.asarray(values, dtype=float)
    scale = 1.0 / step
    bins = np.floor((values + step / 2.0) * scale) / scale
    return np.round(bins, 1)


def build_rupture_bin_index(df, step=0.1):
    """Build a lookup table of rupture indices and cumulative probabilities by grid cell."""
    hypo_lats = df['hypo_lat'].values
    hypo_lons = df['hypo_lon'].values
    mags = df['magnitude'].values
    rates = df['occurrence_rate_per_year'].values.astype(float)
    indices = df.index.values

    lat_bins = quantize_grid_bin(hypo_lats, step)
    lon_bins = quantize_grid_bin(hypo_lons, step)
    mag_bins = quantize_grid_bin(mags, step)

    bin_index = defaultdict(lambda: {'indices': [], 'rates': []})
    for idx, lat_bin, lon_bin, mag_bin, rate in zip(indices, lat_bins, lon_bins, mag_bins, rates):
        key = (float(lat_bin), float(lon_bin), float(mag_bin))
        bucket = bin_index[key]
        bucket['indices'].append(idx)
        bucket['rates'].append(rate)

    for bucket in bin_index.values():
        rates_arr = np.asarray(bucket['rates'], dtype=float)
        total_rate = rates_arr.sum()
        if total_rate > 0:
            bucket['cum_probs'] = np.cumsum(rates_arr / total_rate)
        else:
            bucket['cum_probs'] = np.linspace(1.0 / len(rates_arr), 1.0, len(rates_arr))
        bucket['indices'] = np.asarray(bucket['indices'], dtype=object)
        del bucket['rates']

    return dict(bin_index)


def sample_ruptures_rvs(sampled_grid_points, df, bin_index=None, step=0.1):
    # sampled_grid_points is (N, 3)
    if bin_index is None:
        bin_index = build_rupture_bin_index(df, step)

    sampled_indices = []
    for point in sampled_grid_points:
        lat, lon, mag = point
        key = tuple(map(float, quantize_grid_bin([lat, lon, mag], step)))
        bucket = bin_index.get(key)
        if bucket is None:
            continue

        if bucket['cum_probs'].size == 1:
            sampled_idx = bucket['indices'][0]
        else:
            rand = np.random.rand()
            pos = np.searchsorted(bucket['cum_probs'], rand, side='right')
            sampled_idx = bucket['indices'][min(pos, len(bucket['cum_probs']) - 1)]

        sampled_indices.append(sampled_idx)

    if not sampled_indices:
        out_cols = list(df.columns) + ['original_rupture_id']
        return pd.DataFrame(columns=out_cols)

    result = df.loc[sampled_indices].reset_index(drop=True)
    # Set 'original_rupture_id' to the actual rupture_id used by downstream
    # SQLite lookups. The parquet row index is NOT the rupture_id (the parquet
    # has a 'rupture_id' column whose values differ from the row index), so
    # using df.index here would cause SQLite lookups to return geometry/
    # hypocenters for unrelated ruptures.
    if 'rupture_id' in result.columns:
        result['original_rupture_id'] = result['rupture_id'].astype(int)
    else:
        result['original_rupture_id'] = np.asarray(sampled_indices, dtype=int)
    return result


def _is_mag_col(col):
    """Return True if a column name is a numeric magnitude (e.g. '5.00')."""
    try:
        float(col)
        return True
    except (TypeError, ValueError):
        return False


def remove_less_than_mmin(df, mmin=5.0):
    """
    Filters a DataFrame to keep only non-numeric structural columns 
    and magnitude columns that are greater than or equal to mmin.
    
    Parameters:
    df (pd.DataFrame): The input dataframe.
    mmin (float): The minimum magnitude threshold (e.g., 5.0).
    
    Returns:
    pd.DataFrame: A new dataframe with the filtered columns.
    """
    cols_to_keep = []
    
    for col in df.columns:
        try:
            # Check if the column name can be converted to a float (magnitude)
            mag_val = float(col)
            
            # Keep if the magnitude is >= our minimum threshold
            if mag_val >= (mmin-1e-6):
                cols_to_keep.append(col)
        except ValueError:
            # If it's a string like 'Latitude' or 'Index', always keep it
            cols_to_keep.append(col)
            
    # Return the dataframe with only the compiled list of columns
    return df[cols_to_keep]


def calculate_location_probability(df):
    """
    Assumes the DataFrame is already filtered to only include the 
    desired magnitude columns. Sums all numerical (magnitude) columns 
    for each row and creates a new column 'Probability_Sum'.
    
    Parameters:
    df (pd.DataFrame): The pre-filtered input dataframe.
    
    Returns:
    pd.DataFrame: The dataframe with the new 'Probability_Sum' column.
    """
    cols_to_sum = []
    
    # Identify the magnitude columns (headers that are numbers)
    for col in df.columns:
        try:
            float(col)
            cols_to_sum.append(col)
        except ValueError:
            # Skip structural columns like 'Latitude', 'Longitude', etc.
            continue
            
    # Add a new column that sums the values of the identified magnitude columns
    df['location_rate'] = df[cols_to_sum].sum(axis=1)

    df['location_probability'] = df['location_rate'] / df['location_rate'].sum()
    
    return df


def add_magprob(df):
    """
    Creates normalized probability columns for each magnitude range.
    For each magnitude column, divides its rate by the row's location_rate.
    
    Parameters:
    df (pd.DataFrame): The input dataframe with magnitude columns and location_rate.
    
    Returns:
    pd.DataFrame: The dataframe with new 'p' prefixed probability columns.
    """
    # Identify magnitude columns (numeric column names)
    for col in df.columns:
        try:
            float(col)  # Check if column name is numeric
            prob_col = f'p{col}'
            df[prob_col] = df[col] / df['location_rate'].replace(0, np.nan)
            df[prob_col] = df[prob_col].fillna(0)
        except ValueError:
            continue
    
    return df


def sample_lalo_rosenblatt(Z, df):
    """
    Samples Index_Lat and Index_Lon as a 2D distribution using the 
    Rosenblatt transformation and two standard normal samples.
    OPTIMIZED: Precomputes longitude conditional CDFs for each latitude.
    """
    num_samples = np.shape(Z)[0]
    sampled_lats = np.zeros(num_samples, dtype=float)
    sampled_lons = np.zeros(num_samples, dtype=float)
    
    # 1. Calculate the Marginal Distribution of Latitude
    lat_marginal = df.groupby('Latitude')['location_probability'].sum().reset_index()
    lat_probs = lat_marginal['location_probability'].values
    lat_probs = np.array(lat_probs, copy=True)
    lat_probs /= np.sum(lat_probs)
    lat_cdf = np.cumsum(lat_probs)
    lat_values = lat_marginal['Latitude'].values
    
    # 2. Precompute Longitude conditional distributions for each Latitude
    lon_lookup = {}
    lat_column = df['Latitude'].values
    lon_column = df['Longitude'].values
    prob_column = df['location_probability'].values
    
    for lat in lat_values:
        mask = lat_column == lat
        lon_values = lon_column[mask]
        lon_probs = prob_column[mask].astype(float)
        if lon_probs.sum() == 0:
            lon_probs = np.ones_like(lon_probs) / len(lon_probs)
        else:
            lon_probs = lon_probs / np.sum(lon_probs)
        lon_lookup[lat] = (lon_values, np.cumsum(lon_probs))

    Z1 = Z[:, 0]
    Z2 = Z[:, 1]
    U1 = norm.cdf(Z1)
    U2 = norm.cdf(Z2)
    
    for i in range(num_samples):
        lat_idx = np.searchsorted(lat_cdf, U1[i], side='right')
        lat_idx = min(lat_idx, len(lat_values) - 1)
        chosen_lat = lat_values[lat_idx]
        sampled_lats[i] = chosen_lat
        
        lon_values, lon_cdf = lon_lookup[chosen_lat]
        lon_idx = np.searchsorted(lon_cdf, U2[i], side='right')
        lon_idx = min(lon_idx, len(lon_values) - 1)
        sampled_lons[i] = lon_values[lon_idx]

    return pd.DataFrame({
        'Latitude': sampled_lats,
        'Longitude': sampled_lons,
    })


def sample_magnitude(Z, smpl_lalo, df):
    """
    Samples magnitudes for each sampled latitude and longitude using Rosenblatt-like transformation.
    OPTIMIZED: Uses numpy arrays and pre-computed lookup table for O(1) access.
    
    Parameters:
    smpl_lalo (pd.DataFrame): DataFrame with 'Latitude' and 'Longitude' columns from sampling.
    df (pd.DataFrame): Original DataFrame with location data and p columns (e.g., p5.00).
    Z (np.ndarray): Array of standard normal samples for magnitude (one per sample).
    
    Returns:
    pd.DataFrame: smpl_lalo with an additional 'Magnitude' column.
    """
    # Get magnitude column names and values
    mag_cols = [col for col in df.columns if col.startswith('p')]
    mag_values = np.array([float(col[1:]) for col in mag_cols])
    
    # Extract all data as numpy arrays (much faster than iterrows)
    lats_df = df['Latitude'].values
    lons_df = df['Longitude'].values
    probs_df = df[mag_cols].values.astype(float)  # Shape: (N, M) where M = number of magnitude bins
    
    # Build lookup dictionary: (lat, lon) -> probability array
    lookup = {}
    for idx in range(len(lats_df)):
        lookup[(lats_df[idx], lons_df[idx])] = probs_df[idx]
    
    # Sample magnitudes
    magnitudes = []
    U_mag = norm.cdf(Z)
    lats = smpl_lalo['Latitude'].values
    lons = smpl_lalo['Longitude'].values
    
    for i in range(len(lats)):
        key = (lats[i], lons[i])
        if key in lookup:
            probs = lookup[key]
            mag_cdf = np.cumsum(probs)
            mag_idx = np.searchsorted(mag_cdf, U_mag[i])
            sampled_mag = mag_values[min(mag_idx, len(mag_values) - 1)]
            magnitudes.append(sampled_mag)
        else:
            magnitudes.append(np.nan)
    
    smpl_lalo = smpl_lalo.copy()
    smpl_lalo['Magnitude'] = np.array(magnitudes)
    return smpl_lalo


def sample_sof(df, smpl):
    """
    Samples Style of Faulting (Strike-Slip, Reverse, Normal) for each earthquake.
    
    Parameters:
    df (pd.DataFrame): Original DataFrame with fracSS, fracR, fracN columns.
    smpl (pd.DataFrame): DataFrame with sampled earthquakes.
    
    Returns:
    pd.DataFrame: smpl with additional 'SOF' and 'Dip' columns.
    """
    sofs = []
    dips = []
    
    # Calculate average fractions from df
    avg_fracSS = df['fracSS'].mean()
    avg_fracR = df['fracR'].mean()
    avg_fracN = df['fracN'].mean()
    
    # Normalize to probabilities
    total = avg_fracSS + avg_fracR + avg_fracN
    prob_SS = avg_fracSS / total
    prob_R = avg_fracR / total
    prob_N = avg_fracN / total
    
    # Sample SOF for each earthquake
    for _ in range(len(smpl)):
        sof = np.random.choice(['SS', 'R', 'N'], p=[prob_SS, prob_R, prob_N])
        sofs.append(sof)
        
        # Assign dip based on SOF
        dip = 90 if sof == 'SS' else 50
        dips.append(dip)
    
    smpl = smpl.copy()
    smpl['SOF'] = sofs
    smpl['Dip'] = dips
    return smpl


def sample_geometry(smpl):
    strikes = []
    lengths = []
    upper_traces = []
    lower_traces = []
    wc_coeffs = {
        'SS': {'a': -2.57, 'b': 0.62, 'sd': 0.15},
        'R': {'a': -2.42, 'b': 0.58, 'sd': 0.16},
        'N': {'a': -1.88, 'b': 0.50, 'sd': 0.17}
    }

    for _, row in smpl.iterrows():
        strike = np.random.uniform(0, 360)
        strikes.append(strike)

        mag = row['Magnitude']
        sof = row['SOF']
        coeffs = wc_coeffs.get(sof, wc_coeffs['SS'])
        log_length = coeffs['a'] + coeffs['b'] * mag + np.random.normal(0, coeffs['sd'])
        length_km = 10 ** log_length
        lengths.append(length_km)

        lat, lon = row['Latitude'], row['Longitude']
        dip = row['Dip']

        half_length_km = length_km / 2
        half_length_deg = half_length_km / 111.0

        strike_rad = np.radians(strike)
        dip_rad = np.radians(dip)

        lat1_upper = lat + half_length_deg * np.cos(strike_rad)
        lon1_upper = lon + half_length_deg * np.sin(strike_rad)
        lat2_upper = lat - half_length_deg * np.cos(strike_rad)
        lon2_upper = lon - half_length_deg * np.sin(strike_rad)

        vertical_offset_km = length_km * np.sin(dip_rad)
        depth_lower = 5.0 + vertical_offset_km
        horizontal_offset_km = length_km * np.cos(dip_rad)
        horizontal_offset_deg = horizontal_offset_km / 111.0

        dip_direction_rad = strike_rad + np.pi / 2

        lat1_lower = lat1_upper + horizontal_offset_deg * np.cos(dip_direction_rad)
        lon1_lower = lon1_upper + horizontal_offset_deg * np.sin(dip_direction_rad)
        lat2_lower = lat2_upper + horizontal_offset_deg * np.cos(dip_direction_rad)
        lon2_lower = lon2_upper + horizontal_offset_deg * np.sin(dip_direction_rad)

        upper_traces.append(np.array([[lon1_upper, lat1_upper,  5.0],
                                      [lon2_upper, lat2_upper, 5.0]]))
        lower_traces.append(np.array([[lon1_lower, lat1_lower,  depth_lower],
                                      [lon2_lower,lat2_lower,  depth_lower]]))

    smpl = smpl.copy()
    smpl['Strike'] = strikes
    smpl['Length_km'] = lengths
    smpl['Upper_Trace'] = upper_traces
    smpl['Lower_Trace'] = lower_traces
    return smpl


def ucerf3_background_rvs(X, mmin=5.0, ratefile=None,
                          la_lim=None, lo_lim=None, mag_lim=None):
    """
    Sample background ruptures.

    la_lim / lo_lim : list or tuple of two floats, optional
        Latitude / longitude bounds for the hypocentral location. When set, only
        cells whose center falls inside the box are kept before sampling, so
        every returned sample has its hypocenter inside the box.

    mag_lim : list or tuple of two floats, optional
        Magnitude bounds [mag_min, mag_max]. When set, only magnitude columns
        within this range are kept before probability normalization, so every
        sampled magnitude lies in the range (subject to the 0.1 column-spacing
        resolution). Combined with mmin, the effective lower bound is
        max(mmin, mag_lim[0]).
    """
    df = background_rates()

    # Spatial filter on cell centers (Latitude, Longitude columns are bin centers)
    if la_lim is not None:
        la_min, la_max = sorted(la_lim)
        df = df[(df['Latitude'] >= la_min) & (df['Latitude'] <= la_max)]
    if lo_lim is not None:
        lo_min, lo_max = sorted(lo_lim)
        df = df[(df['Longitude'] >= lo_min) & (df['Longitude'] <= lo_max)]
    df = df.reset_index(drop=True)

    # If no samples requested, skip sampling and return an empty result with the
    # columns produced by sample_geometry / sample_sof.
    if len(X) == 0:
        return pd.DataFrame(columns=['Latitude', 'Longitude', 'Magnitude',
                                     'SOF', 'Dip', 'Strike', 'Length_km',
                                     'Upper_Trace', 'Lower_Trace'])

    if len(df) == 0:
        raise ValueError(
            "Background rate file has no cells within the specified la_lim/lo_lim."
        )

    df = remove_less_than_mmin(df, mmin=mmin)

    # Magnitude bound: drop magnitude columns outside mag_lim. Also drop columns
    # above mag_lim[1] if a max is supplied.
    if mag_lim is not None:
        m_min, m_max = sorted(mag_lim)
        keep_cols = []
        for col in df.columns:
            try:
                mv = float(col)
            except ValueError:
                keep_cols.append(col)
                continue
            if (mv >= m_min - 1e-6) and (mv <= m_max + 1e-6):
                keep_cols.append(col)
        df = df[keep_cols]
        # Ensure at least one magnitude column remains
        has_mag = any(_is_mag_col(c) for c in df.columns)
        if not has_mag:
            raise ValueError(
                "No background magnitude columns within the specified mag_lim."
            )

    df = calculate_location_probability(df)
    df = add_magprob(df)
    
    mag_cols = [col for col in df.columns if col not in ['Index', 'Index_Lat', 'Index_Lon', 'Latitude', 'Longitude', 'fracSS', 'fracR', 'fracN', 'location_rate',
       'location_probability'] and not col.startswith('p')]
    
    total_rate = df[mag_cols].sum().sum()
    #print(f"Total Rate for Mmin={mmin}: {total_rate}")

    df_loc = df[['Latitude', 'Longitude', 'location_probability']]
    
    smpl_lalo = sample_lalo_rosenblatt(X[:,:2], df=df_loc)
    smpl = sample_magnitude(X[:,2], smpl_lalo, df = df)
    smpl = sample_sof(df, smpl)
    smpl = sample_geometry(smpl)

    return smpl
