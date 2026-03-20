import numpy as np
import scienceplots
from mpl_toolkits.axes_grid1.inset_locator import (inset_axes, TransformedBbox, BboxPatch, BboxConnector)
from matplotlib.transforms import Bbox
import os
import matplotlib.pyplot as plt
# plt.style.use(['science','no-latex', 'grid'])
plt.style.use(['science','grid'])

params = {'axes.labelsize': 'xx-large', 'axes.titlesize':'xx-large','xtick.labelsize':'xx-large', 
          'ytick.labelsize':'xx-large', 'legend.fontsize': 'x-large','mathtext.fontset':'stix', 'font.family':'STIXGeneral'}
plt.rcParams.update(params)
from pathlib import Path
import pandas as pd
import xarray as xr
from dataclasses import dataclass
from datetime import datetime, timedelta
import glob
from scipy.optimize import curve_fit
from astropy.timeseries import LombScargle
from astropy.time import Time

def compute_rms(ds, variables, station_idx):
    """
    Compute RMS (Root Mean Square) of error estimates for each variable.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing variables and their corresponding *_error fields.
    variables : list of str
        List of variable names (e.g., ['north', 'east', 'up']).
    station_idx : int
        Index of the station to extract.

    Returns
    -------
    dict
        Dictionary mapping variable -> RMS error (in same units as data).
    """
    rms_results = {}
    
    for var in variables:
        error_var = f"{var}_error"
        
        # Extract error array
        error_data = ds[error_var].isel(station=station_idx).values
        
        # Exclude NaNs to avoid skewing RMS
        valid = ~np.isnan(error_data)
        rms = np.sqrt(np.mean(error_data[valid] ** 2)) if np.any(valid) else np.nan
        
        rms_results[var] = rms
    
    return rms_results

def clean_dataset_by_rms_inplace(ds, variables, station_idx, rms_values, threshold_factor=2):
    """
    Set values to NaN where *_error exceeds threshold (2× RMS) for a specific station.
    Time dimension is untouched. Works regardless of (time, station) or (station, time) layout.
    """
    for var in variables:
        error_var = f"{var}_error"

        # Get error data for this station
        error_data = ds[error_var].isel(station=station_idx).values
        threshold = threshold_factor * rms_values[var]
        bad_idx = np.abs(error_data) > threshold

        # Determine dimension order (safely handle (time, station) or (station, time))
        dims = ds[var].dims

        if dims == ('datetime', 'station'):
            ds[var].values[bad_idx, station_idx] = np.nan
            ds[error_var].values[bad_idx, station_idx] = np.nan
        elif dims == ('station', 'datetime'):
            ds[var].values[station_idx, bad_idx] = np.nan
            ds[error_var].values[station_idx, bad_idx] = np.nan
        else:
            raise ValueError(f"Unexpected variable dimensions for {var}: {dims}")


@dataclass
class TimeSeriesData:
    name: str
    data: pd.DataFrame

def load_csv_folder(folder: str, pattern: str = "*.csv") -> dict[str, TimeSeriesData]:
    """
    Load all CSV files into a dictionary of TimeSeriesData objects.
    Keys include both the full filename (stem) and the stem without '_clean'.
    """
    result = {}
    for filepath in glob.glob(str(Path(folder) / pattern)):
        stem = Path(filepath).stem  # e.g. "plpk_clean"
        short = stem.replace("_clean", "")  # e.g. "plpk"

        df = pd.read_csv(filepath, parse_dates=["Date"])
        ts = TimeSeriesData(name=stem, data=df)

        # Store under both keys
        result[stem] = ts
        result[short] = ts

    return result



def apply_samplingrate_adjustment(ts: TimeSeriesData, meta_csv: str) -> TimeSeriesData:
    """
    Adjusts values in a TimeSeriesData object according to samplingrate rules
    defined in a secondary metadata CSV (with start_date, end_date, samplingrate).
    """
    header=["start_date", "end_date", "samplingrate"]
    meta = pd.read_csv(meta_csv, names=header)
    meta['start_date'] = pd.to_datetime(meta['start_date'])
    meta['end_date'] = pd.to_datetime(meta['end_date'])


    df = ts.data.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    # Create an IntervalIndex from the metadata
    intervals = pd.IntervalIndex.from_arrays(meta["start_date"], meta["end_date"], closed="both")

    # Use interval mapping to find the matching samplingrate for each Date
    df["samplingrate"] = df["Date"].map(lambda d: meta.loc[intervals.contains(d), "samplingrate"].squeeze() 
                                        if any(intervals.contains(d)) else None)

    # Apply your transformation rules
    def adjust(value, rate):
        if rate == 50:
            return value * 2
        elif rate == 300:
            return value / 3
        else:
            return value

    df["AdjustedValue"] = df.apply(lambda r: adjust(r["Value"], r["samplingrate"]), axis=1)

    # Return a new TimeSeriesData object with updated data
    return TimeSeriesData(name=ts.name + "_adjusted", data=df)

# Function to convert decimal year to datetime
def decimal_year_to_datetime(decimal_year):
    year = int(decimal_year)
    fraction = decimal_year - year
    days_in_year = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
    dt = datetime(year, 1, 1) + timedelta(days=fraction * days_in_year)
    return dt

def compute_rms_NGL(ds, variables):
    """
    Compute RMS (Root Mean Square) of error estimates for each variable.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing variables and their corresponding *_error fields.
    variables : list of str
        List of variable names (e.g., ['north', 'east', 'up']).
    station_idx : int
        Index of the station to extract.
_error
    Returns
    -------
    dict
        Dictionary mapping variable -> RMS error (in same units as data).
    """
    rms_results = {}
    
    for var in variables:
        error_var = f"sigma_{var}"
        
        # Extract error array
        error_data = ds[error_var].values * 1000
        
        # Exclude NaNs to avoid skewing RMS
        valid = ~np.isnan(error_data)
        rms = np.sqrt(np.mean(error_data[valid] ** 2)) if np.any(valid) else np.nan
        
        rms_results[var] = rms
    
    return rms_results

def ecef_to_neu_first_point_old(X, Y, Z, lat0_deg, lon0_deg):
    X0, Y0, Z0 = X[0], Y[0], Z[0]
    dX = X - X0
    dY = Y - Y0
    dZ = Z - Z0
    
    phi = np.deg2rad(lat0_deg)
    lam = np.deg2rad(lon0_deg)
    
    R = np.array([
        [-np.sin(phi)*np.cos(lam), -np.sin(phi)*np.sin(lam),  np.cos(phi)],
        [-np.sin(lam),              np.cos(lam),               0        ],
        [ np.cos(phi)*np.cos(lam),  np.cos(phi)*np.sin(lam),  np.sin(phi)]
    ])
    
    NEU = R @ np.vstack([dX, dY, dZ])
    return NEU[0], NEU[1], NEU[2]


def ecef_to_neu_first_point(X, Y, Z, lat0_deg, lon0_deg):
    X0, Y0, Z0 = X[0], Y[0], Z[0]
    dX = X - X0
    dY = Y - Y0
    dZ = Z - Z0
    
    phi = np.deg2rad(lat0_deg)
    lam = np.deg2rad(lon0_deg)
    
    R = np.array([
        [-np.cos(lam)*np.sin(phi), -np.sin(lam)*np.sin(phi),  np.cos(phi)],
        [-np.sin(lam),              np.cos(lam),               0        ],
        [ np.cos(lam)*np.cos(phi),  np.cos(phi)*np.sin(lam),  np.sin(phi)]
    ])
    
    NEU = R @ np.vstack([dX, dY, dZ])
    return NEU[0], NEU[1], NEU[2]




def ecef_to_enu_first_point(X, Y, Z, lat0_deg, lon0_deg):
    X0, Y0, Z0 = X[0], Y[0], Z[0]
    dX = X - X0
    dY = Y - Y0
    dZ = Z - Z0
    
    phi = np.deg2rad(lat0_deg)
    lam = np.deg2rad(lon0_deg)
    
    R = np.array([
        [-np.sin(lam),              np.cos(lam),               0        ],
        [-np.cos(lam)*np.sin(phi), -np.sin(lam)*np.sin(phi),  np.cos(phi)],
        [ np.cos(lam)*np.cos(phi),  np.cos(phi)*np.sin(lam),  np.sin(phi)]
    ])
    
    ENU = R @ np.vstack([dX, dY, dZ])
    return ENU[1], ENU[0], ENU[2]




# Helper function to remove NaNs and make relative
def relative_data(arr):
    valid = ~np.isnan(arr)
    if not np.any(valid):
        return np.full_like(arr, np.nan)  # all NaN
    ref_value = arr[valid][0]
    return arr - ref_value


def ecef_to_latlon(X, Y, Z):
    """
    Convert ECEF Cartesian coordinates to geodetic latitude and longitude.
    Returns latitude [deg], longitude [deg], height [m].
    """
    

    # WGS84 constants
    a = 6378137.0          # Semi-major axis [m]
    f = 1 / 298.257223563  # Flattening
    e2 = 2*f - f**2        # Square of eccentricity

    
    lon = np.arctan2(Y, X)
    
    # Initial approximation of latitude
    p = np.sqrt(X**2 + Y**2)
    lat = np.arctan2(Z, p * (1 - e2))
    h_init = 0
    iter = 0
    # Iterative refinement
    while True:
        N = a / np.sqrt(1 - e2 * np.sin(lat)**2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(Z, p * (1 - e2 * N / (N + h)))
        
        sigma = abs(h_init - h)
        if sigma < 10e-8: 
            print(f"Number of iterations before convergence: {iter}")
            break 
        h_init = h
        iter+=1
    return np.degrees(lat), np.degrees(lon), h




def compute_rms_JPL(ds, var):
    """
    Compute RMS (Root Mean Square) of error estimates for each variable.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing variables and their corresponding *_error fields.
    variables : list of str
        List of variable names (e.g., ['north', 'east', 'up']).
    station_idx : int
        Index of the station to extract.
_error
    Returns
    -------
    dict
        Dictionary mapping variable -> RMS error (in same units as data).
    """
    rms_results = {}
    
    #for var in variables:
    error_var = f"sigma_{var}"
    
    # Extract error array
    error_data = ds[error_var].values * 1000
    
    # Exclude NaNs to avoid skewing RMS
    valid = ~np.isnan(error_data)
    rms = np.sqrt(np.mean(error_data[valid] ** 2)) if np.any(valid) else np.nan
    
    rms_results[var] = rms
    
    return rms_results


def get_station_name(idx): 
    file = Path("..", "data", "GNET_1.nc")
    ds = xr.open_dataset(file, engine="netcdf4")

    station_idx = idx
    station_name = (ds.station.values[station_idx]).upper()

    NGL_path = Path("..", "data", "NGL", f"{station_name}.txyz2")
    JPL_path = Path("..", "data", "JPL", f"{station_name}.series")

    JPL_NGL = False
    if os.path.exists(NGL_path) and os.path.exists(JPL_path):
        JPL_NGL = True

    return station_name, JPL_NGL


def get_station_names_list(): 
    file = Path("..", "data", "GNET_1.nc")

    # Load the NetCDF file
    ds = xr.open_dataset(file)
    names = ds.station

    return names 

def determine_if_NGL_JPL(station_name):
    NGL_path = Path("..", "data", "NGL", f"{station_name}.txyz2")
    JPL_path = Path("..", "data", "JPL", f"{station_name}.series")

    JPL_NGL = False
    if os.path.exists(NGL_path) and os.path.exists(JPL_path):
        JPL_NGL = True

    return JPL_NGL


def plot_mania(DTU_idx, NGL_station, JPL_station):

    file = Path("..", "data", "JPL", f"{JPL_station}.series")
    names = ["deca_year", "east", "north", "up", "sigma_east", "sigma_north", "sigma_up", "EN", "EU", "NU", "time_seconds", "Year", "MM", "DD", "HR", "MN", "SS"]
    JPL = pd.read_csv(file, delimiter="\s+", names=names)
    JPL['datetime'] = JPL['deca_year'].apply(decimal_year_to_datetime)
    datasets = load_csv_folder("../data/QC_all/")

    file = Path("..", "data", "GNET_1.nc")
    ds = xr.open_dataset(file, engine="netcdf4")

    station_idx = DTU_idx
    station_name = ds.station.values[station_idx]

    meta_path = f"../data/dates_delta_obs_fz/{str(station_name).lower()}.csv"
    meta = False
    if os.path.exists(meta_path): 
        meta = True
        QC = apply_samplingrate_adjustment(datasets[str(station_name).lower()], meta_path)
    else: 
        QC = datasets[str(station_name).lower()]


    variables = ["north", "east", "up"]

    letters = ['a', 'b', 'c', 'd']  # for 4 
    rms_values = compute_rms(ds, variables, station_idx)

    clean_dataset_by_rms_inplace(ds, variables, station_idx, rms_values, threshold_factor=2)

    rms_values = compute_rms(ds, variables, station_idx)


    file = Path("..", "data", "NGL", f"{NGL_station}.txyz2")
    names=["ID", "data", "deca_year", "X", "Y", "Z", "sigma_X", "sigma_Y", "sigma_Z", "XY", "YZ", "XZ", "AH"]
    NGL = pd.read_csv(file, names=names, delimiter=" ")

    # Create a new column
    NGL['datetime'] = NGL['deca_year'].apply(decimal_year_to_datetime)


    # Usage example for first point
    lat0, lon0, h0 = ecef_to_latlon(NGL["X"].values[0], 
                                    NGL["Y"].values[0], 
                                    NGL["Z"].values[0])

    print(f"Reference Latitude: {lat0:.6f}, Longitude: {lon0:.6f}, Height: {h0:.2f} m")

    # Assume first point is reference
    N_NGL, E_NGL, U_NGL = ecef_to_enu_first_point(NGL["X"].values,
                                    NGL["Y"].values,
                                    NGL["Z"].values,
                                    lat0, lon0)

    # N, E, U are now relative to first measurement


    # --- NGL Time Series Plot (Simplified & Clean) ---

    station_name = NGL.ID.unique()[0]  # single station name
    variables_NGL = ["X", "Y", "Z"]
    letters = ['a', 'b', 'c']

    # --- Compute RMS values ---
    rms_values_NGL = compute_rms_NGL(NGL, variables_NGL)

    # --- Determine valid time range (from DS) ---
    north_data = ds["north"].isel(station=station_idx).values
    valid_idx = ~np.isnan(north_data)
    start_time = ds.datetime.values[valid_idx][0]
    end_time = ds.datetime.values[valid_idx][-1]

    # --- Create figure ---
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # --- Helper: remove NaNs & make relative to first valid point ---
    def relative_data_NGL(arr):
        valid = ~np.isnan(arr)
        if not np.any(valid):
            return np.full_like(arr, np.nan)
        ref_value = arr[valid][0]
        return (arr - ref_value) * 1000  # to mm

    # --- Subplot 1: North ---
    var = "X"
    RMS = rms_values_NGL[var]
    data = relative_data_NGL(N_NGL)
    ax1 = axes[0]
    ax1.plot(NGL.datetime.values, data, label="NGL")
    ax1.set_ylabel("North [mm]")
    ax1.set_xlim(start_time, end_time)
    ax1.text(0.02, 0.9, f"({letters[0]})", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.text(0.02, 0.75, f"RMS NGL: {RMS:.2f} [mm]", transform=ax1.transAxes, fontsize=14, fontweight='bold')

    # --- Subplot 1: North ---
    var = "north"
    RMS = rms_values[var]
    raw = ds[var].isel(station=station_idx).values
    data = relative_data(raw)
    ax1 = axes[0]
    ax1.plot(ds.datetime.values, data, label="DTU")
    ax1.set_ylabel("North [mm]")
    ax1.set_xlim(start_time, end_time)
    ax1.text(0.02, 0.9, f"({letters[0]})", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.text(0.02, 0.65, f"RMS DTU: {RMS:.2f} [mm]", transform=ax1.transAxes, fontsize=14, fontweight='bold')
   

    # JPL
    var = "north"
    RMS_JPL = compute_rms_JPL(JPL, var)
    raw = JPL[var]
    data = relative_data_NGL(raw)
    ax1 = axes[0]
    ax1.plot(JPL.datetime.values, data, label="JPL")
    ax1.set_ylabel("North [mm]")
    ax1.set_xlim(start_time, end_time)
    ax1.text(0.02, 0.9, f"({letters[0]})", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.text(0.02, 0.55, f"RMS JPL: {RMS_JPL['north']:.2f} [mm]", transform=ax1.transAxes, fontsize=14, fontweight='bold')





    # --- Subplot 2: east ---
    var = "Y"
    RMS = rms_values_NGL[var]
    data = relative_data_NGL(E_NGL)
    ax1 = axes[1]
    ax1.plot(NGL.datetime.values, data, label="NGL")
    ax1.set_ylabel("East [mm]")
    ax1.set_xlim(start_time, end_time)
    ax1.text(0.02, 0.9, f"({letters[1]})", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.text(0.02, 0.75, f"RMS NGL: {RMS:.2f} [mm]", transform=ax1.transAxes, fontsize=14, fontweight='bold')

    # --- Subplot 2: East ---
    var = "east"
    RMS = rms_values[var]
    raw = ds[var].isel(station=station_idx).values
    data = relative_data(raw)
    ax1 = axes[1]
    ax1.plot(ds.datetime.values, data, label="DTU")
    ax1.set_ylabel("East [mm]")
    ax1.set_xlim(start_time, end_time)
    ax1.text(0.02, 0.9, f"({letters[1]})", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.text(0.02, 0.65, f"RMS DTU: {RMS:.2f} [mm]", transform=ax1.transAxes, fontsize=14, fontweight='bold')


    var = "east"
    RMS_JPL = compute_rms_JPL(JPL, var)
    raw = JPL[var]
    data = relative_data_NGL(raw)
    ax1.plot(JPL.datetime.values, data, label="JPL")
    ax1.set_xlim(start_time, end_time)
    ax1.text(0.02, 0.9, f"({letters[0]})", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.text(0.02, 0.55, f"RMS JPL: {RMS_JPL['east']:.2f} [mm]", transform=ax1.transAxes, fontsize=14, fontweight='bold')




    # --- Subplot 3: up ---
    var = "Z"
    RMS = rms_values_NGL[var]
    data = relative_data_NGL(U_NGL)
    ax1 = axes[2]
    ax1.plot(NGL.datetime.values, data, label="NGL")
    ax1.set_ylabel("Up [mm]")
    ax1.set_xlim(start_time, end_time)
    ax1.text(0.02, 0.9, f"({letters[2]})", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.text(0.02, 0.75, f"RMS NGL: {RMS:.2f} [mm]", transform=ax1.transAxes, fontsize=14, fontweight='bold')


    # --- Subplot 3: Up ---
    var = "up"
    RMS = rms_values[var]
    raw = ds[var].isel(station=station_idx).values
    data = relative_data(raw)
    ax1 = axes[2]
    ax1.plot(ds.datetime.values, data, label="DTU")
    ax1.set_ylabel("Up [mm]")
    ax1.set_xlim(start_time, end_time)
    ax1.text(0.02, 0.9, f"({letters[2]})", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.text(0.02, 0.65, f"RMS DTU: {RMS:.2f} [mm]", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.legend()

    var = "up"
    RMS_JPL = compute_rms_JPL(JPL, var)
    raw = JPL[var]
    data = relative_data_NGL(raw)

    ax1.plot(JPL.datetime.values, data, label="JPL")
    ax1.set_ylabel("Up [mm]")
    ax1.set_xlim(start_time, end_time)
    ax1.text(0.02, 0.9, f"({letters[0]})", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.text(0.02, 0.55, f"RMS JPL: {RMS_JPL['up']:.2f} [mm]", transform=ax1.transAxes, fontsize=14, fontweight='bold')
    ax1.legend()
    # --- Global title and layout ---
    fig.suptitle(f"Time Series (NEU) for Station {station_name} (DTU vs. NGL vs. JPL)", fontsize=26)
    fig.tight_layout()
  #  plt.show()


def fit_eq4_model_with_error(t_days, y, error, T1=365.25, T2=365.25):
    """
    Fit simplified Eq. (4) model from Buchta et al. (no jump terms).
    Model: y = a0 + a1*t + A1*sin(2πt/T1) + B1*cos(2πt/T1)
                  + A2*sin(2πt/T2) + B2*cos(2πt/T2) + error
    
    Parameters
    ----------
    t_days : array-like
        Time in days (float) relative to some reference epoch.
    y : array-like
        Observed coordinate values (e.g. north/east/up) in mm.
    T1 : float, default=365.25
        Period for annual term (days).
    T2 : float, default=365.25/2
        Period for semiannual term (days).

    Returns
    -------
    fitted : ndarray
        Fitted model values (same shape as y).analyze_station_all_components
    coeffs : ndarray
        Model coefficients [a0, a1, A1, B1, A2, B2].
    """

    # Build design matrix
    omega1 = 2 * np.pi / T1
    omega2 = 4 * np.pi / T2
    G = np.vstack([
        np.ones_like(t_days),
        t_days,
        np.sin(omega1 * t_days),
        np.cos(omega1 * t_days),
        np.sin(omega2 * t_days),
        np.cos(omega2 * t_days),
    ]).T

#    G = np.vstack([
#        np.ones_like(t_days),
#        t_days
#        ]).T
    

    W = np.diag(1/error)

    Gp = W @ G
    dp = W @ y

    m_hat, residuals, rank, s = np.linalg.lstsq(Gp, dp, rcond=None)

    A = Gp.T @ Gp
    Cm = np.linalg.inv(A)
    std_m = np.sqrt(np.diag(Cm))

    fitted = G @ m_hat
    coeffs = m_hat
    return fitted, coeffs



def analyze_station_all_components(ds, station_idx):
    """
    Produces a 3x3 figure:
        Rows:   North, East, Up
        Cols:   Time series, Residuals, PSD
    """

    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import matplotlib.gridspec as gridspec

    station_name = ds.station.values[station_idx]
    time_all = ds.datetime.values

    components = ["north", "east", "up"]

    fig = plt.figure(figsize=(22, 14))
    gs = gridspec.GridSpec(3, 3, wspace=0.25, hspace=0.3)

    for row, comp in enumerate(components):

        # ============================
        # 1️⃣ Data extraction
        # ============================
        values = ds[comp].isel(station=station_idx).values
        errors = ds[f"{comp}_error"].isel(station=station_idx).values

        valid = ~np.isnan(errors) & ~np.isnan(time_all)
        time_valid  = time_all[valid]
        values_valid = values[valid]
        errors_valid = errors[valid]

        # Time -> MJD
        mjd = Time(time_valid).mjd
        t_rel = mjd - mjd[0]

        # ============================
        # 2️⃣ Seasonal model
        # ============================
        fitted, coeffs = fit_eq4_model_with_error(t_rel, values_valid, errors_valid)
        residuals = values_valid - fitted

        # ============================
        # 3️⃣ Lomb–Scargle
        # ============================
        min_freq = 1 / (100 * 365.25)
        max_freq = 0.5

        freq, power = LombScargle(mjd, residuals).autopower(
            minimum_frequency=min_freq,
            maximum_frequency=max_freq,
            samples_per_peak=1
        )

        # ============================
        # 4️⃣ PSD slope fit (log–log)
        # ============================
        log_f = np.log10(freq[1:])
        log_P = np.log10(power[1:])
        popt, _ = curve_fit(lambda f, logP0, k: logP0 + k*f, log_f, log_P)
        logP0, k = popt
        P0 = 10**logP0

        # =====================================================================
        # ROW plotting
        # =====================================================================

        comp_name = comp.capitalize()

        # ---------------------------------------------------------
        # Column 1: Time series + seasonal fit
        # ---------------------------------------------------------
        ax1 = plt.subplot(gs[row, 0])
        ax1.plot(mjd, values_valid, marker='o', linestyle='-', label="Data")
        ax1.plot(mjd, fitted, linewidth=2, linestyle='--', label="Seasonal model")
        ax1.set_title(f"{comp_name} Time Series", fontsize=13)
        ax1.set_ylabel("Displacement [mm]")
        if row == 0:
            ax1.text(0.02, 1.1, f"Station: {station_name}", transform=ax1.transAxes,
                     fontsize=15, fontweight='bold')
        ax1.legend()

        # ---------------------------------------------------------
        # Column 2: Residuals
        # ---------------------------------------------------------
        ax2 = plt.subplot(gs[row, 1])
        ax2.plot(mjd, residuals, marker='o', linestyle='-', color='red',
                 label=f"RMS = {np.nanstd(residuals):.3f} mm")
        ax2.axhline(0, color='black', linewidth=1)
        ax2.set_title(f"{comp_name} Residuals", fontsize=13)
        ax2.set_ylabel("Residual [mm]")
        ax2.legend()

        # ---------------------------------------------------------
        # Column 3: PSD with fits
        # ---------------------------------------------------------
        ax3 = plt.subplot(gs[row, 2])
        ax3.loglog(freq, power, label="Lomb–Scargle PSD")

        ax3.loglog(freq, P0 * freq**k, linewidth=2,
                   label=f"Fit: $P(f)={P0:.1e} f^{{{k:.2f}}}$")
        ax3.loglog(freq, P0 * freq**0, label="White (k=0)")
        ax3.loglog(freq, P0 * freq**(-1), label="Flicker (k=-1)")

        ax3.set_title(f"{comp_name} PSD", fontsize=13)
        ax3.set_xlabel("Frequency [1/day]")
        ax3.set_ylabel("Power (dB)")

        # Format y-axis to dB
        ax3.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda v, pos: f"{10*np.log10(v):.0f} dB")
        )

        ax3.legend()

    plt.suptitle(f"GNSS Station Analysis ({station_name})", fontsize=18, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])




def import_and_convert_NGL(NGL_station, lat0_DTU, lon0_DTU):

    file = Path("..", "data", "NGL", f"{NGL_station}.txyz2")
    names=["ID", "data", "deca_year", "X", "Y", "Z", "sigma_X", "sigma_Y", "sigma_Z", "XY", "YZ", "XZ", "AH"]
    NGL = pd.read_csv(file, names=names, delimiter=" ")

    # Create a new column
    NGL['datetime'] = NGL['deca_year'].apply(decimal_year_to_datetime)


    # Usage example for first point
    lat0, lon0, h0 = ecef_to_latlon(NGL["X"].values[0], 
                                    NGL["Y"].values[0], 
                                    NGL["Z"].values[0])

    print(f"Reference Latitude: {lat0:.6f}, Longitude: {lon0:.6f}, Height: {h0:.2f} m")

    # Assume first point is reference
    NGL["north"], NGL["east"], NGL["up"] = ecef_to_enu_first_point(NGL["X"].values*1000,
                                    NGL["Y"].values*1000,
                                    NGL["Z"].values*1000,
                                    lat0_DTU, lon0_DTU)
    return NGL

def import_and_reduce_JPL(JPL_station):
    file = Path("..", "data", "JPL", f"{JPL_station}.series")
    names = ["deca_year", "east", "north", "up", "sigma_east", "sigma_north", "sigma_up", "EN", "EU", "NU", "time_seconds", "Year", "MM", "DD", "HR", "MN", "SS"]
    JPL = pd.read_csv(file, delimiter="\s+", names=names)
    JPL['datetime'] = JPL['deca_year'].apply(decimal_year_to_datetime)

    return JPL



def compute_forward_DTU_res(m_DTU, time_datetime, values):
    T1=365.25
    T2=365.25
    
    valid = ~np.isnan(values) & ~np.isnan(time_datetime)
    time_valid  = time_datetime[valid]

    # Time -> MJD
    mjd = Time(time_valid).mjd
    t_days = mjd - mjd[0]

    # Build design matrix
    omega1 = 2 * np.pi / T1
    omega2 = 4 * np.pi / T2
    G = np.vstack([
        np.ones_like(t_days),
        t_days,
        np.sin(omega1 * t_days),
        np.cos(omega1 * t_days),
        np.sin(omega2 * t_days),
        np.cos(omega2 * t_days),
    ]).T


#    G = np.vstack([
#        np.ones_like(t_days),
#        t_days
#        ]).T
    

    fitted = G @ m_DTU
    residual = values - fitted

    return residual, mjd


def remove_sinusoid(mjd, residuals, freq=1/365.25):
    """
    Fit and remove a sinusoidal signal from GNSS residuals.

    Parameters
    ----------
    mjd : array
        Time in Modified Julian Date.
    residuals : array
        Residual time series (e.g., ENU component).
    freq : float
        Frequency in cycles/day (default = annual = 1/365.25).

    Returns
    -------
    fitted_signal : array
        The sinusoidal model evaluated at mjd.
    cleaned_residuals : array
        residuals - fitted_signal.
    params : dict
        {A: amplitude, phase: rad, offset, freq}
    """

    # Center time to reduce correlation between parameters
    t = mjd - mjd.mean()

    # Sinusoidal model
    def sinusoid(t, A, phase, offset):
        return A * np.sin(2 * np.pi * freq * t + phase) + offset

    # Initial guess
    A0 = np.std(residuals)
    phase0 = 0
    offset0 = np.mean(residuals)

    popt, _ = curve_fit(sinusoid, t, residuals, p0=[A0, phase0, offset0])
    A, phase, offset = popt

    fitted_signal = sinusoid(t, A, phase, offset)
    cleaned = residuals - fitted_signal

    params = dict(amplitude=A, phase=phase, offset=offset, frequency=freq)

    return fitted_signal, cleaned, params



def calc_LSP(mjd, residuals):
    # ============================
    # 3️⃣ Lomb–Scargle
    # ============================
    min_freq = 1 / (100 * 365.25)
    max_freq = 0.5

    freq, power = LombScargle(mjd, residuals).autopower(
        minimum_frequency=min_freq,
        maximum_frequency=max_freq,
        samples_per_peak=5
    )

    # ============================
    # 4️⃣ PSD slope fit (log–log)sss
    # ============================
    log_f = np.log10(freq[1:])
    log_P = np.log10(power[1:])
    popt, _ = curve_fit(lambda f, logP0, k: logP0 + k*f, log_f, log_P)
    logP0, k = popt
    P0 = 10**logP0

    return freq, power, k, P0



def calc_LSP_old(mjd, residuals):

    # 1) Lomb–Scargle
    min_freq = 1 / (100 * 365.25)
    max_freq = 0.5

    freq, power = LombScargle(mjd, residuals).autopower(
        minimum_frequency=min_freq,
        maximum_frequency=max_freq,
        samples_per_peak=5
    )

    # 2) Select region for slope fitting
    # Avoid:
    #   - annual peak (1 cycle/year ≈ 0.00274 day^-1)
    #   - harmonics
    #   - high-frequency white noise region
    
    f = freq
    P = power

    # Example mask (adjust as needed)
    mask = (
        (f > min_freq * 3) &    # avoid very lowest bin
        (f < 0.05)            # avoid white-noise region
    )

    # Remove 1/year ± 10%
    f_annual = 1 / 365.25
    harm_mask = np.abs(f - f_annual) < 0.1 * f_annual
    mask &= ~harm_mask

    f_fit = f[mask]
    P_fit = P[mask]

    # Must check enough points
    if len(f_fit) < 10:
        return freq, power, np.nan, np.nan

    # 3) Fit slope in log–log space
    log_f = np.log10(f_fit)
    log_P = np.log10(P_fit)

    popt, _ = curve_fit(lambda f, logP0, k: logP0 + k*f, log_f, log_P)
    logP0, k = popt
    P0 = 10**logP0

    return freq, power, k, P0

def analyze_station_all_components_NGL(ds, station_idx, NGL_station):
    """
    Produces a 3x3 figure:
        Rows:   North, East, Up
        Cols:   Time series, Residuals, PSD
    """

    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import matplotlib.gridspec as gridspec

    station_name = ds.station.values[station_idx]
    time_all = ds.datetime.values

    NGL = import_and_convert_NGL(NGL_station, 
                                    ds["lat"].isel(station=station_idx).values, 
                                    ds["lon"].isel(station=station_idx).values)

    components = ["north", "east", "up"]

    fig = plt.figure(figsize=(22, 14))
    gs = gridspec.GridSpec(3, 3, wspace=0.25, hspace=0.3)
    for row, comp in enumerate(components):

        # ============================
        # 1️⃣ Data extraction
        # ============================
        values = ds[comp].isel(station=station_idx).values
        errors = ds[f"{comp}_error"].isel(station=station_idx).values

        valid = ~np.isnan(errors) & ~np.isnan(time_all)
        time_valid  = time_all[valid]
        values_valid = values[valid]
        values_valid = values_valid - values_valid[0]
        errors_valid = errors[valid]

        # Time -> MJD
        mjd = Time(time_valid).mjd
        t_rel = mjd - mjd[0]

        # ============================
        # 2️⃣ Seasonal model
        # ============================
        fitted, coeffs = fit_eq4_model_with_error(t_rel, values_valid, errors_valid)

        # Use modelparameters to create residuals for NGL data
        values_NGL = NGL[comp]
        time_datetime_NGL = NGL.datetime.values
        valid_NGL = ~np.isnan(values_NGL) & ~np.isnan(time_datetime_NGL)
        time_datetime_NGL_valid = time_datetime_NGL[valid_NGL]
        values_NGL_valid = values_NGL[valid_NGL]

        residual_NGL, mjd_NGL = compute_forward_DTU_res(coeffs, time_datetime_NGL_valid, values_NGL_valid)
        
        _, residual_NGL, _ = remove_sinusoid(mjd_NGL, residual_NGL)



        freq_NGL, power_NGL, k_NGL, P0_NGL = calc_LSP(mjd_NGL, residual_NGL)



        residuals = values_valid - fitted

    #    # ===================values_JPL=========
    #    # 3️⃣ Lomb–Scargle
    #    # ============================
    #    min_freq = 1 /(1 * 365.25)
    #    max_freq = 0.5

    #    freq, power = LombScargle(mjd, residuals).autopower(
    #        minimum_frequency=min_freq,
    #        maximum_frequency=max_freq,
    #        samples_per_peak=1
    #    )

   #     # ============================
   #     # 4️⃣ PSD slope fit (log–log)
   #     # ============================
   #     log_f = np.log10(freq[1:])
   #     log_P = np.log10(power[1:])
   #     popt, _ = curve_fit(lambda f, logP0, k: logP0 + k*f, log_f, log_P)
   #     logP0, k = popt
   #     P0 = 10**logP0

        freq, power, k, P0 = calc_LSP(mjd, residuals)

        # =====================================================================
        # ROW plotting
        # =====================================================================

        comp_name = comp.capitalize()

        # ---------------------------------------------------------
        # Column 1: Time series + seasonal fit
        # ---------------------------------------------------------
        ax1 = plt.subplot(gs[row, 0])
        ax1.plot(mjd, values_valid, marker='o', linestyle='-', label="Data")
        ax1.plot(mjd_NGL, values_NGL_valid, marker='o', linestyle='-', label="Data NGL")
        ax1.plot(mjd, fitted, linewidth=2, linestyle='--', label="Seasonal model")
        ax1.set_title(f"{comp_name} Time Series", fontsize=13)
        ax1.set_ylabel("Displacement [mm]")
        if row == 0:
            ax1.text(0.02, 1.1, f"Station: {station_name}", transform=ax1.transAxes,
                     fontsize=15, fontweight='bold')
        ax1.legend()

        # ---------------------------------------------------------
        # Column 2: Residuals
        # ---------------------------------------------------------
        ax2 = plt.subplot(gs[row, 1])
        ax2.plot(mjd, residuals, marker='o', linestyle='-', color='red',
                 label=f"RMS = {np.nanstd(residuals):.3f} mm")
        ax2.plot(mjd_NGL, residual_NGL, marker='o', linestyle='-', color='green',
                 label=f"NGL")
        ax2.axhline(0, color='black', linewidth=1)
        ax2.set_title(f"{comp_name} Residuals", fontsize=13)
        ax2.set_ylabel("Residual [mm]")
        ax2.legend()

        # ---------------------------------------------------------
        # Column 3: PSD with fits
        # ---------------------------------------------------------
        ax3 = plt.subplot(gs[row, 2])
        ax3.loglog(freq, power, label="Lomb–Scargle PSD")
        ax3.loglog(freq, P0 * freq**k, linewidth=2,
                   label=f"Fit: $P(f)={P0:.1e} f^{{{k:.2f}}}$", zorder=10)
        
        ax3.loglog(freq_NGL, power_NGL, label="Lomb–Scargle PSD (NGL)")
        ax3.loglog(freq_NGL, P0_NGL * freq_NGL**k_NGL, linewidth=2,
                   label=f"Fit (NGL): $P(f)={P0_NGL:.1e} f^{{{k_NGL:.2f}}}$", zorder=10)
        
        ax3.loglog(freq, P0 * freq**0, label="White (k=0)")
        ax3.loglog(freq, P0 * freq**(-1), label="Flicker (k=-1)")

        ax3.set_title(f"{comp_name} PSD", fontsize=13)
        ax3.set_xlabel("Frequency [1/day]")
        ax3.set_ylabel("Power (dB)")

        # Format y-axis to dB
        ax3.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda v, pos: f"{10*np.log10(v):.0f} dB")
        )

        ax3.legend()

    plt.suptitle(f"GNSS Station Analysis ({station_name})", fontsize=18, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])


def calc_offset_DTU_JPL(datetime_DTU, comp_DTU, datetime_JPL, comp_JPL): 
        # Build design matrix
    mjd_DTU = Time(datetime_DTU).mjd
    t_days_DTU = mjd_DTU - mjd_DTU[0]

    G_DTU = np.vstack([
        np.ones_like(t_days_DTU),
        t_days_DTU
        ]).T
    
    m_hat, residuals, rank, s = np.linalg.lstsq(G_DTU, comp_DTU, rcond=None)
    start_DTU = m_hat[0]
    print(m_hat)

    mjd_JPL = Time(datetime_JPL).mjd 
    #t_days_JPL = mjd_JPL - mjd_JPL[0]

    G_JPL_start = np.vstack([1, mjd_DTU[0] - mjd_JPL[0]]).T
    offset = G_JPL_start @ m_hat
    print(offset)

   # G_JPL = np.vstack([
   #     np.ones_like(t_days_JPL),
   #     t_days_JPL
   #     ]).T

    #m_hat, residuals, rank, s = np.linalg.lstsq(G_JPL, comp_JPL, rcond=None)

    #start_JPL = m_hat[0]

    #offset = start_DTU - start_JPL

    offset_JPL = comp_JPL - offset
    return offset_JPL


def analyze_station_all_components_NGL_JPL(ds, station_idx, NGL_station, JPL_station):
    """
    Produces a 3x3 figure:
        Rows:   North, East, Up
        Cols:   Time series, Residuals, PSD
    """

    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
    import matplotlib.gridspec as gridspec

    station_name = ds.station.values[station_idx]
    time_all = ds.datetime.values

    NGL = import_and_convert_NGL(NGL_station, 
                                    ds["lat"].isel(station=station_idx).values, 
                                    ds["lon"].isel(station=station_idx).values)


    station_name, JPL_NGL = get_station_name(idx)
    if JPL_NGL:
        JPL = import_and_reduce_JPL(JPL_station)

    components = ["north", "east", "up"]

    fig = plt.figure(figsize=(22, 14))
    gs = gridspec.GridSpec(3, 3, wspace=0.25, hspace=0.3)
    for row, comp in enumerate(components):

        # ============================
        # 1️⃣ Data extraction
        # ============================
        values = ds[comp].isel(station=station_idx).values
        errors = ds[f"{comp}_error"].isel(station=station_idx).values

        valid = ~np.isnan(errors) & ~np.isnan(time_all)
        time_valid  = time_all[valid]
        values_valid = values[valid]
        values_valid = values_valid - values_valid[0]
        errors_valid = errors[valid]

        # Time -> MJD
        mjd = Time(time_valid).mjd
        t_rel = mjd - mjd[0]

        # ============================
        # 2️⃣ Seasonal model
        # ============================
        fitted, coeffs = fit_eq4_model_with_error(t_rel, values_valid, errors_valid)

        # Use modelparameters to create residuals for NGL data
        values_NGL = NGL[comp]
        time_datetime_NGL = NGL.datetime.values
        valid_NGL = ~np.isnan(values_NGL) & ~np.isnan(time_datetime_NGL)
        time_datetime_NGL_valid = time_datetime_NGL[valid_NGL]
        values_NGL_valid = values_NGL[valid_NGL] - (values_NGL[valid_NGL])[0]

        residual_NGL, mjd_NGL = compute_forward_DTU_res(coeffs, time_datetime_NGL_valid, values_NGL_valid)
        
        _, residual_NGL, _ = remove_sinusoid(mjd_NGL, residual_NGL)

        # Compute the LSP for NGL 
        freq_NGL, power_NGL, k_NGL, P0_NGL = calc_LSP(mjd_NGL, residual_NGL)

        if JPL_NGL:
            # Use modelparameters to create residuals for JPL data
            values_JPL = JPL[comp]*1000   #conversion to mm
            time_datetime_JPL = JPL.datetime.values
            valid_JPL = ~np.isnan(values_JPL) & ~np.isnan(time_datetime_JPL)
            time_datetime_JPL_valid = time_datetime_JPL[valid_JPL]
            values_JPL_valid = values_JPL[valid_JPL] - (values_JPL[valid_JPL])[0]

            values_JPL_valid_offset = calc_offset_DTU_JPL(time_valid, values_valid, time_datetime_JPL_valid, values_JPL_valid)

            residual_JPL, mjd_JPL = compute_forward_DTU_res(coeffs, time_datetime_JPL_valid, values_JPL_valid)
            _, residual_JPL, _ = remove_sinusoid(mjd_JPL, residual_JPL)
            # Compute the LSP for NGL 
            freq_JPL, power_JPL, k_JPL, P0_JPL = calc_LSP(mjd_JPL, residual_JPL)






        residuals = values_valid - fitted

    #    # ============================
    #    # 3️⃣ Lomb–Scargle
    #    # ============================
        freq, power, k, P0 = calc_LSP(mjd, residuals)

        # =====================================================================
        # ROW plotting
        # =====================================================================

        comp_name = comp.capitalize()

        # ---------------------------------------------------------
        # Column 1: Time series + seasonal fit
        # ---------------------------------------------------------
        ax1 = plt.subplot(gs[row, 0])
        ax1.plot(mjd, values_valid, marker='o', linestyle='-', label="Data DTU")
        ax1.plot(mjd_NGL, values_NGL_valid, marker='o', linestyle='-', label="Data NGL")
        if JPL_NGL:
            ax1.plot(mjd_JPL, values_JPL_valid_offset, marker='o', linestyle='-', label="Data JPL")
        ax1.plot(mjd, fitted, linewidth=2, linestyle='--', label="Seasonal model")
        ax1.set_title(f"{comp_name} Time Series", fontsize=13)
        ax1.set_ylabel("Displacement [mm]")
        if row == 0:
            ax1.text(0.02, 1.1, f"Station: {station_name}", transform=ax1.transAxes,
                     fontsize=15, fontweight='bold')
        ax1.legend()

        # ---------------------------------------------------------
        # Column 2: Residuals
        # ---------------------------------------------------------
        ax2 = plt.subplot(gs[row, 1])
        ax2.plot(mjd, residuals, marker='o', linestyle='-', color='red',
                 label=f"DTU RMS = {np.nanstd(residuals):.3f} mm")
        ax2.plot(mjd_NGL, residual_NGL, marker='o', linestyle='-', color='green',
                 label=f"NGL")
        if JPL_NGL:
            ax2.plot(mjd_JPL, residual_JPL, marker='o', linestyle='-', color='orange',
                    label=f"JPL")
        ax2.axhline(0, color='black', linewidth=1)
        ax2.set_title(f"{comp_name} Residuals", fontsize=13)
        ax2.set_ylabel("Residual [mm]")
        ax2.legend()

        # ---------------------------------------------------------
        # Column 3: PSD with fits
        # ---------------------------------------------------------
        ax3 = plt.subplot(gs[row, 2])
        ax3.loglog(freq, power, label="Lomb–Scargle PSD (DTU)")
        ax3.loglog(freq, P0 * freq**k, linewidth=2,
                   label=f"Fit: $P(f)={P0:.1e} f^{{{k:.2f}}}$", zorder=10)
        
        ax3.loglog(freq_NGL, power_NGL, label="Lomb–Scargle PSD (NGL)")
        ax3.loglog(freq_NGL, P0_NGL * freq_NGL**k_NGL, linewidth=2,
                   label=f"Fit (NGL): $P(f)={P0_NGL:.1e} f^{{{k_NGL:.2f}}}$", zorder=10)
        
        if JPL_NGL:
            ax3.loglog(freq_JPL, power_JPL, label="Lomb–Scargle PSD (JPL)")
            ax3.loglog(freq_JPL, P0_JPL * freq_JPL**k_JPL, linewidth=2,
                    label=f"Fit (JPL): $P(f)={P0_JPL:.1e} f^{{{k_JPL:.2f}}}$", zorder=10)
        
        ax3.loglog(freq, P0 * freq**0, label="White (k=0)")
        ax3.loglog(freq, P0 * freq**(-1), label="Flicker (k=-1)")

        ax3.set_title(f"{comp_name} PSD", fontsize=13)
        ax3.set_xlabel("Frequency [1/day]")
        ax3.set_ylabel("Power (dB)")

        # Format y-axis to dB
        ax3.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda v, pos: f"{10*np.log10(v):.0f} dB")
        )

        ax3.legend()

    plt.suptitle(f"GNSS Station Analysis ({station_name})", fontsize=18, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])



if __name__ == "__main__":

    names = get_station_names_list()

  #  for var in enumerate(np.array(names)):
  #      station_idx, station_name = var
  #      JPL_NGL = determine_if_NGL_JPL(station_name)
  #      if JPL_NGL: 
  #          plot_mania(station_idx, station_name, station_name)

    idx = 30
    station_name, JPL_NGL = get_station_name(idx)
    if JPL_NGL:
        plot_mania(idx, station_name, station_name)


    
    file = Path("..", "data", "GNET_1.nc")  
    ds = xr.open_dataset(file, engine="netcdf4")
    
    #analyze_station_all_components(ds, idx)

   # analyze_station_all_components_NGL(ds, idx, station_name)
    analyze_station_all_components_NGL_JPL(ds, idx, station_name, station_name)
    #plot_shit(29, "LBIB", "LBIB")
    #plot_shit(45, "SCBY", "SCBY")
    #plot_shit(32, "MARG", "MARG")
    #plot_shit(35, "NNVN")
    plt.show()
