import numpy as np
import scienceplots
from mpl_toolkits.axes_grid1.inset_locator import (inset_axes, TransformedBbox, BboxPatch, BboxConnector)
from matplotlib.transforms import Bbox
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
# plt.style.use(['science','no-latex', 'grid'])
plt.style.use(['science','grid'])

params = {'axes.labelsize': 'xx-large', 'axes.titlesize':'xx-large','xtick.labelsize':'xx-large', 
          'ytick.labelsize':'xx-large', 'legend.fontsize': 'xx-large','mathtext.fontset':'stix', 'font.family':'STIXGeneral'}
plt.rcParams.update(params)
from pathlib import Path
import pandas as pd
import xarray as xr


file = Path("..", "data", "GNET_1.nc")
ds = xr.open_dataset(file, engine="netcdf4")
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


import os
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

# Function to convert decimal year to datetime
def decimal_year_to_datetime(decimal_year):
    year = int(decimal_year)
    fraction = decimal_year - year
    days_in_year = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
    dt = datetime(year, 1, 1) + timedelta(days=fraction * days_in_year)
    return dt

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

def import_and_reduce_JPL(JPL_station):
    file = Path("..", "data", "JPL", f"{JPL_station}.series")
    names = ["deca_year", "east", "north", "up", "sigma_east", "sigma_north", "sigma_up", "EN", "EU", "NU", "time_seconds", "Year", "MM", "DD", "HR", "MN", "SS"]
    JPL = pd.read_csv(file, delimiter="\s+", names=names)
    JPL['datetime'] = JPL['deca_year'].apply(decimal_year_to_datetime)

    return JPL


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


def fit_eq4_model(t_days, y, T1=365.25, T2=365.25):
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
    


    Gp =  G
    dp =  y

    m_hat, residuals, rank, s = np.linalg.lstsq(Gp, dp, rcond=None)

    A = Gp.T @ Gp
    Cm = np.linalg.inv(A)
    std_m = np.sqrt(np.diag(Cm))

    fitted = G @ m_hat
    coeffs = m_hat
    return fitted, coeffs

# ------------------------------ Danjals implementation --------------------------
import scipy.optimize as optim
def func_detrend_seasonal(x, A1, P1, A2, P2, a, b):
    """
    detrend function with seasonal and semi seasonal. To be used together with scipy optim
    optim.curve_fit(detrend, xdata=x, ydata=yn)
    """
    return (
        A1 * np.cos(x * 1 * np.pi * 2 + P1)
        + A2 * np.cos(x * 2 * np.pi * 2 + P2)
        + a * x
        + b
    )

def detrend_linear_seasonal(t, y):
    mask = ~np.isnan(y)
    popt_u, pcov_u = optim.curve_fit(
        func_detrend_seasonal, xdata=t[mask], ydata=y[mask]
        )
    
    fit = func_detrend_seasonal(t, *popt_u)
    return fit, popt_u
# -----------------------------------------------------------------------------------------

from astropy.time import Time


def analyze_station_components_NGL_JPL(ds, station_idx):
    """
    Fit Eq.4 model for DTU, NGL, and JPL for one station.
    Skips station if NGL or JPL files are missing.
    Returns: dict of coeffs[0] per component or None if missing.
    """

    import os
    import numpy as np

    # Get station name from DTU dataset
    station_name = ds.station.values[station_idx].upper()

    # Build file paths
    NGL_file = Path("..", "data", "NGL", f"{station_name}.txyz2")
    JPL_file = Path("..", "data", "JPL", f"{station_name}.series")

    # Skip if either file is missing
    if not NGL_file.exists() or not JPL_file.exists():
        print(f"Skipping station {station_name}: missing NGL or JPL file")
        return None, None
    if station_name == "SCOR": 
        return None, None
    # Load datasets
    NGL = import_and_convert_NGL(station_name,
                                 ds["lat"].isel(station=station_idx).values,
                                 ds["lon"].isel(station=station_idx).values)

    JPL = import_and_reduce_JPL(station_name)

    # Prepare results dictionary
    results = {"station": station_name}
    components = ["north", "east", "up"]

    station_lat = (ds["lat"].isel(station=station_idx).values)

    for comp in components:

        # --- DTU ---
        values = ds[comp].isel(station=station_idx).values
        errors = ds[f"{comp}_error"].isel(station=station_idx).values
        valid = ~np.isnan(values) & ~np.isnan(errors)

        time_valid = ds.datetime.values[valid]
        values_valid = values[valid] - values[valid][0]

        mjd = Time(time_valid).mjd
        t_rel = mjd - mjd[0]

        _, coeffs_DTU = fit_eq4_model(t_rel, values_valid)
        #_, coeffs_DTU = detrend_linear_seasonal(t_rel, values_valid)



        # --- NGL ---
        values_NGL = NGL[comp].values
        valid_NGL = ~np.isnan(values_NGL)
        t_NGL = NGL.datetime.values[valid_NGL]
        t_days = (t_NGL - t_NGL[0]) / np.timedelta64(1, 'D')
        values_NGL_valid = values_NGL[valid_NGL] - values_NGL[valid_NGL][0]
        _, coeffs_NGL = fit_eq4_model(t_days, values_NGL_valid)
        #_, coeffs_NGL = detrend_linear_seasonal(t_days, values_NGL_valid)
        
        # --- JPL ---
        values_JPL = JPL[comp].values * 1000
        valid_JPL = ~np.isnan(values_JPL)
        t_JPL = JPL.datetime.values[valid_JPL]
        values_JPL_valid = values_JPL[valid_JPL] - values_JPL[valid_JPL][0]
        t_days = (t_JPL - t_JPL[0]) / np.timedelta64(1, 'D')
        _, coeffs_JPL = fit_eq4_model(t_days, values_JPL_valid)
        #_, coeffs_JPL = detrend_linear_seasonal(t_days, values_JPL_valid)
        #detrended_y, trend = detrend_linear_seasonal(time, y)

        results[comp] = {
            "DTU_a0": coeffs_DTU[0],
            "DTU_a1": coeffs_DTU[1]*365,
            "DTU_A1": coeffs_DTU[2],
            "DTU_B1": coeffs_DTU[3],
            "DTU_A2": coeffs_DTU[4],
            "DTU_B2": coeffs_DTU[5],

            "NGL_a0": coeffs_NGL[0],
            "NGL_a1": coeffs_NGL[1]*365,
            "NGL_A1": coeffs_NGL[2],
            "NGL_B1": coeffs_NGL[3],
            "NGL_A2": coeffs_NGL[4],
            "NGL_B2": coeffs_NGL[5],

            "JPL_a0": coeffs_JPL[0],
            "JPL_a1": coeffs_JPL[1]*365,
            "JPL_A1": coeffs_JPL[2],
            "JPL_B1": coeffs_JPL[3],
            "JPL_A2": coeffs_JPL[4],
            "JPL_B2": coeffs_JPL[5],
        }
    return results, station_lat

def analyze_all_stations_collect(ds, idx_start=0, idx_end=57):
    """
    Loop over stations and collect model coefficients.
    Skips stations missing NGL or JPL files.
    Returns: list of dicts
    """
    all_results = []
    all_lat = []
    for station_idx in range(idx_start, idx_end + 1):
        res, station_lat = analyze_station_components_NGL_JPL(ds, station_idx)
        if res is not None:
            all_results.append(res)
            all_lat.append(station_lat)
    return all_results, all_lat



def results_to_dataframe(results):
    rows = []
    for r in results:
        station = r["station"]
        for comp in ["north", "east", "up"]:
            for src in ["DTU", "NGL", "JPL"]:
                rows.append({
                    "station": station,
                    "component": comp,
                    "source": src,
                    "coeff0": r[comp][src]
                })
    return pd.DataFrame(rows)


#all_results = analyze_all_stations_collect(ds, idx_start=0, idx_end=58)
#df = results_to_dataframe(all_results)
#print(df.head())



all_results, all_lat = analyze_all_stations_collect(ds)  # list of dicts per station
#print(all_lat)
rows = []
for r in all_results:  # iterate directly over results, not df
    station = r["station"]
    for comp in ["north", "east", "up"]:
        for src in ["DTU", "NGL", "JPL"]:
            row = {
                "station": station,
                "component": comp,
                "source": src,
                "a0": r[comp][f"{src}_a0"],
                "a1": r[comp][f"{src}_a1"],
                "A1": r[comp][f"{src}_A1"],
                "B1": r[comp][f"{src}_B1"],
                "A2": r[comp][f"{src}_A2"],
                "B2": r[comp][f"{src}_B2"],
            }
            rows.append(row)

df_coeffs = pd.DataFrame(rows)

df_coeffs["annual_amp"] = np.sqrt(df_coeffs["A1"]**2 + df_coeffs["B1"]**2)
df_coeffs["annual_phase"] = (np.arctan2(df_coeffs["B1"], df_coeffs["A1"])) * (365.25 / (2*np.pi)) 

df_coeffs["semiannual_amp"] = np.sqrt(df_coeffs["A2"]**2 + df_coeffs["B2"]**2)
df_coeffs["semiannual_phase"] = (np.arctan2(df_coeffs["B2"], df_coeffs["A2"])) * (365.25 / (4*np.pi)) 

import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from sklearn.metrics import r2_score

def plot_metric_3x3_old(df, metric, lat, title=None):

    components = ["north", "east", "up"]
    pairs = [("DTU", "NGL"), ("DTU", "JPL"), ("JPL", "NGL")]

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex='col', sharey='row')

    lat_map = dict(zip(df["station"].unique(), lat))
    for row_idx, (src1, src2) in enumerate(pairs):
        for col_idx, comp in enumerate(components):

            ax = axes[row_idx, col_idx]

            data = df[df["component"] == comp]
            comp_data = data.pivot(index="station", columns="source", values=metric)

            x = comp_data[src1].values.reshape(-1, 1)
            y = comp_data[src2].values

            # Scatter
           # ax.scatter(x, y, alpha=0.7)
            lats = comp_data.index.map(lat_map).values

            sc = ax.scatter(
                x.flatten(),
                y,
                c=lats,
                cmap="viridis",
                alpha=0.8,
                edgecolor="k",
                linewidth=0.3,
                s=100
            )

            # Linear regression
            reg = LinearRegression().fit(x, y)
            slope = reg.coef_[0]
            intercept = reg.intercept_

            # Predicted y-values
            y_pred = reg.predict(x)

            # Compute R²
            r2 = r2_score(y, y_pred)

            x_fit = np.linspace(x.min(), x.max(), 100)
            y_fit = slope * x_fit + intercept
            ax.plot(x_fit, y_fit, 'r-', label=f"slope={slope:.2f}" r", R$^{2}$"f"={r2:.2f}", linewidth=4)

            # 1:1 line
            min_val = min(x.min(), y.min())
            max_val = max(x.max(), y.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=4)

            # ---- Labels ----
            # Column titles = components
            if row_idx == 0 and metric == "a1":
                ax.set_title(f"{comp.capitalize()} $\Delta${comp[0].upper()} [mm/year]", fontsize=22)
            elif row_idx == 0 and metric == "annual_amp":
                ax.set_title(f"{comp.capitalize()}" r"$A_{ann}$ [mm]", fontsize=22)
            elif row_idx == 0 and metric == "semiannual_amp":
                ax.set_title(f"{comp.capitalize()}" r"$A_{semi}$ [mm]", fontsize=22)
            elif row_idx == 0 and metric == "annual_phase":
                ax.set_title(f"{comp.capitalize()}" r"$\phi_{ann}$ [days]", fontsize=22)
            elif row_idx == 0 and metric == "semiannual_phase":
                ax.set_title(f"{comp.capitalize()}" r"$\phi_{semi}$ [days]", fontsize=22)
            elif row_idx == 0: 
                ax.set_title(f"{comp.capitalize()}", fontsize=22)
            # Row labels = dataset comparison


           # if col_idx == 0:
           #     if metric == "a1":
           #         ax.set_ylabel(
           #             f"{src1} vs {src2}",
           #             fontsize=16
           #         )
           #     else:
           #         ax.set_ylabel(f"{src1} vs {src2}", fontsize=16)
            ax.set_ylabel(f"{src2}", fontsize=16)
            ax.set_xlabel(f"{src1}", fontsize=16)
            # X-label only on bottom row
#            if row_idx == 2:
#                ax.set_xlabel(metric.replace("_", " "), fontsize=16)

            ax.legend(fontsize=16)
    # Make room at the bottom for the colorbar
    fig.subplots_adjust(bottom=0.15)


    if title:   
        fig.suptitle(title, fontsize=22)
        fig.subplots_adjust(top=0.92)

   # plt.tight_layout()
    fig.subplots_adjust(bottom=0.10)
    plt.tight_layout(rect=[0, 0.10, 1, 0.95])
    cax = fig.add_axes([0.2, 0.06, 0.6, 0.025])
    cbar = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cbar.set_label("Latitude [°N]", fontsize=18)
    cbar.ax.tick_params(labelsize=16)

    import matplotlib.lines as mlines

    # After plotting everything
    # Create a proxy artist for the 1:1 line
    line_ref = mlines.Line2D([], [], color='k', linestyle='--', linewidth=4, label='1:1 Reference')

    # Place the "legend" manually as a textbox at bottom right
    #fig.legend(handles=[line_ref], loc='lower right', fontsize=16, framealpha=0.8)

# Place legend above the colorbar
    fig.legend(
        handles=[line_ref],
        loc='lower center',        # location anchor
        bbox_to_anchor=(0.9, 0.05),  # x=0.5 is center, y=0.05 just above the bottom
        fontsize=16,
        framealpha=0.8,
        ncol=1
    )
    plt.savefig(f"{title}.pdf")




def plot_metric_3x3(df, metric, lat, title=None):

    components = ["north", "east", "up"]
    pairs = [("DTU", "NGL"), ("DTU", "JPL"), ("JPL", "NGL")]

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex='col', sharey='row')
    import string
    panel_labels = list(string.ascii_lowercase[:9])  # a–i
    lat_map = dict(zip(df["station"].unique(), lat))
    for row_idx, (src1, src2) in enumerate(pairs):
        for col_idx, comp in enumerate(components):

            ax = axes[row_idx, col_idx]

            data = df[df["component"] == comp]
            comp_data = data.pivot(index="station", columns="source", values=metric)

            x = comp_data[src1].values.reshape(-1, 1)
            y = comp_data[src2].values

            # Scatter
           # ax.scatter(x, y, alpha=0.7)
            lats = comp_data.index.map(lat_map).values

            sc = ax.scatter(
                x.flatten(),
                y,
                c=lats,
                cmap="viridis",
                alpha=0.8,
                edgecolor="k",
                linewidth=0.3,
                s=100
            )

            # Linear regression
            reg = LinearRegression().fit(x, y)
            slope = reg.coef_[0]
            intercept = reg.intercept_

            # Predicted y-values
            y_pred = reg.predict(x)

            # Compute R²
            r2 = r2_score(y, y_pred)

            x_fit = np.linspace(x.min(), x.max(), 100)
            y_fit = slope * x_fit + intercept
            ax.plot(x_fit, y_fit, 'r-', label=f"slope={slope:.2f}" r", R$^{2}$"f"={r2:.2f}", linewidth=4)

            # 1:1 line
            min_val = min(x.min(), y.min())
            max_val = max(x.max(), y.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=4)

            # ---- Labels ----
            # Column titles = components
            if row_idx == 0 and metric == "a1":
                ax.set_title(f"{comp.capitalize()} $\Delta${comp[0].upper()} [mm/year]", fontsize=22)
            elif row_idx == 0 and metric == "annual_amp":
                ax.set_title(f"{comp.capitalize()}" r"$A_{ann}$ [mm]", fontsize=22)
            elif row_idx == 0 and metric == "semiannual_amp":
                ax.set_title(f"{comp.capitalize()}" r"$A_{semi}$ [mm]", fontsize=22)
            elif row_idx == 0 and metric == "annual_phase":
                ax.set_title(f"{comp.capitalize()}" r"$\phi_{ann}$ [days]", fontsize=22)
            elif row_idx == 0 and metric == "semiannual_phase":
                ax.set_title(f"{comp.capitalize()}" r"$\phi_{semi}$ [days]", fontsize=22)
            elif row_idx == 0: 
                ax.set_title(f"{comp.capitalize()}", fontsize=22)
            # Row labels = dataset comparison


           # if col_idx == 0:
           #     if metric == "a1":
           #         ax.set_ylabel(
           #             f"{src1} vs {src2}",
           #             fontsize=16
           #         )
           #     else:
           #         ax.set_ylabel(f"{src1} vs {src2}", fontsize=16)
            ax.set_ylabel(f"{src2}", fontsize=16)
            ax.set_xlabel(f"{src1}", fontsize=16)
            # X-label only on bottom row
#            if row_idx == 2:
#                ax.set_xlabel(metric.replace("_", " "), fontsize=16)

            ax.legend(fontsize=16)
            label_idx = col_idx * 3 + row_idx  # column-wise lettering

            ax.text(
                0.02, 0.98, f"{panel_labels[label_idx]})",
                transform=ax.transAxes,
                fontsize=18,
                fontweight='bold',
                va='top',
                ha='left'
            )

    # Make room at the bottom for the colorbar
    fig.subplots_adjust(bottom=0.15)


#    if title:   
#        fig.suptitle(title, fontsize=22)
#        fig.subplots_adjust(top=0.92)

   # plt.tight_layout()
    fig.subplots_adjust(bottom=0.10)
    plt.tight_layout(rect=[0, 0.10, 1, 0.95])
    cax = fig.add_axes([0.2, 0.06, 0.6, 0.025])
    cbar = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cbar.set_label("Latitude [°N]", fontsize=18)
    cbar.ax.tick_params(labelsize=16)

    import matplotlib.lines as mlines

    # After plotting everything
    # Create a proxy artist for the 1:1 line
    line_ref = mlines.Line2D([], [], color='k', linestyle='--', linewidth=4, label='1:1 Reference')

    # Place the "legend" manually as a textbox at bottom right
    #fig.legend(handles=[line_ref], loc='lower right', fontsize=16, framealpha=0.8)

# Place legend above the colorbar
    fig.legend(
        handles=[line_ref],
        loc='lower center',        # location anchor
        bbox_to_anchor=(0.9, 0.05),  # x=0.5 is center, y=0.05 just above the bottom
        fontsize=16,
        framealpha=0.8,
        ncol=1
    )
    plt.savefig(f"{title}.pdf")

plot_metric_3x3(df_coeffs, "a1", all_lat, title="Linear trend comparison")
plot_metric_3x3(df_coeffs, "annual_amp", all_lat, title="Annual amplitude comparison")
plot_metric_3x3(df_coeffs, "annual_phase", all_lat, title="Annual phase comparison")
plot_metric_3x3(df_coeffs, "semiannual_amp", all_lat, title="Semi-annual amplitude comparison")
plot_metric_3x3(df_coeffs, "semiannual_phase", all_lat, title="Semi-annual phase comparison")
plt.show()




