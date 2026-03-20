from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from charset_normalizer import from_path
import re
import scienceplots
# plt.style.use(['science','no-latex', 'grid'])
plt.style.use(['science','grid'])

params = {'axes.labelsize': 'xx-large', 'axes.titlesize':'xx-large','xtick.labelsize':'xx-large', 
          'ytick.labelsize':'xx-large', 'legend.fontsize': 'x-large','mathtext.fontset':'stix', 'font.family':'STIXGeneral'}
plt.rcParams.update(params)

from astropy.timeseries import LombScargle
import numpy as np
import matplotlib.pyplot as plt

from astropy.time import Time
from scipy import stats

from astropy.timeseries import LombScargle
import matplotlib.pyplot as plt

from matplotlib import gridspec
import numpy as np

import matplotlib.ticker as ticker
import xarray as xr
from astropy.time import Time
import numpy as np
import matplotlib.ticker as mticker
from scipy.optimize import curve_fit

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
        Fitted model values (same shape as y).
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

def analyze_component(ds, station_idx, component):
    """
    component ∈ ["north", "east", "up"]
    returns all key analysis outputs for one component
    """

    station_name = ds.station.values[station_idx]
    time = ds.datetime.values

    # Extract component data
    values = ds[component].isel(station=station_idx).values
    errors = ds[f"{component}_error"].isel(station=station_idx).values

    # Remove NaNs
    valid_idx = ~np.isnan(errors) & ~np.isnan(time)
    time_valid = time[valid_idx]
    values_valid = values[valid_idx]
    errors_valid = errors[valid_idx]

    # Convert time → MJD
    t_days = Time(time_valid).mjd
    t_days_from_start = t_days - t_days[0]

    # Fit seasonal model
    fitted, coeffs = fit_eq4_model_with_error(t_days_from_start, values_valid, errors_valid)
    residuals = values_valid - fitted

    # Lomb–Scargle
    min_freq = 1 / (100 * 365.25)
    max_freq = 0.5

    freq, power = LombScargle(t_days, residuals).autopower(
        minimum_frequency=min_freq,
        maximum_frequency=max_freq,
        samples_per_peak=1
    )

    # Log–log fit
    log_f = np.log10(freq[1:])
    log_P = np.log10(power[1:])
    popt, _ = curve_fit(lambda f, logP0, k: logP0 + k*f, log_f, log_P)
    logP0, k = popt
    P0 = 10**logP0

    return {
        "station": station_name,
        "component": component,
        "time": t_days,
        "values": values_valid,
        "fitted": fitted,
        "residuals": residuals,
        "frequency": freq,
        "power": power,
        "P0": P0,
        "k": k
    }



def plot_component_analysis(result):
    """
    result = output from analyze_component()
    """

    comp = result["component"].capitalize()
    name = result["station"]

    P0 = result["P0"]
    k = result["k"]

    fig = plt.figure(figsize=(20, 8))
    gs = gridspec.GridSpec(2, 2, width_ratios=[3, 3])

    dates = Time(result["time"], format="mjd").to_datetime()

    # Convert to decimal years
    years = np.array([d.year + (d.timetuple().tm_yday - 1)/365.25 for d in dates])

    # --- Top left: time series + fit ---
    ax1 = plt.subplot(gs[0, 0])
    ax1.plot(years, result["values"], 
            label=f'{name} Displacement in the {comp} direction', marker='o')
    ax1.plot(years, result["fitted"], '--', linewidth=3, label='Fitted model')
    ax1.set_title(f'{comp} Time Series at {name}')
    ax1.set_ylabel('Displacement [mm]')
    ax1.text(0.01, 0.98, "a)", transform=ax1.transAxes,
            fontsize=16, fontweight="bold", va="top", ha="left")
    ax1.legend()

    # --- Bottom left: residuals ---
    ax2 = plt.subplot(gs[1, 0], sharex=ax1)
    ax2.plot(years, result["residuals"], marker='o', color='red',
            label=f"RMS: {np.nanstd(result['residuals']):.3f} mm")
    ax2.axhline(0, color='black')
    ax2.set_title('Residuals')
    ax2.set_xlabel('Year')
    ax2.set_ylabel('Residual [mm]')
    ax2.text(0.01, 0.98, "b)", transform=ax2.transAxes,
            fontsize=16, fontweight="bold", va="top", ha="left")
    ax2.legend()

    # --- Format x-axis with integer years ---
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax2.set_xlim(years.min(), years.max())

    # --- Right side: PSD ---
    ax3 = plt.subplot(gs[:, 1])
    f = result["frequency"]
    P = result["power"]

    ax3.loglog(f, P, label="Lomb–Scargle PSD")
    ax3.loglog(f, P0 * f**k,
            label=f'Fitted model: $P(f) = {P0:.2e} f^{{{k:.2f}}}$', linewidth=3)
    ax3.loglog(f, P0 * f**0, label="White noise (k=0)", linewidth=3, linestyle="--")
    ax3.loglog(f, P0 * f**(-1), label="Flicker noise (k=-1)", linewidth=3, linestyle="--")

    ax3.set_title(f'Estimated Lomb–Scargle Periodogram for the {comp} Component')
    ax3.set_xlabel("Frequency [1/day]")
    ax3.set_ylabel("Power (dB)")

    ax3.grid(True, which="both", linestyle="--", linewidth=0.5)

    # Apply dB formatter BEFORE getting axis limits
    ax3.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda v, pos: f"{10*np.log10(v):.0f} dB")
    )

    # Must autoscale AFTER adding PSD curves
    ax3.relim()
    ax3.autoscale()

    # ---------------------------------------------------------
    # Add frequency reference markers
    # ---------------------------------------------------------
    periods = {
        "2d":   1/2,
        "1w":   1/7,
        "1m":   1/30,
        "6m":   1/182.6,
        "1yr":  1/365.25,
        "5yr":  1/(5*365.25),
        "10yr": 1/(10*365.25),
    }

    y_top = ax3.get_ylim()[1]   # correct now (linear power)

    # Ensure frequency is ascending
    if f[0] > f[-1]:
        f = f[::-1]
        P = P[::-1]

    order = np.argsort(f)
    f = f[order]
    P = P[order]


    # Short vertical markers between -70 and -60 dB
    dB_low  = 0
    dB_high = -5
    y1 = 10**(dB_low / 10)   # lower limit in linear scale
    y2 = 10**(dB_high / 10)  # upper limit in linear scale

    for label, f0 in periods.items():
        if f.min() <= f0 <= f.max():

            # short vertical line
            ax3.plot(
                [f0, f0],
                [y1, y2],
                color="black",
                linewidth=2
            )

            # label
            ax3.text(
                f0,
                y1+1,
                label,
                rotation=0,
                fontsize=16,
                verticalalignment='top',
                horizontalalignment='center',
                color="black"
            )
    ax3.text(0.01, 0.98, "c)", transform=ax3.transAxes,
         fontsize=16, fontweight="bold", va="top", ha="left")

    ax3.legend()

    # Format y-axis to dB
    ax3.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda val, pos: f"{10*np.log10(val):.0f} dB"
    ))

    plt.tight_layout()
    plt.savefig(f"../Lomb_Scargle_{name}_{comp}_component.pdf")

def show_plot(show = False):
    if show:
        plt.show()

def analyze_station(ds, station_idx):
    for comp in ["north", "east", "up"]:
        result = analyze_component(ds, station_idx, comp)
        plot_component_analysis(result)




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


def plot_stacked_psd_old(ds, station_idx):
    """
    Creates a stacked PSD figure:
       Row 1: North PSD
       Row 2: East PSD
       Row 3: Up PSD
    """

    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.ticker as ticker

    station_name = ds.station.values[station_idx]
    time_all = ds.datetime.values

    components = ["north", "east", "up"]

    fig = plt.figure(figsize=(14, 12))
    gs = gridspec.GridSpec(3, 1, hspace=0.25)

    for i, comp in enumerate(components):

        # -----------------------------------
        # Extract + clean data
        # -----------------------------------
        values = ds[comp].isel(station=station_idx).values
        errors = ds[f"{comp}_error"].isel(station=station_idx).values

        valid = ~np.isnan(errors) & ~np.isnan(time_all)
        time_valid  = time_all[valid]
        values_valid = values[valid]
        errors_valid = errors[valid]

        # Time to MJD
        mjd = Time(time_valid).mjd
        t_rel = mjd - mjd[0]

        # -----------------------------------
        # Seasonal fit and residuals
        # -----------------------------------
        fitted, coeffs = fit_eq4_model_with_error(t_rel, values_valid, errors_valid)
        residuals = values_valid - fitted

        # -----------------------------------
        # Lomb–Scargle
        # -----------------------------------
        min_freq = 1 / (100 * 365.25)
        max_freq = 0.5

        freq, power = LombScargle(mjd, residuals).autopower(
            minimum_frequency=min_freq,
            maximum_frequency=max_freq,
            samples_per_peak=1
        )

        # -----------------------------------
        # Log–log slope fit
        # -----------------------------------
        log_f = np.log10(freq[1:])
        log_P = np.log10(power[1:])
        popt, _ = curve_fit(lambda f, logP0, k: logP0 + k*f, log_f, log_P)
        logP0, k = popt
        P0 = 10**logP0

        # ============= Plot row =============
        ax = plt.subplot(gs[i, 0])

        ax.loglog(freq, power, label="Lomb–Scargle PSD")
        ax.loglog(freq, P0 * freq**k, linewidth=2,
                  label=f"Fit: $f^{{{k:.2f}}}$")
        ax.loglog(freq, P0 * freq**0, label="White", linestyle="--")
        ax.loglog(freq, P0 * freq**(-1), label="Flicker", linestyle="--")

        ax.set_ylabel("Power (dB)")
        ax.set_title(f"{comp.capitalize()} PSD", fontsize=13)
        ax.grid(which="both", linestyle="--", linewidth=0.5)

        # dB formatting
        ax.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda v, pos: f"{10*np.log10(v):.0f} dB")
        )

        if i == 2:
            ax.set_xlabel("Frequency [1/day]")

        ax.legend()

    plt.suptitle(f"Stacked PSDs for Station {station_name}", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

def plot_stacked_psd(ds, station_idx):
    """
    Creates a stacked PSD figure (N/E/U) and returns the spectral indices (kappa).
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import matplotlib.ticker as ticker

    station_name = ds.station.values[station_idx]
    time_all = ds.datetime.values
    components = ["north", "east", "up"]

    # Initialize list to store kappa for this station
    kappa_vals = []

    fig = plt.figure(figsize=(14, 12))
    gs = gridspec.GridSpec(3, 1, hspace=0.25)

    for i, comp in enumerate(components):

        # -----------------------------
        # Extract + clean data
        # -----------------------------
        values = ds[comp].isel(station=station_idx).values
        errors = ds[f"{comp}_error"].isel(station=station_idx).values

        valid = ~np.isnan(errors) & ~np.isnan(time_all)
        time_valid = time_all[valid]
        values_valid = values[valid]
        errors_valid = errors[valid]

        # Skip if not enough points
        if len(values_valid) < 10:
            k_val = np.nan
            kappa_vals.append(k_val)
            continue

        # -----------------------------
        # Seasonal fit + residuals
        # -----------------------------
        mjd = Time(time_valid).mjd
        t_rel = mjd - mjd[0]
        fitted, _ = fit_eq4_model_with_error(t_rel, values_valid, errors_valid)
        residuals = values_valid - fitted

        # -----------------------------
        # Lomb–Scargle
        # -----------------------------
        min_freq = 1 / (100 * 365.25)
        max_freq = 0.5
        freq, power = LombScargle(mjd, residuals).autopower(
            minimum_frequency=min_freq,
            maximum_frequency=max_freq,
            samples_per_peak=1
        )

        # -----------------------------
        # Log-log slope fit
        # -----------------------------
        log_f = np.log10(freq[1:])
        log_P = np.log10(power[1:])
        try:
            popt, _ = curve_fit(lambda f, logP0, k: logP0 + k*f, log_f, log_P)
            _, k_val = popt
        except:
            k_val = np.nan

        # Append kappa for this component
        kappa_vals.append(k_val)

        # -----------------------------
        # Plot row
        # -----------------------------
        P0 = 10**popt[0]
        ax = plt.subplot(gs[i, 0])
        ax.loglog(freq, power, label="Lomb–Scargle PSD")
        ax.loglog(freq, P0 * freq**k_val, linewidth=2, label=f"Fit: $f^{{{k_val:.2f}}}$")
        ax.loglog(freq, P0 * freq**0, label="White", linestyle="--")
        ax.loglog(freq, P0 * freq**-1, label="Flicker", linestyle="--")
        ax.set_ylabel("Power (dB)")
        ax.set_title(f"{comp.capitalize()} PSD", fontsize=13)
        ax.grid(which="both", linestyle="--", linewidth=0.5)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f"{10*np.log10(v):.0f} dB"))
        if i == 2:
            ax.set_xlabel("Frequency [1/day]")
        ax.legend()

    plt.suptitle(f"Stacked PSDs for Station {station_name}", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    return kappa_vals  # [north_k, east_k, up_k] for this station

def run_all_stations_old(ds):
    """
    Loops over all station IDs and produces:
        - 3x3 component analysis figure
        - stacked PSD figure
    """

    n_stations = len(ds.station.values)

    for station_idx in range(n_stations):
        station_name = ds.station.values[station_idx]
        print(f"\n=== Analyzing Station {station_name} ({station_idx+1}/{n_stations}) ===")

        # 3x3 figure for N/E/U
        #analyze_station_all_components(ds, station_idx)

        # stacked PSDs for N/E/U
        # ---------------------- Change back to non-commented for plotting ----------------------------
        #plot_stacked_psd(ds, station_idx)

def plot_combined_histogram_old(north_k, east_k, up_k):
    # Choose bins (shared across datasets)
    bins = np.arange(-1, 0,.1)  # e.g., bins for values 1-7

    # Compute histograms
    hist1, _ = np.histogram(north_k, bins=bins)
    hist2, _ = np.histogram(east_k, bins=bins)
    hist3, _ = np.histogram(up_k, bins=bins)

    # Set bar width and positions
    bar_width = 0.25
    x = np.arange(len(hist1))  # the x locations for the bins
    
    plt.figure(figsize=(10,6))
    # Plot bars
    plt.bar(x - bar_width, hist1, width=bar_width, label=r'$\kappa_{\text{north}}$, $\tilde{x}_{\kappa_{\text{north}}} = $'+f'{np.nanmedian(north_k).round(2)}')
    plt.bar(x, hist2, width=bar_width, label=r'$\kappa_{\text{east}}$, $\tilde{x}_{\kappa_{\text{east}}} = $'+f'{np.nanmedian(east_k).round(2)}')
    plt.bar(x + bar_width, hist3, width=bar_width, label=r'$\kappa_{\text{up}}$, $\tilde{x}_{\kappa_{\text{up}}} = $'+f'{np.nanmedian(up_k).round(2)}')

    # Labels and ticks
    plt.xlabel(r'Spectral index ($\kappa$)')
    plt.ylabel('Number of stations')
    #plt.title('Grouped Histogram')
    #bin_centers = (bins[:-1] + bins[1:]) / 2
    #plt.xticks(x, [f'{bc:.1f}' for bc in bin_centers])
    bin_centers = (bins[:-1] + bins[1:]) / 2
    plt.xticks(x, [f'{bc:.2f}' for bc in bin_centers])
    
    # Add a textbox
    textstr = r'$\kappa = 0$ → White Noise' + '\n' + r'$\kappa = -1$ → Flicker Noise'

    # Define box style
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)

    # Place the textbox in the upper right corner of the plot
    plt.text(0.95, 0.95, textstr, transform=plt.gca().transAxes,
            fontsize=12, verticalalignment='top', horizontalalignment='right', bbox=props)
    plt.legend()


def plot_combined_histogram(north_k, east_k, up_k):
    """
    Plots a grouped histogram for the three components:
    - north_k, east_k, up_k: arrays of spectral indices
    """
    # --- Define bins ---
    bins = np.arange(-1.0, 0.0 + 0.05, 0.05)  # smaller steps for smoother ticks
    bin_centers = (bins[:-1] + bins[1:]) / 2

    # --- Compute histograms ---
    hist1, _ = np.histogram(north_k, bins=bins)
    hist2, _ = np.histogram(east_k, bins=bins)
    hist3, _ = np.histogram(up_k, bins=bins)

    # --- Set bar width and positions ---
    bar_width = 0.015  # smaller than bin width for grouped bars

    plt.figure(figsize=(10,6))

    # --- Plot grouped bars using bin centers ---
    plt.bar(bin_centers - bar_width, hist1, width=bar_width, label=r'$\kappa_{\rm north}$, $\tilde{x}_{\kappa_{\text{north}}} = $'+f'{np.nanmedian(north_k):.2f}')
    plt.bar(bin_centers, hist2, width=bar_width, label=r'$\kappa_{\rm east}$, $\tilde{x}_{\kappa_{\text{east}}} = $'+f'{np.nanmedian(east_k):.2f}')
    plt.bar(bin_centers + bar_width, hist3, width=bar_width, label=r'$\kappa_{\rm up}$, $\tilde{x}_{\kappa_{\text{up}}} = $'+f'{np.nanmedian(up_k):.2f}')

    # --- Labels and ticks ---
    plt.xlabel(r'Spectral index ($\kappa$)')
    plt.ylabel('Number of Stations')
    plt.xticks(bin_centers, [f'{bc:.2f}' for bc in bin_centers], rotation=45)

    # Optional: zoom x-axis if desired
    plt.xlim([-0.95, -0.40])

    # --- Add descriptive textbox ---
    textstr = r'$\kappa = 0$ → White Noise' + '\n' + r'$\kappa = -1$ → Flicker Noise'
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    plt.text(0.95, 0.95, textstr, transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top', horizontalalignment='right', bbox=props)

    plt.legend()
    plt.grid(axis='y', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("../Kappa_histogram_all.eps")
    plt.show()

def run_all_stations_old(ds, return_kappa=True):
    """
    Loops over all station IDs and produces:
        - 3x3 component analysis figure (optional)
        - stacked PSD figure
        - collects spectral indices (kappa) for each component
    """

    n_stations = len(ds.station.values)

    # Initialize arrays to store kappa values
    north_k_all = []
    east_k_all  = []
    up_k_all    = []

    for station_idx in range(n_stations):
        station_name = ds.station.values[station_idx]
        print(f"\n=== Analyzing Station {station_name} ({station_idx+1}/{n_stations}) ===")

        # --- Optionally create 3x3 figure ---
        # analyze_station_all_components(ds, station_idx)

        # --- Stacked PSDs and collect spectral indices ---
        kappa_vals = plot_stacked_psd(ds, station_idx)  # returns [north, east, up] for this station
        north_k_all.append(kappa_vals[0])
        east_k_all.append(kappa_vals[1])
        up_k_all.append(kappa_vals[2])

    # Convert to numpy arrays
    north_k_all = np.array(north_k_all)
    east_k_all  = np.array(east_k_all)
    up_k_all    = np.array(up_k_all)

    if return_kappa:
        return north_k_all, east_k_all, up_k_all


def run_all_stations(ds, return_kappa=True, min_years=10, reference_date=None):
    """
    Loops over all station IDs and produces:
        - 3x3 component analysis figure (optional)
        - stacked PSD figure
        - collects spectral indices (kappa) for each component
    
    Parameters
    ----------
    ds : xarray.Dataset
        GNSS dataset with variables 'north', 'east', 'up' and 'datetime' coordinate.
    return_kappa : bool
        If True, collect kappa values for each component.
    min_years : float
        Minimum number of years since start to process a station.
    reference_date : np.datetime64 or None
        Date used to compute record length. If None, use last date in dataset.
    
    Returns
    -------
    dict (optional)
        If return_kappa=True, returns dict with 'north', 'east', 'up' lists of kappa values.
    """

    n_stations = len(ds.station.values)

    # Initialize arrays to store kappa values
    north_k_all = []
    east_k_all  = []
    up_k_all    = []

    # Use last datetime in dataset as reference if not provided
    if reference_date is None:
        reference_date = ds.datetime.values[-1]

    for station_idx in range(n_stations):
        station_name = ds.station.values[station_idx]
        print(f"\n=== Analyzing Station {station_name} ({station_idx+1}/{n_stations}) ===")

        # Get north component (assumes all components share timestamps)
        north_data = ds["north"].isel(station=station_idx).values
        valid_idx = ~np.isnan(north_data)

        if valid_idx.sum() == 0:
            print(f"⏭ Skipping {station_name} — no valid data")
            continue

        # Start time of first valid observation
        start_time = ds.datetime.values[valid_idx][0]

        # Skip stations shorter than min_years
        diff_days = (reference_date - start_time) / np.timedelta64(1, 'D')
        years_available = diff_days / 365.25

        if years_available < min_years:
            print(f"⏭ Skipping {station_name} — only {years_available:.2f} years of data")
            continue

        print(f"✔ Processing {station_name} — starts at {start_time}")

        # --- Optionally create 3x3 figure ---
        # analyze_station_all_components(ds, station_idx)

        # --- Stacked PSDs and collect spectral indices ---
        kappa_vals = plot_stacked_psd(ds, station_idx)  # returns [north, east, up] for this station
        north_k_all.append(kappa_vals[0])
        east_k_all.append(kappa_vals[1])
        up_k_all.append(kappa_vals[2])

    # Convert to numpy arrays
    north_k_all = np.array(north_k_all)
    east_k_all  = np.array(east_k_all)
    up_k_all    = np.array(up_k_all)

    if return_kappa:
        return north_k_all, east_k_all, up_k_all





def plot_kappa_per_station(ds, north_k, east_k, up_k):
    """
    Creates a grouped bar plot of spectral indices for each station
    north_k, east_k, up_k: arrays of kappa values (length = number of stations)
    """

    station_names = ds.station.values
    n_stations = len(station_names)

    # Set up bar positions
    bar_width = 0.25
    x = np.arange(n_stations)  # positions for stations

    plt.figure(figsize=(20,8))

    # Plot bars for each component
    plt.bar(x - bar_width, north_k, width=bar_width, label='North', color='tab:blue')
    plt.bar(x, east_k, width=bar_width, label='East', color='tab:orange')
    plt.bar(x + bar_width, up_k, width=bar_width, label='Up', color='tab:green')

    # Labels and ticks
    plt.xlabel("Station")
    plt.ylabel("Spectral index ($\\kappa$)")
    plt.title("Spectral indices per GNSS station (N/E/U)")
    plt.xticks(x, station_names, rotation=90, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.gca().invert_yaxis() 
    plt.legend()

    # Add reference lines for noise types
    plt.axhline(0, color='gray', linestyle='--', linewidth=1, label='White noise ($\\kappa=0$)')
    plt.axhline(-1, color='red', linestyle='--', linewidth=1, label='Flicker noise ($\\kappa=-1$)')

    plt.tight_layout()


if __name__ == "__main__":
    file = Path("..", "data", "GNET.nc")  
    ds = xr.open_dataset(file, engine="netcdf4")
    
    #plot_stacked_psd(ds, station_idx=5)
    #run_all_stations(ds)
    #analyze_station_all_components(ds, station_idx=5)
    
    # ----------------------- These are the ones we use --------------------------
    analyze_station(ds, station_idx=34)
    north_k_all, east_k_all, up_k_all = run_all_stations(ds)
    show_plot(False)
    plot_combined_histogram(north_k_all, east_k_all, up_k_all)
    #plot_kappa_per_station(ds, north_k_all, east_k_all, up_k_all)
    show_plot(True)


