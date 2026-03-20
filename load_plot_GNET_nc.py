from pathlib import Path
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
#import scienceplots


import matplotlib.pyplot as plt
# plt.style.use(['science','no-latex', 'grid'])
#plt.style.use(['science','grid'])

params = {'axes.labelsize': 'xx-large', 'axes.titlesize':'xx-large','xtick.labelsize':'xx-large', 
          'ytick.labelsize':'xx-large', 'legend.fontsize': 'x-large','mathtext.fontset':'stix', 'font.family':'STIXGeneral'}
plt.rcParams.update(params)

file = Path("..", "data", "GNET_2025.nc")

# Load the NetCDF file
ds = xr.open_dataset(file)

station_idx = 0
station_name = ds.station.values[station_idx]
variables = ["north", "east", "up"]

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

# Find time range where north data is valid
north_data = ds["north"].isel(station=station_idx).values
valid_idx = ~np.isnan(north_data)
start_time = ds.datetime.values[valid_idx][0]
end_time = ds.datetime.values[valid_idx][-1]

for i, var in enumerate(variables):
    error_var = f"{var}_error"
    label_var =f"{var[0].upper()}{var[1:]} [mm]"
    label_var_error = f"{var[0].upper()}{var[1:]} Error [mm]"

    data = ds[var].isel(station=station_idx).values
    error = ds[error_var].isel(station=station_idx).values

    ax1 = axes[i]
    ax2 = ax1.twinx()

    ax1.plot(ds.datetime.values, data, color="tab:blue", label=label_var)
    ax1.set_ylabel(label_var, color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2.plot(ds.datetime.values, error, color="tab:red", alpha=0.5, label=label_var_error)
    ax2.set_ylabel(label_var_error, color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax1.set_xlim(start_time, end_time)
    #ax1.set_title(f"{var} and {error_var} for station {station_name}")
    ax2.grid(False)
    ax1.grid(True)
fig.suptitle(f"Time Series (ENU) and Errors for Station {station_name}", fontsize=26)
fig.tight_layout()  # space for suptitle rect=[0, 0, 1, 0.96]

plt.show()
# Inspect the dataset
print(ds)        # overview: dimensions, coords, variables, attributes
ds.info()        # prints detailed info
