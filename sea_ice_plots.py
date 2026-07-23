#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May  9 10:44:10 2025

@author: topal
"""


from SItool import *

import xarray as xr
import numpy as np
from matplotlib import pyplot as plt
import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import cartopy.feature as cfeature

import matplotlib.path as mpath
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
from matplotlib import colors
import matplotlib.ticker as mticker
import matplotlib as mpl
import pandas as pd
import cmocean
import matplotlib.dates as mdates
import subprocess
import sys
import numpy.ma as ma
from scipy import signal
from scipy import ndimage

from cmcrameri import cm as cmc

def read_giomas(ncfile, threshold, interp):
    ''' Reads global ice thickness from GIOMAS netcdf '''
    ''' interp: 'y' or 'no' interpolate to NSIDC grid or not? '''

    ds = xr.open_dataset(ncfile)
    yy = np.array(ds.heff)
    yy[yy == 9999.9] = np.nan

    lon = np.array(ds.lon_scaler)
    lat = np.array(ds.lat_scaler)

    # Rotate to -180-180 from 0-360 longitudes
    new_lon = np.where(lon > 180, lon - 360, lon)
    new_lat = lat.copy()
    new_field = yy.copy()

    if interp:
        print('Returning regridded data onto NH and SH grids separately')
        sic_nh, sic_sh = compute_interp(new_lat, new_lon, new_field)

        sic_nh[sic_nh < threshold] = np.nan
        sic_sh[sic_sh < threshold] = np.nan
        
        return sic_nh, sic_sh

    else:
        print('Returning original grid data')
        yy[yy < threshold] = np.nan

        return lat, lon, yy

def read_piomas(ncfile, threshold, interp):
    ''' Reads global ice thickness from PIOMAS netcdf '''
    ''' interp: 'y' or 'no' interpolate to NSIDC grid or not? '''

    ds = xr.open_dataset(ncfile)
    yy = np.array(ds.heff)
    yy[yy == 9999.9] = np.nan

    lon = np.array(ds.lon_scaler)
    lat = np.array(ds.lat_scaler)

    # Rotate to -180-180 from 0-360 longitudes
    new_lon = np.where(lon > 180, lon - 360, lon)
    new_lat = lat.copy()
    new_field = yy.copy()

    if interp:
        print('Returning regridded data onto NSIDC grid')
        sic_nh = compute_interp_piomas(new_lat, new_lon, new_field)

        sic_nh[sic_nh < threshold] = np.nan
        
        return sic_nh

    else:
        print('Returning original grid data')
        yy[yy < threshold] = np.nan

        return lat, lon, yy    

def read_scalar_nsidc(ifile, mask, cellarea):
    
    ''' Reads NSIDC v4 ice concentration and its masks '''
    ''' inputs: strings (filenames) '''
    
    ds = xr.open_dataset(ifile)
    ds_mask = xr.open_dataset(mask)
    ds_cellarea = xr.open_dataset(cellarea)
    
    lon, lat = np.array(ds_mask.longitude), np.array(ds_mask.latitude)
    carea = ds_cellarea.cell_area
    
    nt  = ds.nsidc_nt_seaice_conc_monthly
    bt  = ds.nsidc_bt_seaice_conc_monthly
    cdr = ds.cdr_seaice_conc_monthly
    sicc = list((nt,bt,cdr))
    
    return lon, lat, carea, sicc

def compute_area(concentration, cellarea, threshold = 15, mask = 1):
  '''Input: - sea ice concentration (%)
            - cellarea: array of grid cell areas (square meters)
            - Threshold over which to consider cell as ice covered
            - mask (1 on ocean, 0 on continent)
     Output: Sea ice extent in the region defined by the mask
  '''
  
  if np.max(concentration) < 10.0:
    sys.exit("(compute_area): concentration seems to not be in percent")

  if len(concentration.shape) == 3:
    nt, ny, nx = concentration.shape
    area = np.asarray([np.nansum( (concentration[jt, :, :] > threshold) * \
                                 concentration[jt,:,:]/100 * cellarea * mask) \
                       / 1e12 for jt in range(nt)])
  elif len(concentration.shape) == 2:
    area = np.nansum((concentration > threshold) * cellarea * mask) / 1e12
  else:
    sys.exit("(compute_area): concentration has not 2 nor 3 dimensions")

  return area

def compute_volume(thickness, concentration, cellarea):
    '''
    Input: 
        - sea ice thickness (m): already masked to contain only >0.15m
        - sea ice concentration !! (%) !! : per cent NOT unit
        - cellarea: array of grid cell areas (square meters)
    Output: Sea ice volume in [m^3]
    '''
    cellarea = np.array(cellarea)
    nt,ny,nx = thickness.shape[0],thickness.shape[1],thickness.shape[2]
    vol = np.empty((nt,ny,nx))
    for jt in range(nt):
        # We use SIVOLU from NEMO and PIOMAS also provides ice volume per grid/
        # area, already weighted by SIC.
        # vol[jt] = thickness[jt] * concentration[jt]/100 * cellarea
        vol[jt] = thickness[jt] * cellarea
    total_vol = np.nansum(vol.reshape(nt,ny*nx),axis=1)
    return vol/1e9, total_vol/1e9 


def compute_index(field3D):
    nyr, nmon, ny, nx = field3D.shape[0]//12, 12, field3D.shape[1], \
        field3D.shape[2]
    sic_index = np.nanmean(field3D.reshape(nyr*nmon,ny*nx),axis=1)
    return sic_index

def compute_weighted_mean_thickness(thickness, concentration, cellarea,
                                    sic_threshold=15, sit_threshold=0.1):
    """Compute area-weighted mean sea-ice thickness over valid ice-covered area."""

    thickness = np.asarray(thickness)
    concentration = np.asarray(concentration)
    cellarea = np.asarray(cellarea)

    if np.nanmax(concentration) <= 1.0:
        concentration = concentration * 100.0

    valid = (
        np.isfinite(thickness) &
        np.isfinite(concentration) &
        (concentration > sic_threshold) &
        (thickness > sit_threshold)
    )

    weights = np.where(
        valid,
        concentration / 100.0 * cellarea[np.newaxis, :, :],
        0.0
    )

    weighted_sum = np.nansum(np.where(valid, thickness * weights, 0.0), axis=(1, 2))
    total_weight = np.nansum(weights, axis=(1, 2))

    mean_thickness = np.divide(
        weighted_sum,
        total_weight,
        out=np.full(thickness.shape[0], np.nan, dtype=float),
        where=total_weight > 0
    )

    return mean_thickness

def compute_cyc_ano(sea_ice_index):
    ''' Compute climatological annual cycle and anomalies from e.g., \
        extent or thickness '''
    nyr = sea_ice_index.shape[0] // 12
    nmon = 12
    cyc = np.nanmean(sea_ice_index.reshape(nyr, nmon), axis=0)
    ano = sea_ice_index.reshape(nyr,nmon) - cyc
    return cyc, ano

def compute_clim(field3D_in):
    ''' Compute climatological mean spatial pattern '''
    nyr = field3D_in.shape[0] // 12
    nmon = 12
    ny, nx = field3D_in.shape[1], field3D_in.shape[2]
    clim = np.nanmean(field3D_in.reshape(nyr, nmon, ny, nx), axis=0)
    return clim
   
def compute_correlation_and_rmse(series1, series2):
    # Ensure that both series have the same length
    assert len(series1) == len(series2), "Series lengths must be equal."
    
    # Detrend the series
    detrended_series1 = signal.detrend(series1)
    detrended_series2 = signal.detrend(series2)
    
    # Compute correlation coefficient and p-value
    correlation, p_value = pearsonr(detrended_series1, detrended_series2)
    
    # Compute root mean square error (RMSE)
    rmse = np.sqrt(np.mean((detrended_series1 - detrended_series2)**2))
    
    return correlation, p_value, rmse 

def create_subplot_arctic(ax, data, title, vmin, vmax, cmap, clabel, landcolor, orientation):
    ax.set_boundary(circle, transform=ax.transAxes)
    p = ax.pcolormesh(lon_nh,
                      lat_nh,
                      data,
                      transform=ccrs.PlateCarree(),
                      cmap=cmap,
                      vmin=vmin, vmax=vmax, zorder=3)

    ax.set_title(title)
    ax.set_extent([0, 359, 50, 90], crs=ccrs.PlateCarree())

    # Add land.
    ax.add_feature(cfeature.LAND, color=landcolor, zorder=4)
    ax.coastlines(resolution='10m', linewidth=0.5, zorder=5)

    if clabel is not None:
        cbar = fig.colorbar(p, label=clabel, orientation=orientation, shrink=0.75, aspect=20, pad=0.1)
        cbar.ax.tick_params(labelsize=8)

    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, zorder=6,
                      linewidth=1, color='gray', alpha=0.5, linestyle='-')
    gl.top_labels = False
    gl.right_labels = False
    gl.ylocator = mticker.FixedLocator([50, 60, 70, 80, 90])
    
def create_subplot_antarctic(ax, data, title, vmin, vmax, cmap, clabel,\
                             landcolor, orientation):
    
    ax.set_boundary(circle, transform=ax.transAxes)
    p = ax.pcolormesh(lon_sh,
                      lat_sh,
                      data,
                      transform=ccrs.PlateCarree(),
                      cmap=cmap,
                      vmin=vmin, vmax=vmax, zorder=3)

    ax.set_title(title)
    ax.set_extent([0, 359, -55, -90], crs=ccrs.PlateCarree())

    # Add land.
    ax.add_feature(cfeature.LAND, color=landcolor, zorder=4)
    ax.coastlines(resolution='10m', linewidth=0.5, zorder=5)
    
    if clabel is not None:
        cbar = fig.colorbar(p, label=clabel, orientation=orientation, shrink=0.75, aspect=20, pad=0.1)
        cbar.ax.tick_params(labelsize=8)

    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, zorder=6,
                      linewidth=1, color='gray', alpha=0.5, linestyle='-')
    gl.top_labels = False
    gl.right_labels = False
    gl.ylocator = mticker.FixedLocator([-55, -65, -75, -85])


def _to_180(lon):
    """Map lon to [-180, 180). Works for arrays of any shape."""
    return (lon + 180) % 360 - 180

def regionmask_arctic_seaice(data, sea_name, lat, lon, curvlinear):
    sea_bounds = {
        "pan-Arctic": {"lat_min": 66.5, "lat_max": 90, "lon_min": -180, "lon_max": 180},
        "Central": {"lat_min": 80, "lat_max": 90, "lon_min": -180, "lon_max": 180},
        "East Canadian Arctic":   {"lat_min": 66.5, "lat_max": 80, "lon_min": -100, "lon_max": -40},
        "Greenland Sea":   {"lat_min": 66.5, "lat_max": 80, "lon_min": -40,  "lon_max": 15},
        "Barents-Kara":   {"lat_min": 66.5, "lat_max": 80, "lon_min": 15,   "lon_max": 100},
        "Siberian":    {"lat_min": 66.5, "lat_max": 80, "lon_min": 100,  "lon_max": 180},
        "Chukchi":    {"lat_min": 66.5, "lat_max": 80, "lon_min": -180, "lon_max": -160},
        "Beaufort":    {"lat_min": 66.5, "lat_max": 80, "lon_min": -160, "lon_max": -100},
    }

    bounds = sea_bounds.get(sea_name)
    if bounds is None:
        raise ValueError("Unsupported region name. Choose from: pan-Arctic, Cent, LB, GS, BK, S, C, B")

    lon = _to_180(lon)

    lon_min, lon_max = bounds["lon_min"], bounds["lon_max"]
    lat_min, lat_max = bounds["lat_min"], bounds["lat_max"]

    if curvlinear == "no":
        # 1D lat, 1D lon -> 2D mask
        lat_idx = np.where((lat >= lat_min) & (lat <= lat_max))[0]
        lon_idx = np.where((lon >= lon_min) & (lon <= lon_max))[0]

        mask = np.zeros((len(lat), len(lon)), dtype=bool)
        mask[lat_idx[:, None], lon_idx] = True

        filtered_data = np.where(mask[None, :, :], data, np.nan)
    else:
        # lat, lon are 2D on the curvilinear grid
        mask = (lat >= lat_min) & (lat <= lat_max) & (lon >= lon_min) & (lon <= lon_max)
        filtered_data = np.where(mask, data, np.nan)

    return filtered_data

def regionmask_antarctica_seaice(data, sea_name, lat, lon, curvlinear):
    """Mask Antarctic sea-ice data for a named region."""

    sea_bounds = {
        "Bellingshausen": {"lat_min": -85, "lat_max": -50, "lon_min": -90,  "lon_max": -70},
        "Weddell":        {"lat_min": -85, "lat_max": -50, "lon_min": -70,  "lon_max": -15},
        "King-Hakon":     {"lat_min": -85, "lat_max": -50, "lon_min": -15,  "lon_max": 70},
        "East-Antarctica": {"lat_min": -85, "lat_max": -50, "lon_min": 70,   "lon_max": 165},
        "Ross":           {"lat_min": -85, "lat_max": -50, "lon_min": 165,  "lon_max": 230},
        "Amundsen":       {"lat_min": -85, "lat_max": -50, "lon_min": -130, "lon_max": -90},
        "pan-Antarctic":  {"lat_min": -85, "lat_max": -50, "lon_min": -180, "lon_max": 180},
    }

    bounds = sea_bounds.get(sea_name)
    if bounds is None:
        raise ValueError(
            "Unsupported region name. Choose from: "
            "Bellingshausen, Weddell, King-Hakon, East-Antarctica, Ross, Amundsen, pan-Antarctic"
        )

    lon_min, lon_max = bounds["lon_min"], bounds["lon_max"]
    lat_min, lat_max = bounds["lat_min"], bounds["lat_max"]

    if curvlinear == 'no':
        lon = np.asarray(lon).copy()
        lat = np.asarray(lat).copy()

        if sea_name == 'Ross':
            if np.any(lon < 0):
                lon = (lon + 360) % 360
        else:
            if np.any(lon > 180):
                lon = (lon + 180) % 360 - 180

        mask = np.zeros((len(lat), len(lon)), dtype=bool)
        lon_indices = np.where((lon >= lon_min) & (lon <= lon_max))[0]
        lat_indices = np.where((lat >= lat_min) & (lat <= lat_max))[0]
        mask[np.ix_(lat_indices, lon_indices)] = True

        filtered_data = np.where(mask[np.newaxis, :, :], data, np.nan)

    else:
        lon = np.asarray(lon).copy()
        lat = np.asarray(lat)

        if sea_name == 'Ross':
            if np.any(lon < 0):
                lon = (lon + 360) % 360
        else:
            if np.any(lon > 180):
                lon = (lon + 180) % 360 - 180

        mask = (lat >= lat_min) & (lat <= lat_max) & (lon >= lon_min) & (lon <= lon_max)
        filtered_data = np.where(mask[np.newaxis, :, :], data, np.nan)

    return filtered_data

def nemo_diagnostics(
    sic_nh, sic_sh,
    sit_nh, sit_sh,
    carea_nh, carea_sh,
    lon_nh=None, lat_nh=None,
    lon_sh=None, lat_sh=None
):
    """
    Compute sea-ice diagnostics from already regridded NH/SH arrays.

    """

    sic_nemo_nh = np.asarray(sic_nh)
    sic_nemo_sh = np.asarray(sic_sh)
    sit_nemo_nh = np.asarray(sit_nh)
    sit_nemo_sh = np.asarray(sit_sh)

    carea_nh = np.asarray(carea_nh)
    carea_sh = np.asarray(carea_sh)

    # Convert SIC to percent if needed
    if np.nanmax(sic_nemo_nh) < 1.0:
        sic_nemo_nh = sic_nemo_nh * 100.0
        sic_nemo_sh = sic_nemo_sh * 100.0

    # Mask thin ice
    sit_masked_nemo_nh = np.where(sit_nemo_nh < 0.15, np.nan, sit_nemo_nh)
    sit_masked_nemo_sh = np.where(sit_nemo_sh < 0.15, np.nan, sit_nemo_sh)

    # SIC climatology
    clim_nemo_sic_nh = compute_clim(sic_nemo_nh)
    clim_nemo_sic_sh = compute_clim(sic_nemo_sh)

    # Mask SIT where monthly climatological SIC < 15%
    nyr = sit_masked_nemo_nh.shape[0] // 12
    aa_nh = sit_masked_nemo_nh.shape
    aa_sh = sit_masked_nemo_sh.shape

    reshaped_nh = sit_masked_nemo_nh.reshape(nyr, 12, aa_nh[1], aa_nh[2])
    reshaped_sh = sit_masked_nemo_sh.reshape(nyr, 12, aa_sh[1], aa_sh[2])

    sit_masked2_nemo_nh = np.where(
        clim_nemo_sic_nh[np.newaxis, :, :, :] < 15,
        np.nan,
        reshaped_nh
    )
    sit_masked2_nemo_sh = np.where(
        clim_nemo_sic_sh[np.newaxis, :, :, :] < 15,
        np.nan,
        reshaped_sh
    )

    sit_masked2_nemo_nh = sit_masked2_nemo_nh.reshape(nyr * 12, aa_nh[1], aa_nh[2])
    sit_masked2_nemo_sh = sit_masked2_nemo_sh.reshape(nyr * 12, aa_sh[1], aa_sh[2])

    # Climatological SIC masked below 15%
    clim_nemo_sic_nh_masked = ma.masked_where(clim_nemo_sic_nh < 15, clim_nemo_sic_nh)
    clim_nemo_sic_sh_masked = ma.masked_where(clim_nemo_sic_sh < 15, clim_nemo_sic_sh)

    # SIT climatology
    clim_nemo_sit_nh = compute_clim(sit_masked2_nemo_nh)
    clim_nemo_sit_sh = compute_clim(sit_masked2_nemo_sh)

    # Sea-ice extent
    sie_nemo_nh = compute_extent(sic_nemo_nh, carea_nh, 15, 1)
    sie_nemo_sh = compute_extent(sic_nemo_sh, carea_sh, 15, 1)

    # Sea-ice area
    sia_nemo_nh = compute_area(sic_nemo_nh, carea_nh, 15, 1)
    sia_nemo_sh = compute_area(sic_nemo_sh, carea_sh, 15, 1)

    # Sea-ice volume
    # Your compute_volume(thickness, concentration, cellarea)
    siv_nemo_nh, sivi_nemo_nh = compute_volume(sit_masked2_nemo_nh, sic_nemo_nh, carea_nh)
    siv_nemo_sh, sivi_nemo_sh = compute_volume(sit_masked2_nemo_sh, sic_nemo_sh, carea_sh)

    # Thickness index
    siti_nemo_nh = compute_index(sit_masked2_nemo_nh)
    siti_nemo_sh = compute_index(sit_masked2_nemo_sh)

    # Climatological cycles and anomalies
    cyc_sie_nemo_nh, anom_sie_nemo_nh = compute_cyc_ano(sie_nemo_nh)
    cyc_sie_nemo_sh, anom_sie_nemo_sh = compute_cyc_ano(sie_nemo_sh)

    cyc_sia_nemo_nh, anom_sia_nemo_nh = compute_cyc_ano(sia_nemo_nh)
    cyc_sia_nemo_sh, anom_sia_nemo_sh = compute_cyc_ano(sia_nemo_sh)

    cyc_siv_nemo_nh, anom_siv_nemo_nh = compute_cyc_ano(sivi_nemo_nh)
    cyc_siv_nemo_sh, anom_siv_nemo_sh = compute_cyc_ano(sivi_nemo_sh)

    cyc_sit_nemo_nh, anom_sit_nemo_nh = compute_cyc_ano(siti_nemo_nh)
    cyc_sit_nemo_sh, anom_sit_nemo_sh = compute_cyc_ano(siti_nemo_sh)

    return (
        cyc_sie_nemo_nh, anom_sie_nemo_nh, cyc_sie_nemo_sh, anom_sie_nemo_sh,
        cyc_sia_nemo_nh, anom_sia_nemo_nh, cyc_sia_nemo_sh, anom_sia_nemo_sh,
        cyc_siv_nemo_nh, anom_siv_nemo_nh, cyc_siv_nemo_sh, anom_siv_nemo_sh,
        cyc_sit_nemo_nh, anom_sit_nemo_nh, cyc_sit_nemo_sh, anom_sit_nemo_sh,
        lon_nh, lat_nh, lon_sh, lat_sh,
        clim_nemo_sic_nh_masked, clim_nemo_sic_sh_masked,
        clim_nemo_sit_nh, clim_nemo_sit_sh,
        sic_nemo_nh, sic_nemo_sh,
        sit_masked2_nemo_nh, sit_masked2_nemo_sh
    )

theta = np.linspace(0, 2*np.pi, 100)
center, radius = [0.5, 0.5], 0.5
verts = np.vstack([np.sin(theta), np.cos(theta)]).T
circle = mpath.Path(verts * radius + center)

# =======================
# DEFINE  (change here) |
# =======================

times = np.arange(2000,2025)
interp = 'yes'

hdir_obs          = '/Users/dtopal/scratch/projects/obs-data'\
                    '/nasa-sic-v4/nc-files/'
hdir_icedrift     = '/Users/dtopal/scratch/projects/obs-data'\
                    '/ncidc_icedrift/'
ifile_icedrift    = 'NSIDC__SeaIceDrift__monthly__25km__197901-202112__v04.1__'\
                    'UHH-ICDC_fv0.01.nc'
                    
ifile_nasa_nh     = 'seaice_conc_monthly_nh_2000-2024.nc'
ifile_mask_nh     = 'G02202-cdr-ancillary-nh.nc'
ifile_cellarea_nh = 'NSIDC0771_CellArea_PS_N25km_v1.0.nc'

ifile_nasa_sh     = 'seaice_conc_monthly_sh_2000-2024.nc'
ifile_mask_sh     = 'G02202-cdr-ancillary-sh.nc'
ifile_cellarea_sh = 'NSIDC0771_CellArea_PS_S25km_v1.0.nc'

ifile_giomas      = '/Users/dtopal/scratch/projects/'\
                    'obs-data/giomas/giomas_thick/heff.giomas.2000-2024.mon.nc'
                    
ifile_piomas      = '/Users/dtopal/scratch/projects/'\
                    'obs-data/piomas/heff.piomas.2000-2024.mon.nc'

regions = ['pan-Arctic','Central','East Canadian Arctic','Greenland Sea','Barents-Kara','Siberian','Chukchi','Beaufort']
regions_sh = ['Ross','Amundsen','Bellingshausen','Weddell','King-Hakon','East-Antarctica','pan-Antarctic']

# =============================================================================
# PLOT STYLE SETTINGS
# =============================================================================

PLOT_STYLE = {
    'obs_linewidth': 1.3,
    'obs_highlight_linewidth': 2.8,
    'model_linewidth': 2.4,
    'obs_alpha': 0.55,
    'model_alpha': 0.82,
    'obs_highlight_alpha': 0.95,
    'land_color': 'lightgray',
    'ice_edge_color': 'k',
    'model_styles': {
        'eORCA1':   {'color': '#364FC7', 'ls': '-'},    # blue
        'eORCA025': {'color': '#C92A2A', 'ls': '--'},   # red
        'eORCA12':  {'color': '#FD7E14', 'ls': '-.'},   # orange
    },
    'obs_colors': {
        'NASA Team': '#222222',
        'Bootstrap': '#6e6e6e',
        'CDR': '#aaaaaa',
        'NSIDC-mean': 'gray',
        'PIOMAS': '#000000',
        'GIOMAS': '#000000',
    },
    'cmap_sic_climatology': cmocean.cm.ice,
    'cmap_sit_climatology': cmc.roma_r,
    'cmap_sic_difference': cmocean.cm.balance,
    'cmap_sit_difference': cmocean.cm.balance,
}

# =============================================================================
# GLOBAL OBS DIAGNOSTICS
# =============================================================================

def compute_observation_diagnostics_hemisphere(
    sic_products,
    sit,
    carea,
    lon,
    lat,
    times,
    volume_scale=1/1000.0
):
    """
    Compute observation diagnostics for one hemisphere.

    """

    nyr = len(times)
    nmon = 12
    sit = np.asarray(sit)

    # Convert SIC products to numpy and percent if needed
    sic_products_out = {}
    for name, sic in sic_products.items():
        sic = np.asarray(sic).copy()
        if np.nanmax(sic) <= 1.0:
            sic = sic * 100.0
        sic_products_out[name] = sic

    product_names = list(sic_products_out.keys())

    # SIC climatologies
    clim_sic = {name: compute_clim(sic_products_out[name]) for name in product_names}
    clim_prodmean_sic = np.nanmean(np.array(list(clim_sic.values())), axis=0)
    clim_prodmean_sic_masked = np.where(clim_prodmean_sic < 15, np.nan, clim_prodmean_sic)

    # SIT climatology
    clim_sit = compute_clim(sit)

    ny, nx = sit.shape[1], sit.shape[2]
    sit_yrmon = sit.reshape(nyr, nmon, ny, nx)

    sit_masked = np.where(clim_prodmean_sic < 15, np.nan, sit_yrmon)
    sit_masked_nozero = np.where(sit_masked < 0.0, np.nan, sit_masked)

    first_prod = product_names[0]
    clim_sit_masked = ma.masked_where(clim_sic[first_prod] < 15, clim_sit)

    # SIE and SIA
    sie = {name: compute_extent(sic_products_out[name], carea, 15, 1) for name in product_names}
    sia = {name: compute_area(sic_products_out[name], carea, 15, 1) for name in product_names}

    # SIV
    siv = {}
    sivi = {}
    for name in product_names:
        siv[name], sivi[name] = compute_volume(sit, sic_products_out[name], carea)

    siv_prodmean = np.nanmean(np.array(list(siv.values())), axis=0)
    clim_siv_prodmean = compute_clim(siv_prodmean)
    clim_siv_prodmean_masked = ma.masked_where(clim_prodmean_sic < 15, clim_siv_prodmean)
    clim_siv_prodmean_masked[clim_siv_prodmean_masked == 0] = np.nan

    # SIT index
    siti = compute_index(sit)

    # Cycles and anomalies
    cyc_sie = {}
    anom_sie = {}
    cyc_sia = {}
    anom_sia = {}
    cyc_siv = {}
    anom_siv = {}

    for name in product_names:
        cyc_sie[name], anom_sie[name] = compute_cyc_ano(sie[name])
        cyc_sia[name], anom_sia[name] = compute_cyc_ano(sia[name])
        cyc_siv[name], anom_siv[name] = compute_cyc_ano(sivi[name])

        cyc_siv[name] = cyc_siv[name] * volume_scale
        anom_siv[name] = anom_siv[name] * volume_scale

    cyc_sit, anom_sit = compute_cyc_ano(siti)

    return {
        'lon': lon,
        'lat': lat,
        'carea': carea,

        'sic_products': sic_products_out,
        'sit': sit,

        'clim_sic': clim_sic,
        'clim_prodmean_sic': clim_prodmean_sic,
        'clim_prodmean_sic_masked': clim_prodmean_sic_masked,

        'clim_sit': clim_sit,
        'clim_sit_masked': clim_sit_masked,
        'sit_masked': sit_masked,
        'sit_masked_nozero': sit_masked_nozero,

        'sie': sie,
        'sia': sia,
        'siv': siv,
        'sivi': sivi,

        'clim_siv_prodmean': clim_siv_prodmean,
        'clim_siv_prodmean_masked': clim_siv_prodmean_masked,

        'siti': siti,

        'cyc_sie': cyc_sie,
        'anom_sie': anom_sie,
        'cyc_sia': cyc_sia,
        'anom_sia': anom_sia,
        'cyc_siv': cyc_siv,
        'anom_siv': anom_siv,

        'cyc_sit': cyc_sit,
        'anom_sit': anom_sit,
    }

def load_and_compute_observation_diagnostics(
    ifile_giomas,
    ifile_piomas,
    hdir_obs,
    ifile_nasa_nh,
    ifile_mask_nh,
    ifile_cellarea_nh,
    ifile_nasa_sh,
    ifile_mask_sh,
    ifile_cellarea_sh,
    interp,
    times
):
    """
    Load observational products and compute diagnostics for NH and SH.

    Returns
    -------
    obs_nh, obs_sh : dict, dict
    """

    # Thickness observations
    sit_giomas_nh, sit_giomas_sh = read_giomas(ifile_giomas, 0.15, interp)
    sit_piomas = read_piomas(ifile_piomas, 0.15, interp)

    # SIC observations
    lon_nh, lat_nh, carea_nh, sic_nsidc_nh = read_scalar_nsidc(
        hdir_obs + ifile_nasa_nh,
        hdir_obs + ifile_mask_nh,
        hdir_obs + ifile_cellarea_nh
    )
    lon_sh, lat_sh, carea_sh, sic_nsidc_sh = read_scalar_nsidc(
        hdir_obs + ifile_nasa_sh,
        hdir_obs + ifile_mask_sh,
        hdir_obs + ifile_cellarea_sh
    )

    sic_nsidc_nh = np.asarray(sic_nsidc_nh)
    sic_nsidc_sh = np.asarray(sic_nsidc_sh)
    sit_piomas = np.asarray(sit_piomas)
    sit_giomas_nh = np.asarray(sit_giomas_nh)
    sit_giomas_sh = np.asarray(sit_giomas_sh)

    # SIC products
    sic_products_nh = {
        'NASA Team': sic_nsidc_nh[0],
        'Bootstrap': sic_nsidc_nh[1],
        'CDR': sic_nsidc_nh[2],
    }
    sic_products_sh = {
        'NASA Team': sic_nsidc_sh[0],
        'Bootstrap': sic_nsidc_sh[1],
        'CDR': sic_nsidc_sh[2],
    }

    # Thickness products by hemisphere
    # NH: PIOMAS
    obs_nh = compute_observation_diagnostics_hemisphere(
        sic_products=sic_products_nh,
        sit=sit_piomas,
        carea=carea_nh,
        lon=lon_nh,
        lat=lat_nh,
        times=times,
        volume_scale=1/1000.0
    )

    # SH: GIOMAS 
    obs_sh = compute_observation_diagnostics_hemisphere(
        sic_products=sic_products_sh,
        sit=sit_giomas_sh,
        carea=carea_sh,
        lon=lon_sh,
        lat=lat_sh,
        times=times,
        volume_scale=1/1000.0
    )

    return obs_nh, obs_sh

def unpack_obs_for_plotting(obs, hemi_tag):
    """
    Convert dictionary-based obs diagnostics back into familiar variable names.

    Returns
    -------
    dict
    """
    out = {}

    suf = hemi_tag.lower()  # 'nh' or 'sh'

    out[f'lon_{suf}'] = obs['lon']
    out[f'lat_{suf}'] = obs['lat']
    out[f'carea_{suf}'] = obs['carea']

    out[f'sic_nt_{suf}'] = obs['sic_products']['NASA Team']
    out[f'sic_bt_{suf}'] = obs['sic_products']['Bootstrap']
    out[f'sic_cdr_{suf}'] = obs['sic_products']['CDR']

    out[f'clim_nt_sic_{suf}'] = obs['clim_sic']['NASA Team']
    out[f'clim_bt_sic_{suf}'] = obs['clim_sic']['Bootstrap']
    out[f'clim_cdr_sic_{suf}'] = obs['clim_sic']['CDR']
    out[f'clim_prodmean_sic_{suf}'] = obs['clim_prodmean_sic']
    out[f'clim_prodmean_sic_{suf}_masked'] = obs['clim_prodmean_sic_masked']

    out[f'clim_sit_obs_{suf}'] = obs['clim_sit']
    out[f'clim_sit_obs_{suf}_masked'] = obs['clim_sit_masked']
    out[f'sit_obs_{suf}'] = obs['sit']
    out[f'sit_obs_masked_nozero_{suf}'] = obs['sit_masked_nozero']

    out[f'cyc_sie_nt_{suf}'] = obs['cyc_sie']['NASA Team']
    out[f'cyc_sie_bt_{suf}'] = obs['cyc_sie']['Bootstrap']
    out[f'cyc_sie_cdr_{suf}'] = obs['cyc_sie']['CDR']
    out[f'anom_sie_nt_{suf}'] = obs['anom_sie']['NASA Team']
    out[f'anom_sie_bt_{suf}'] = obs['anom_sie']['Bootstrap']
    out[f'anom_sie_cdr_{suf}'] = obs['anom_sie']['CDR']

    out[f'cyc_sia_nt_{suf}'] = obs['cyc_sia']['NASA Team']
    out[f'cyc_sia_bt_{suf}'] = obs['cyc_sia']['Bootstrap']
    out[f'cyc_sia_cdr_{suf}'] = obs['cyc_sia']['CDR']
    out[f'anom_sia_nt_{suf}'] = obs['anom_sia']['NASA Team']
    out[f'anom_sia_bt_{suf}'] = obs['anom_sia']['Bootstrap']
    out[f'anom_sia_cdr_{suf}'] = obs['anom_sia']['CDR']

    out[f'cyc_siv_nt_{suf}'] = obs['cyc_siv']['NASA Team']
    out[f'cyc_siv_bt_{suf}'] = obs['cyc_siv']['Bootstrap']
    out[f'cyc_siv_cdr_{suf}'] = obs['cyc_siv']['CDR']
    out[f'anom_siv_nt_{suf}'] = obs['anom_siv']['NASA Team']
    out[f'anom_siv_bt_{suf}'] = obs['anom_siv']['Bootstrap']
    out[f'anom_siv_cdr_{suf}'] = obs['anom_siv']['CDR']

    out[f'cyc_sit_obs_{suf}'] = obs['cyc_sit']
    out[f'anom_sit_obs_{suf}'] = obs['anom_sit']

    return out

obs_nh, obs_sh = load_and_compute_observation_diagnostics(
    ifile_giomas=ifile_giomas,
    ifile_piomas=ifile_piomas,
    hdir_obs=hdir_obs,
    ifile_nasa_nh=ifile_nasa_nh,
    ifile_mask_nh=ifile_mask_nh,
    ifile_cellarea_nh=ifile_cellarea_nh,
    ifile_nasa_sh=ifile_nasa_sh,
    ifile_mask_sh=ifile_mask_sh,
    ifile_cellarea_sh=ifile_cellarea_sh,
    interp=interp,
    times=times
)

plotvars_nh = unpack_obs_for_plotting(obs_nh, 'nh')
plotvars_sh = unpack_obs_for_plotting(obs_sh, 'sh')

globals().update(plotvars_nh)
globals().update(plotvars_sh)


# =============================================================================
# REGIONAL DIAGNOSTICS
# =============================================================================

def apply_region_mask(data, region, lat, lon, hemisphere, curvlinear='yes'):
    if hemisphere.lower() == 'nh':
        return regionmask_arctic_seaice(data, region, lat, lon, curvlinear)
    elif hemisphere.lower() == 'sh':
        return regionmask_antarctica_seaice(data, region, lat, lon, curvlinear)
    else:
        raise ValueError("hemisphere must be 'nh' or 'sh'")

def build_offshore_mask(cellarea, min_distance_km=100.0):
    """
    Build an offshore mask on the model/obs grid.
    Returns True for cells far enough from land, False near the coast.
    """
    ocean = np.isfinite(cellarea) & (np.asarray(cellarea) > 0)

    # land = not ocean
    land = ~ocean

    # Approximate grid spacing in km from 25 km NSIDC grid
    grid_km = 25.0

    # Distance from every ocean cell to nearest land cell, in grid cells
    dist_cells = ndimage.distance_transform_edt(ocean)

    # Convert to km
    dist_km = dist_cells * grid_km

    offshore_mask = ocean & (dist_km >= min_distance_km)
    return offshore_mask

def compute_regional_diagnostics_single_product(
    sic,
    sit,
    carea,
    lon,
    lat,
    regions,
    nyr,
    nmon=12,
    volume_scale=1/1000.0,
    hemisphere='nh',
    curvlinear='yes'
):
    out = {}

    for region in regions:
        sic_region = apply_region_mask(sic, region, lat, lon, hemisphere, curvlinear)
        sit_region = apply_region_mask(sit, region, lat, lon, hemisphere, curvlinear)

        sie = compute_extent(sic_region, carea, 15, 1)
        sia = compute_area(sic_region, carea, 15, 1)
        siv, sivi = compute_volume(sit_region, sic_region, carea)

        cyc_sie, anom_sie = compute_cyc_ano(sie)
        cyc_sia, anom_sia = compute_cyc_ano(sia)
        cyc_siv, anom_siv = compute_cyc_ano(sivi)

        siti = compute_index(sit_region)
        cyc_sit, anom_sit = compute_cyc_ano(siti)

        out[region] = {
            'sie': sie.reshape(nyr, nmon),
            'sia': sia.reshape(nyr, nmon),
            'sivi': sivi.reshape(nyr, nmon),
            'siti': siti.reshape(nyr, nmon),
            'cyc_sie': cyc_sie,
            'anom_sie': anom_sie.reshape(nyr, nmon),
            'cyc_sia': cyc_sia,
            'anom_sia': anom_sia.reshape(nyr, nmon),
            'cyc_siv': cyc_siv * volume_scale,
            'anom_siv': anom_siv.reshape(nyr, nmon) * volume_scale,
            'cyc_sit': cyc_sit,
            'anom_sit': anom_sit.reshape(nyr, nmon),
        }

    return out

def compute_regional_diagnostics_obs(
    obs,
    regions,
    times,
    hemisphere='nh',
    curvlinear='yes',
    sit_extent_min=None
):
    nyr = len(times)
    nmon = 12

    sit = obs['sit_masked_nozero'].reshape(nyr * nmon, obs['sit'].shape[1], obs['sit'].shape[2])

    out = {}
    for prod_name, sic in obs['sic_products'].items():
        out[prod_name] = compute_regional_diagnostics_single_product(
            sic=sic,
            sit=sit,
            carea=obs['carea'],
            lon=obs['lon'],
            lat=obs['lat'],
            regions=regions,
            nyr=nyr,
            nmon=nmon,
            volume_scale=1/1000.0,
            hemisphere=hemisphere,
            curvlinear=curvlinear
        )

    return out

def compute_regional_diagnostics_model(
    model_diag,
    carea,
    lon,
    lat,
    regions,
    times
):
    nyr = len(times)
    nmon = 12

    return compute_regional_diagnostics_single_product(
        sic=model_diag['sic_nh'] if 'sic_nh' in model_diag else model_diag['sic_sh'],
        sit=model_diag['sit_nh'] if 'sit_nh' in model_diag else model_diag['sit_sh'],
        carea=carea,
        lon=lon,
        lat=lat,
        regions=regions,
        nyr=nyr,
        nmon=nmon,
        volume_scale=1/1000.0
    )

# =============================================================================
# Read eORCA regridded to 0.25 NSIDC grid icemods
# =============================================================================

# eORCA1_ELIC_6
ds_eORCA1_nh = xr.open_dataset('eORCA1_ELIC_6_icemod_nh.nc')
sic_eorca1_nh = ds_eORCA1_nh.siconc
sit_eorca1_nh = ds_eORCA1_nh.sivolu

ds_eORCA1_sh = xr.open_dataset('eORCA1_ELIC_6_icemod_sh.nc')
sic_eorca1_sh = ds_eORCA1_sh.siconc
sit_eorca1_sh = ds_eORCA1_sh.sivolu

# eORCA025_ELIC_4
ds_eORCA025_nh = xr.open_dataset('eORCA025_ELIC_4_icemod_nh.nc')
sic_eorca025_nh = ds_eORCA025_nh.siconc
sit_eorca025_nh = ds_eORCA025_nh.sivolu

ds_eORCA025_sh = xr.open_dataset('eORCA025_ELIC_4_icemod_sh.nc')
sic_eorca025_sh = ds_eORCA025_sh.siconc
sit_eorca025_sh = ds_eORCA025_sh.sivolu

# eORCA12_ELIC_2
ds_eORCA12_nh = xr.open_dataset('eORCA12_ELIC_2_icemod_nh.nc')
sic_eorca12_nh = ds_eORCA12_nh.siconc
sit_eorca12_nh = ds_eORCA12_nh.sivolu

ds_eORCA12_sh = xr.open_dataset('eORCA12_ELIC_2_icemod_sh.nc')
sic_eorca12_sh = ds_eORCA12_sh.siconc
sit_eorca12_sh = ds_eORCA12_sh.sivolu

# =============================================================================
# Compute diagnostics
# =============================================================================

diag_eorca1 = nemo_diagnostics(
    sic_nh=sic_eorca1_nh.values,
    sic_sh=sic_eorca1_sh.values,
    sit_nh=sit_eorca1_nh.values,
    sit_sh=sit_eorca1_sh.values,
    carea_nh=carea_nh,
    carea_sh=carea_sh
)

diag_eorca025 = nemo_diagnostics(
    sic_nh=sic_eorca025_nh.values,
    sic_sh=sic_eorca025_sh.values,
    sit_nh=sit_eorca025_nh.values,
    sit_sh=sit_eorca025_sh.values,
    carea_nh=carea_nh,
    carea_sh=carea_sh
)

diag_eorca12 = nemo_diagnostics(
    sic_nh=sic_eorca12_nh.values,
    sic_sh=sic_eorca12_sh.values,
    sit_nh=sit_eorca12_nh.values,
    sit_sh=sit_eorca12_sh.values,
    carea_nh=carea_nh,
    carea_sh=carea_sh
)


def diag_tuple_to_dict(diag):
    return {
        'cyc_sie_nh': diag[0],
        'anom_sie_nh': diag[1],
        'cyc_sie_sh': diag[2],
        'anom_sie_sh': diag[3],
        'cyc_sia_nh': diag[4],
        'anom_sia_nh': diag[5],
        'cyc_sia_sh': diag[6],
        'anom_sia_sh': diag[7],
        'cyc_siv_nh': diag[8],
        'anom_siv_nh': diag[9],
        'cyc_siv_sh': diag[10],
        'anom_siv_sh': diag[11],
        'cyc_sit_nh': diag[12],
        'anom_sit_nh': diag[13],
        'cyc_sit_sh': diag[14],
        'anom_sit_sh': diag[15],
        'lon_nh': diag[16],
        'lat_nh': diag[17],
        'lon_sh': diag[18],
        'lat_sh': diag[19],
        'clim_sic_nh': diag[20],
        'clim_sic_sh': diag[21],
        'clim_sit_nh': diag[22],
        'clim_sit_sh': diag[23],
        'sic_nh': diag[24],
        'sic_sh': diag[25],
        'sit_nh': diag[26],
        'sit_sh': diag[27],
    }

diag_eorca1   = diag_tuple_to_dict(diag_eorca1)
diag_eorca025 = diag_tuple_to_dict(diag_eorca025)
diag_eorca12  = diag_tuple_to_dict(diag_eorca12)

# =============================================================================
# Compute regional diagnostics
# =============================================================================

# Arctic
obs_regional_nh = compute_regional_diagnostics_obs(
    obs=obs_nh,
    regions=regions,
    times=times,
    hemisphere='nh',
    curvlinear='yes'
)

model_regional_nh = {
    'eORCA1': compute_regional_diagnostics_single_product(
        sic=diag_eorca1['sic_nh'],
        sit=diag_eorca1['sit_nh'],
        carea=obs_nh['carea'],
        lon=obs_nh['lon'],
        lat=obs_nh['lat'],
        regions=regions,
        nyr=len(times),
        nmon=12,
        volume_scale=1/1000.0,
        hemisphere='nh',
        curvlinear='yes'
    ),
    'eORCA025': compute_regional_diagnostics_single_product(
        sic=diag_eorca025['sic_nh'],
        sit=diag_eorca025['sit_nh'],
        carea=obs_nh['carea'],
        lon=obs_nh['lon'],
        lat=obs_nh['lat'],
        regions=regions,
        nyr=len(times),
        nmon=12,
        volume_scale=1/1000.0,
        hemisphere='nh',
        curvlinear='yes'
    ),
    'eORCA12': compute_regional_diagnostics_single_product(
        sic=diag_eorca12['sic_nh'],
        sit=diag_eorca12['sit_nh'],
        carea=obs_nh['carea'],
        lon=obs_nh['lon'],
        lat=obs_nh['lat'],
        regions=regions,
        nyr=len(times),
        nmon=12,
        volume_scale=1/1000.0,
        hemisphere='nh',
        curvlinear='yes'
    ),
}

# Antarctic
obs_regional_sh = compute_regional_diagnostics_obs(
    obs=obs_sh,
    regions=regions_sh,
    times=times,
    hemisphere='sh',
    curvlinear='yes',
    sit_extent_min=0.1
)

model_regional_sh = {
    'eORCA1': compute_regional_diagnostics_single_product(
        sic=diag_eorca1['sic_sh'],
        sit=diag_eorca1['sit_sh'],
        carea=obs_sh['carea'],
        lon=obs_sh['lon'],
        lat=obs_sh['lat'],
        regions=regions_sh,
        nyr=len(times),
        nmon=12,
        volume_scale=1/1000.0,
        hemisphere='sh',
        curvlinear='yes'
    ),
    'eORCA025': compute_regional_diagnostics_single_product(
        sic=diag_eorca025['sic_sh'],
        sit=diag_eorca025['sit_sh'],
        carea=obs_sh['carea'],
        lon=obs_sh['lon'],
        lat=obs_sh['lat'],
        regions=regions_sh,
        nyr=len(times),
        nmon=12,
        volume_scale=1/1000.0,
        hemisphere='sh',
        curvlinear='yes'
    ),
    'eORCA12': compute_regional_diagnostics_single_product(
        sic=diag_eorca12['sic_sh'],
        sit=diag_eorca12['sit_sh'],
        carea=obs_sh['carea'],
        lon=obs_sh['lon'],
        lat=obs_sh['lat'],
        regions=regions_sh,
        nyr=len(times),
        nmon=12,
        volume_scale=1/1000.0,
        hemisphere='sh',
        curvlinear='yes'
    ),
}

months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# Extent observations
obs_sie = {
    'NASA Team': obs_nh['cyc_sie']['NASA Team'],
    'Bootstrap': obs_nh['cyc_sie']['Bootstrap'],
    'CDR': obs_nh['cyc_sie']['CDR'],
}
obs_sie_anom = {
    'NASA Team': obs_nh['anom_sie']['NASA Team'],
    'Bootstrap': obs_nh['anom_sie']['Bootstrap'],
    'CDR': obs_nh['anom_sie']['CDR'],
}

# Volume observations
obs_siv = {
    'NASA Team': obs_nh['cyc_siv']['NASA Team'],
    'Bootstrap': obs_nh['cyc_siv']['Bootstrap'],
    'CDR': obs_nh['cyc_siv']['CDR'],
}
obs_siv_anom = {
    'NASA Team': obs_nh['anom_siv']['NASA Team'],
    'Bootstrap': obs_nh['anom_siv']['Bootstrap'],
    'CDR': obs_nh['anom_siv']['CDR'],
}

# Thickness observations
obs_sit = {
    'PIOMAS': obs_nh['cyc_sit']
}
obs_sit_anom = {
    'PIOMAS': obs_nh['anom_sit']
}

obs_sie_sh = {
    'NASA Team': obs_sh['cyc_sie']['NASA Team'],
    'Bootstrap': obs_sh['cyc_sie']['Bootstrap'],
    'CDR': obs_sh['cyc_sie']['CDR'],
}
obs_sie_anom_sh = {
    'NASA Team': obs_sh['anom_sie']['NASA Team'],
    'Bootstrap': obs_sh['anom_sie']['Bootstrap'],
    'CDR': obs_sh['anom_sie']['CDR'],
}

obs_siv_sh = {
    'NASA Team': obs_sh['cyc_siv']['NASA Team'],
    'Bootstrap': obs_sh['cyc_siv']['Bootstrap'],
    'CDR': obs_sh['cyc_siv']['CDR'],
}
obs_siv_anom_sh = {
    'NASA Team': obs_sh['anom_siv']['NASA Team'],
    'Bootstrap': obs_sh['anom_siv']['Bootstrap'],
    'CDR': obs_sh['anom_siv']['CDR'],
}

obs_sit_sh = {
    'GIOMAS': obs_sh['cyc_sit']
}
obs_sit_anom_sh = {
    'GIOMAS': obs_sh['anom_sit']
}

def build_basin_model_plot_dict(diag_eorca1, diag_eorca025, diag_eorca12, hemisphere='nh'):
    suf = hemisphere.lower()

    return {
        'eORCA1': {
            'cyc_sie': diag_eorca1[f'cyc_sie_{suf}'],
            'anom_sie': diag_eorca1[f'anom_sie_{suf}'],
            'cyc_siv': diag_eorca1[f'cyc_siv_{suf}'] / 1000.0,
            'anom_siv': diag_eorca1[f'anom_siv_{suf}'] / 1000.0,
            'cyc_sit': diag_eorca1[f'cyc_sit_{suf}'],
            'anom_sit': diag_eorca1[f'anom_sit_{suf}'],
        },
        'eORCA025': {
            'cyc_sie': diag_eorca025[f'cyc_sie_{suf}'],
            'anom_sie': diag_eorca025[f'anom_sie_{suf}'],
            'cyc_siv': diag_eorca025[f'cyc_siv_{suf}'] / 1000.0,
            'anom_siv': diag_eorca025[f'anom_siv_{suf}'] / 1000.0,
            'cyc_sit': diag_eorca025[f'cyc_sit_{suf}'],
            'anom_sit': diag_eorca025[f'anom_sit_{suf}'],
        },
        'eORCA12': {
            'cyc_sie': diag_eorca12[f'cyc_sie_{suf}'],
            'anom_sie': diag_eorca12[f'anom_sie_{suf}'],
            'cyc_siv': diag_eorca12[f'cyc_siv_{suf}'] / 1000.0,
            'anom_siv': diag_eorca12[f'anom_siv_{suf}'] / 1000.0,
            'cyc_sit': diag_eorca12[f'cyc_sit_{suf}'],
            'anom_sit': diag_eorca12[f'anom_sit_{suf}'],
        }
    }

models = build_basin_model_plot_dict(diag_eorca1, diag_eorca025, diag_eorca12, hemisphere='nh')
models_sh = build_basin_model_plot_dict(diag_eorca1, diag_eorca025, diag_eorca12, hemisphere='sh')

# =============================================================================
# Regional plotting helpers
# =============================================================================

def get_obs_regional_metric(obs_regional, region, metric):
    return {
        'NASA Team': obs_regional['NASA Team'][region][metric],
        'Bootstrap': obs_regional['Bootstrap'][region][metric],
        'CDR': obs_regional['CDR'][region][metric],
    }


def get_model_regional_metric(model_regional, region, metric):
    return {
        'eORCA1': {metric: model_regional['eORCA1'][region][metric]},
        'eORCA025': {metric: model_regional['eORCA025'][region][metric]},
        'eORCA12': {metric: model_regional['eORCA12'][region][metric]},
    }

# =============================================================================
# Plot helper block start
# =============================================================================

mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 13,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'axes.linewidth': 0.8,
    'figure.dpi': 140,
    'savefig.dpi': 400,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
})

months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# Color / linestyle settings controlled from PLOT_STYLE 
MODEL_STYLES = PLOT_STYLE['model_styles']
OBS_COLORS = PLOT_STYLE['obs_colors']


def setup_axis(ax, title, ylabel, x_is_month=False, years=None, panel_label=None):
    ax.set_title(title, loc='center', fontweight='bold')

    if panel_label is not None:
        ax.text(
            0.01, 1.02, f'{panel_label}',
            transform=ax.transAxes,
            ha='left', va='bottom',
            fontweight='bold'
        )

    ax.set_ylabel(ylabel)
    ax.grid(True, which='major', alpha=0.22, linewidth=0.7)
    ax.grid(True, which='minor', alpha=0.10, linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if x_is_month:
        ax.set_xlim(-0.3, 11.3)
        ax.set_xticks(np.arange(12))
        ax.set_xticklabels(months)
    else:
        if years is not None:
            ax.set_xlim(years[0], years[-1])
            ax.xaxis.set_major_locator(MultipleLocator(5))
            ax.xaxis.set_minor_locator(MultipleLocator(1))
        else:
            ax.xaxis.set_minor_locator(AutoMinorLocator())


def plot_obs_lines(ax, x, obs_dict, mean_line=True, alpha_lines=None, linewidth=None, highlight_label='NSIDC-mean'):
    """Plot observational products as individual dimmed lines plus an optional thick mean."""
    arr = np.array(list(obs_dict.values()))

    if alpha_lines is None:
        alpha_lines = PLOT_STYLE['obs_alpha']
    if linewidth is None:
        linewidth = PLOT_STYLE['obs_linewidth']

    for name, y in obs_dict.items():
        ax.plot(
            x, y,
            color=OBS_COLORS.get(name, '0.3'),
            linewidth=linewidth,
            alpha=alpha_lines,
            zorder=2,
            label=name
        )

    if mean_line and arr.ndim >= 2:
        obs_mean = np.nanmean(arr, axis=0)
        ax.plot(
            x, obs_mean,
            color=OBS_COLORS.get(highlight_label, 'black'),
            linewidth=PLOT_STYLE['obs_highlight_linewidth'],
            alpha=PLOT_STYLE['obs_highlight_alpha'],
            zorder=3,
            label=highlight_label
        )


def plot_models(ax, x, model_dict, key, alpha=None, lw=None):
    if alpha is None:
        alpha = PLOT_STYLE['model_alpha']
    if lw is None:
        lw = PLOT_STYLE['model_linewidth']

    for name, m in model_dict.items():
        style = MODEL_STYLES[name]
        ax.plot(
            x, m[key],
            color=style['color'],
            linestyle=style['ls'],
            linewidth=lw,
            alpha=alpha,
            label=name,
            zorder=4
        )


def add_shared_legend(fig, axes, bbox_y=0.02):
    handles_all, labels_all = [], []
    for ax in np.ravel(axes):
        h, l = ax.get_legend_handles_labels()
        handles_all.extend(h)
        labels_all.extend(l)

    seen = {}
    for h, l in zip(handles_all, labels_all):
        if l not in seen:
            seen[l] = h

    label_map = {
        'NASA Team': 'NASA Team',
        'Bootstrap': 'Bootstrap',
        'CDR': 'CDR',
        'NSIDC-mean': 'NSIDC-mean',
        'eORCA1': '1°',
        'eORCA025': '1/4°',
        'eORCA12': '1/12°',
        'PIOMAS': 'PIOMAS',
        'GIOMAS': 'GIOMAS',
    }

    key_order = [
        'NASA Team',
        'Bootstrap',
        'CDR',
        'NSIDC-mean',
        'eORCA1',
        'eORCA025',
        'eORCA12',
        'PIOMAS',
        'GIOMAS',
    ]

    legend_handles = [seen[k] for k in key_order if k in seen]
    legend_labels = [label_map[k] for k in key_order if k in seen]

    fig.legend(
        legend_handles,
        legend_labels,
        ncol=4,
        loc='lower center',
        frameon=False,
        bbox_to_anchor=(0.5, bbox_y),
        handlelength=3.0,
        columnspacing=1.4
    )


def make_basin_climatology_figure(hemisphere_name, models, obs_sie, obs_siv, obs_sit,
                                  fname='fig_basin_climatologies.png'):
    xmon = np.arange(12)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    fig.subplots_adjust(bottom=0.22, wspace=0.28)

    ax = axes[0]
    plot_obs_lines(ax, xmon, obs_sie, mean_line=True)
    plot_models(ax, xmon, models, 'cyc_sie')
    setup_axis(ax, 'Sea-ice extent climatology',
               r'Extent [million km$^2$]', x_is_month=True, panel_label='a')

    ax = axes[1]
    plot_obs_lines(ax, xmon, obs_siv, mean_line=True)
    plot_models(ax, xmon, models, 'cyc_siv')
    setup_axis(ax, 'Sea-ice volume climatology',
               r'Volume [$10^3$ km$^3$]', x_is_month=True, panel_label='b')

    ax = axes[2]
    plot_obs_lines(ax, xmon, obs_sit, mean_line=False)
    plot_models(ax, xmon, models, 'cyc_sit')
    setup_axis(ax, 'Sea-ice thickness climatology',
               r'Thickness [m]', x_is_month=True, panel_label='c')

    add_shared_legend(fig, axes, bbox_y=0.03)
    fig.savefig(fname)
    plt.close(fig)


def make_basin_anomaly_figure(hemisphere_name, times, models,
                              obs_sie_anom, obs_siv_anom, obs_sit_anom,
                              fname='fig_basin_anomalies.png'):
    years = np.asarray(times)
    march = 2
    sept = 8

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0))
    fig.subplots_adjust(bottom=0.16, hspace=0.32, wspace=0.28)

    ax = axes[0, 0]
    plot_obs_lines(ax, years, {k: v[:, march] for k, v in obs_sie_anom.items()}, mean_line=True)
    plot_models(ax, years, {k: {'anom_sie': v['anom_sie'][:, march]} for k, v in models.items()}, 'anom_sie')
    setup_axis(ax, 'March extent anomaly',
               r'Extent anomaly [million km$^2$]', years=years, panel_label='a')

    ax = axes[0, 1]
    plot_obs_lines(ax, years, {k: v[:, march] for k, v in obs_siv_anom.items()}, mean_line=True)
    plot_models(ax, years, {k: {'anom_siv': v['anom_siv'][:, march]} for k, v in models.items()}, 'anom_siv')
    setup_axis(ax, 'March volume anomaly',
               r'Volume anomaly [$10^3$ km$^3$]', years=years, panel_label='b')

    ax = axes[0, 2]
    plot_obs_lines(ax, years, {k: v[:, march] for k, v in obs_sit_anom.items()}, mean_line=False)
    plot_models(ax, years, {k: {'anom_sit': v['anom_sit'][:, march]} for k, v in models.items()}, 'anom_sit')
    setup_axis(ax, 'March thickness anomaly',
               r'Thickness anomaly [m]', years=years, panel_label='c')

    ax = axes[1, 0]
    plot_obs_lines(ax, years, {k: v[:, sept] for k, v in obs_sie_anom.items()}, mean_line=True)
    plot_models(ax, years, {k: {'anom_sie': v['anom_sie'][:, sept]} for k, v in models.items()}, 'anom_sie')
    setup_axis(ax, 'September extent anomaly',
               r'Extent anomaly [million km$^2$]', years=years, panel_label='d')

    ax = axes[1, 1]
    plot_obs_lines(ax, years, {k: v[:, sept] for k, v in obs_siv_anom.items()}, mean_line=True)
    plot_models(ax, years, {k: {'anom_siv': v['anom_siv'][:, sept]} for k, v in models.items()}, 'anom_siv')
    setup_axis(ax, 'September volume anomaly',
               r'Volume anomaly [$10^3$ km$^3$]', years=years, panel_label='e')

    ax = axes[1, 2]
    plot_obs_lines(ax, years, {k: v[:, sept] for k, v in obs_sit_anom.items()}, mean_line=False)
    plot_models(ax, years, {k: {'anom_sit': v['anom_sit'][:, sept]} for k, v in models.items()}, 'anom_sit')
    setup_axis(ax, 'September thickness anomaly',
               r'Thickness anomaly [m]', years=years, panel_label='f')

    add_shared_legend(fig, axes, bbox_y=0.02)
    fig.savefig(fname)
    plt.close(fig)


def make_multi_region_metric_climatology_figure(
    regions,
    obs_regional,
    model_regional,
    metric,
    ylabel,
    title,
    fname=None,
    region_title_map=None,
    obs_label_override=None
):
    nreg = len(regions)
    ncols = 2
    nrows = int(np.ceil(nreg / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(14.5, 3.6 * nrows), squeeze=False)
    fig.subplots_adjust(bottom=0.12, hspace=0.35, wspace=0.22)
    xmon = np.arange(12)
    panel_letters = list('abcdefghijklmnopqrstuvwxyz')

    for i, region in enumerate(regions):
        ax = axes.flat[i]
        obs = get_obs_regional_metric(obs_regional, region, metric)
        mod = get_model_regional_metric(model_regional, region, metric)

        if metric == 'cyc_sit' or metric == 'cyc_siv':
            obs_values = np.array(list(obs.values()), dtype=float)
            obs_label = obs_label_override if obs_label_override is not None else 'PIOMAS'
            obs_plot = {obs_label: np.nanmean(obs_values, axis=0)}
            plot_obs_lines(ax, xmon, obs_plot, mean_line=False, alpha_lines=1.0,linewidth=2.5)
        else:
            plot_obs_lines(ax, xmon, obs, mean_line=True)

        plot_models(ax, xmon, mod, metric)
        panel_title = region_title_map.get(region, region) if region_title_map is not None else region
        setup_axis(ax, f'{panel_title}', ylabel, x_is_month=True, panel_label=panel_letters[i])

    for j in range(nreg, nrows * ncols):
        axes.flat[j].axis('off')

    add_shared_legend(fig, axes, bbox_y=0.02)

    if fname is None:
        fname = title.lower().replace(' ', '_') + '.png'

    fig.savefig(fname)
    plt.close(fig)


def make_multi_region_metric_anomaly_figure(
    regions,
    obs_regional,
    model_regional,
    metric,
    month_idx,
    times,
    ylabel,
    title,
    fname=None
):
    nreg = len(regions)
    ncols = 2
    nrows = int(np.ceil(nreg / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(14.5, 3.6 * nrows), squeeze=False)
    fig.subplots_adjust(bottom=0.12, hspace=0.35, wspace=0.22)
    years = np.asarray(times)
    panel_letters = list('abcdefghijklmnopqrstuvwxyz')

    anom_key = metric.replace('cyc_', 'anom_')

    for i, region in enumerate(regions):
        ax = axes.flat[i]
        obs = {k: v[region][anom_key][:, month_idx] for k, v in obs_regional.items()}
        mod = {k: {anom_key: v[region][anom_key][:, month_idx]} for k, v in model_regional.items()}
        plot_obs_lines(ax, years, obs, mean_line=True)
        plot_models(ax, years, mod, anom_key)
        setup_axis(ax, f'{region}', ylabel, years=years, panel_label=panel_letters[i])

    for j in range(nreg, nrows * ncols):
        axes.flat[j].axis('off')

    add_shared_legend(fig, axes, bbox_y=0.02)

    if fname is None:
        fname = title.lower().replace(' ', '_') + '.png'

    fig.savefig(fname)
    plt.close(fig)

# =============================================================================
# CALL FIGURES
# =============================================================================

# Basin-scale climatology and anomaly plots
make_basin_climatology_figure(
    hemisphere_name='Arctic',
    models=models,
    obs_sie=obs_sie,
    obs_siv=obs_siv,
    obs_sit=obs_sit,
    fname='Fig1_arctic_climatologies.png'
)

make_basin_anomaly_figure(
    hemisphere_name='Arctic',
    times=times,
    models=models,
    obs_sie_anom=obs_sie_anom,
    obs_siv_anom=obs_siv_anom,
    obs_sit_anom=obs_sit_anom,
    fname='Fig2_arctic_anomalies.png'
)

make_basin_climatology_figure(
    hemisphere_name='Antarctic',
    models=models_sh,
    obs_sie=obs_sie_sh,
    obs_siv=obs_siv_sh,
    obs_sit=obs_sit_sh,
    fname='Fig3_antarctic_climatologies.png'
)

make_basin_anomaly_figure(
    hemisphere_name='Antarctic',
    times=times,
    models=models_sh,
    obs_sie_anom=obs_sie_anom_sh,
    obs_siv_anom=obs_siv_anom_sh,
    obs_sit_anom=obs_sit_anom_sh,
    fname='Fig4_antarctic_anomalies.png'
)

# Multi-region climatology plots
make_multi_region_metric_climatology_figure(
    regions=regions,
    obs_regional=obs_regional_nh,
    model_regional=model_regional_nh,
    metric='cyc_sie',
    ylabel=r'Extent [million km$^2$]',
    title='Arctic regional extent climatology',
    fname='Fig5_arctic_regional_sie_climatology.png'
)

make_multi_region_metric_climatology_figure(
    regions=regions,
    obs_regional=obs_regional_nh,
    model_regional=model_regional_nh,
    metric='cyc_siv',
    ylabel=r'Volume [$10^3$ km$^3$]',
    title='Arctic regional volume climatology',
    fname='Fig6_arctic_regional_siv_climatology.png',
    obs_label_override='PIOMAS'
)

make_multi_region_metric_climatology_figure(
    regions=regions,
    obs_regional=obs_regional_nh,
    model_regional=model_regional_nh,
    metric='cyc_sit',
    ylabel=r'Thickness [m]',
    title='Arctic regional thickness climatology',
    fname='Fig7_arctic_regional_sit_climatology.png',
    region_title_map={
        'Central': 'Central',
        'East Canadian Arctic': 'East Canadian Arctic',
        'Greenland Sea': 'Greenland Sea',
        'Barents-Kara': 'Barents-Kara',
        'Siberian': 'Siberian',
        'Chukchi': 'Chukchi',
        'Beaufort': 'Beaufort',
        'pan-Arctic': 'pan-Arctic'
    },
    obs_label_override='PIOMAS'
)

make_multi_region_metric_climatology_figure(
    regions=regions_sh,
    obs_regional=obs_regional_sh,
    model_regional=model_regional_sh,
    metric='cyc_sie',
    ylabel=r'Extent [million km$^2$]',
    title='Antarctic regional extent climatology',
    fname='Fig8_antarctic_regional_sie_climatology.png'
)

make_multi_region_metric_climatology_figure(
    regions=regions_sh,
    obs_regional=obs_regional_sh,
    model_regional=model_regional_sh,
    metric='cyc_siv',
    ylabel=r'Volume [$10^3$ km$^3$]',
    title='Antarctic regional volume climatology',
    fname='Fig9_antarctic_regional_siv_climatology.png',
    obs_label_override='GIOMAS'
)

make_multi_region_metric_climatology_figure(
    regions=regions_sh,
    obs_regional=obs_regional_sh,
    model_regional=model_regional_sh,
    metric='cyc_sit',
    ylabel=r'Thickness [m]',
    title='Antarctic regional thickness climatology',
    fname='Fig10_antarctic_regional_sit_climatology.png',
    obs_label_override='GIOMAS'
)

# Multi-region anomaly plots for March and September
make_multi_region_metric_anomaly_figure(
    regions=regions,
    obs_regional=obs_regional_nh,
    model_regional=model_regional_nh,
    metric='cyc_sie',
    month_idx=2,
    times=times,
    ylabel=r'Extent anomaly [million km$^2$]',
    title='Arctic March regional extent anomaly',
    fname='Fig11_arctic_regional_sie_anom_march.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions,
    obs_regional=obs_regional_nh,
    model_regional=model_regional_nh,
    metric='cyc_siv',
    month_idx=2,
    times=times,
    ylabel=r'Volume anomaly [$10^3$ km$^3$]',
    title='Arctic March regional volume anomaly',
    fname='Fig12_arctic_regional_siv_anom_march.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions,
    obs_regional=obs_regional_nh,
    model_regional=model_regional_nh,
    metric='cyc_sit',
    month_idx=2,
    times=times,
    ylabel=r'Thickness anomaly [m]',
    title='Arctic March regional thickness anomaly',
    fname='Fig13_arctic_regional_sit_anom_march.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions,
    obs_regional=obs_regional_nh,
    model_regional=model_regional_nh,
    metric='cyc_sie',
    month_idx=8,
    times=times,
    ylabel=r'Extent anomaly [million km$^2$]',
    title='Arctic September regional extent anomaly',
    fname='Fig14_arctic_regional_sie_anom_september.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions,
    obs_regional=obs_regional_nh,
    model_regional=model_regional_nh,
    metric='cyc_siv',
    month_idx=8,
    times=times,
    ylabel=r'Volume anomaly [$10^3$ km$^3$]',
    title='Arctic September regional volume anomaly',
    fname='Fig15_arctic_regional_siv_anom_september.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions,
    obs_regional=obs_regional_nh,
    model_regional=model_regional_nh,
    metric='cyc_sit',
    month_idx=8,
    times=times,
    ylabel=r'Thickness anomaly [m]',
    title='Arctic September regional thickness anomaly',
    fname='Fig16_arctic_regional_sit_anom_september.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions_sh,
    obs_regional=obs_regional_sh,
    model_regional=model_regional_sh,
    metric='cyc_sie',
    month_idx=2,
    times=times,
    ylabel=r'Extent anomaly [million km$^2$]',
    title='Antarctic March regional extent anomaly',
    fname='Fig17_antarctic_regional_sie_anom_march.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions_sh,
    obs_regional=obs_regional_sh,
    model_regional=model_regional_sh,
    metric='cyc_siv',
    month_idx=2,
    times=times,
    ylabel=r'Volume anomaly [$10^3$ km$^3$]',
    title='Antarctic March regional volume anomaly',
    fname='Fig18_antarctic_regional_siv_anom_march.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions_sh,
    obs_regional=obs_regional_sh,
    model_regional=model_regional_sh,
    metric='cyc_sit',
    month_idx=2,
    times=times,
    ylabel=r'Thickness anomaly [m]',
    title='Antarctic March regional thickness anomaly',
    fname='Fig19_antarctic_regional_sit_anom_march.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions_sh,
    obs_regional=obs_regional_sh,
    model_regional=model_regional_sh,
    metric='cyc_sie',
    month_idx=8,
    times=times,
    ylabel=r'Extent anomaly [million km$^2$]',
    title='Antarctic September regional extent anomaly',
    fname='Fig20_antarctic_regional_sie_anom_september.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions_sh,
    obs_regional=obs_regional_sh,
    model_regional=model_regional_sh,
    metric='cyc_siv',
    month_idx=8,
    times=times,
    ylabel=r'Volume anomaly [$10^3$ km$^3$]',
    title='Antarctic September regional volume anomaly',
    fname='Fig21_antarctic_regional_siv_anom_september.png'
)

make_multi_region_metric_anomaly_figure(
    regions=regions_sh,
    obs_regional=obs_regional_sh,
    model_regional=model_regional_sh,
    metric='cyc_sit',
    month_idx=8,
    times=times,
    ylabel=r'Thickness anomaly [m]',
    title='Antarctic September regional thickness anomaly',
    fname='Fig22_antarctic_regional_sit_anom_september.png'
)

# =============================================================================
# Figures for the Main Text
# =============================================================================

from matplotlib import colors as cols
class MidpointNormalize(colors.Normalize):
	"""
	Normalise the colorbar so that diverging bars work there way either side from a prescribed midpoint value)

	e.g. im=ax1.imshow(array, norm=MidpointNormalize(midpoint=0.,vmin=-100, vmax=100))
	"""
	def __init__(self, vmin=None, vmax=None, midpoint=None, clip=False):
		self.midpoint = midpoint
		cols.Normalize.__init__(self, vmin, vmax, clip)

	def __call__(self, value, clip=None):
		# I'm ignoring masked values and all kinds of edge cases to make a
		# simple example...
		x, y = [self.vmin, self.midpoint, self.vmax], [0, 0.5, 1]
		return np.ma.masked_array(np.interp(value, x, y), np.isnan(value))

def create_subplot_polar_panel_contourf(
    ax, fig, lon, lat, data, sic_for_edge, month_title,
    hemisphere='nh',
    levels=None,
    cmap=None,
    cbar_label=None,
    landcolor='lightgray',
    show_cbar=False,
    edge_level=15.0,
    edge_color=PLOT_STYLE['ice_edge_color'],
    edge_lw=1.5,
    midpoint=None
):
    """
    Draw one polar spatial climatology panel using contourf and overlay
    the 15% SIC contour.
    """

    ax.set_boundary(circle, transform=ax.transAxes)

    if levels is None:
        raise ValueError("Please provide contour levels.")

    # Midpoint normalization if requested
    norm = None
    if midpoint is not None:
        norm = MidpointNormalize(
            vmin=np.min(levels),
            vmax=np.max(levels),
            midpoint=midpoint
        )

    cf = ax.contourf(
        lon, lat, data,
        levels=levels,
        cmap=cmap,
        norm=norm,
        transform=ccrs.PlateCarree(),
        transform_first=True,
        extend='both',
        zorder=3
    )

    # 15% sea-ice edge from SIC
    ax.contour(
        lon, lat, sic_for_edge,
        levels=[edge_level],
        colors=edge_color,
        linewidths=edge_lw,
        transform=ccrs.PlateCarree(),
        transform_first=True,
        zorder=6
    )

    ax.set_title(month_title, fontsize=11)

    if hemisphere.lower() == 'nh':
        ax.set_extent([0, 359, 60, 90], crs=ccrs.PlateCarree())
    else:
        ax.set_extent([0, 359, -50, -90], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, color=landcolor, zorder=4)
    ax.coastlines(resolution='10m', linewidth=0.5, zorder=5)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        zorder=2,
        linewidth=0.8,
        color='gray',
        alpha=0.4,
        linestyle='-'
    )

    if hemisphere.lower() == 'nh':
        gl.ylocator = mticker.FixedLocator([60, 70, 80, 90])
    else:
        gl.ylocator = mticker.FixedLocator([-60, -70, -80, -90])

    if show_cbar:
        cbar = fig.colorbar(
            cf, ax=ax,
            orientation='vertical',
            shrink=1,
            aspect=24,
            pad=0.05
        )
        if cbar_label is not None:
            cbar.set_label(cbar_label)
        cbar.ax.tick_params(labelsize=8)

    return cf

def make_two_panel_basin_climatology_figure(
    models,
    obs_sie,
    obs_siv,
    fname,
    main_title=None,
    obs_volume_label='PIOMAS'
):
    """
    Two-panel climatology figure:
    left = SIE climatology
    right = SIV climatology

    SIE observations:
        NASA Team, Bootstrap, CDR, and NSIDC-mean.

    SIV observations:
        Uses a single thickness-derived observational product:
        PIOMAS for the Arctic, GIOMAS for the Antarctic.
    """

    xmon = np.arange(12)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.subplots_adjust(bottom=0.24, wspace=0.28, top=0.86)

    # SIE
    ax = axes[0]
    plot_obs_lines(
        ax,
        xmon,
        obs_sie,
        mean_line=True,
        highlight_label='NSIDC-mean'
    )
    plot_models(ax, xmon, models, 'cyc_sie')
    setup_axis(
        ax,
        'Sea ice extent climatology',
        r'Extent [million km$^2$]',
        x_is_month=True,
        panel_label='a'
    )

    # SIV
    ax = axes[1]

    obs_siv_mean = np.nanmean(np.array(list(obs_siv.values()), dtype=float), axis=0)

    plot_obs_lines(
        ax,
        xmon,
        {obs_volume_label: obs_siv_mean},
        mean_line=False,
        alpha_lines=1.0,
        linewidth=PLOT_STYLE['obs_highlight_linewidth']
    )

    plot_models(ax, xmon, models, 'cyc_siv')
    setup_axis(
        ax,
        'Sea ice volume climatology',
        r'Volume [$10^3$ km$^3$]',
        x_is_month=True,
        panel_label='b'
    )

    add_shared_legend(fig, axes, bbox_y=0.04)

    if main_title is not None:
        fig.suptitle(main_title, y=0.97, fontsize=14)

    fig.savefig(fname)
    plt.show()
    plt.close(fig)
 
# =============================================================================
# MODEL-MINUS-OBS differences in SIC and SIT
# =============================================================================

def _prepare_outer_ice_edge_field(sic2d, thresh=15.0):
    """
    Build a clean binary ice mask for plotting only the outer ice edge.
    """
    ice = np.asarray(sic2d, dtype=float) >= thresh

    # Fill holes inside the ice pack
    ice_filled = ndimage.binary_fill_holes(ice)

    return ice_filled.astype(float)

def make_spatial_bias_3x4_figure(
    diag_eorca1,
    diag_eorca025,
    diag_eorca12,
    obs,
    hemisphere='nh',
    fname='spatial_bias_3x4.png',
    sic_obs_product='CDR',
    sic_bias_levels=None,
    sit_bias_levels=None,
    sic_bias_cmap=PLOT_STYLE['cmap_sic_difference'],
    sit_bias_cmap=PLOT_STYLE['cmap_sit_difference']
):
    """
    3 x 4 spatial bias figure (model minus obs).

    Columns:
        1 1°
        2 1/4°
        3 1/12°

    Rows:
        1 Sep SIC bias
        2 Sep SIT bias
        3 Mar SIC bias
        4 Mar SIT bias
    """

    proj = ccrs.NorthPolarStereo() if hemisphere.lower() == 'nh' else ccrs.SouthPolarStereo()
    suf = hemisphere.lower()

    col_titles_sic = ['1°', '1/4°', '1/12°']
    col_titles_sit = ['1°', '1/4°', '1/12°']

    if sic_bias_levels is None:
        sic_bias_levels = np.arange(-100, 110, 10)

    if sit_bias_levels is None:
        sit_bias_levels = np.arange(-1.6, 1.65, 0.05) if suf == 'nh' else np.arange(-1, 1.05, 0.05)

    # ------------------------------------------------------------------
    # Climatologies
    # ------------------------------------------------------------------
    if suf == 'nh':
        clim_sic_1  = compute_clim(diag_eorca1['sic_nh'])
        clim_sic_25 = compute_clim(diag_eorca025['sic_nh'])
        clim_sic_12 = compute_clim(diag_eorca12['sic_nh'])

        clim_sit_1  = compute_clim(diag_eorca1['sit_nh'])
        clim_sit_25 = compute_clim(diag_eorca025['sit_nh'])
        clim_sit_12 = compute_clim(diag_eorca12['sit_nh'])
    else:
        clim_sic_1  = compute_clim(diag_eorca1['sic_sh'])
        clim_sic_25 = compute_clim(diag_eorca025['sic_sh'])
        clim_sic_12 = compute_clim(diag_eorca12['sic_sh'])

        clim_sit_1  = compute_clim(diag_eorca1['sit_sh'])
        clim_sit_25 = compute_clim(diag_eorca025['sit_sh'])
        clim_sit_12 = compute_clim(diag_eorca12['sit_sh'])

    clim_sic_obs = obs['clim_sic'][sic_obs_product]
    clim_sit_obs = obs['clim_sit']

    lon = obs['lon']
    lat = obs['lat']

    sep = 8
    mar = 2
    ice_edge_thresh = 15.0

    def _mask_outside_outer_ice_edge(bias, model_sic, obs_sic, thresh=15.0):
        """
        Keep bias only where either product has ice (inside the more equatorward
        of the two 15% ice edges). Mask outside with NaN.
        """
        model_ice = np.asarray(model_sic) >= thresh
        obs_ice   = np.asarray(obs_sic) >= thresh

        # Union = region inside whichever edge is more equatorward
        inside_outer_edge = model_ice | obs_ice

        out = np.array(bias, dtype=float, copy=True)
        out[~inside_outer_edge] = np.nan
        return out

    # ------------------------------------------------------------------
    # Monthly SIC fields
    # ------------------------------------------------------------------
    sic_mod_sep = [clim_sic_1[sep], clim_sic_25[sep], clim_sic_12[sep]]
    sic_mod_mar = [clim_sic_1[mar], clim_sic_25[mar], clim_sic_12[mar]]

    sic_obs_sep = clim_sic_obs[sep]
    sic_obs_mar = clim_sic_obs[mar]

    # SIC biases first
    sic_bias_sep = [m - sic_obs_sep for m in sic_mod_sep]
    sic_bias_mar = [m - sic_obs_mar for m in sic_mod_mar]

    # Then mask outside the more equatorward of model/obs ice edges
    sic_bias_sep = [
        _mask_outside_outer_ice_edge(sic_bias_sep[i], sic_mod_sep[i], sic_obs_sep, thresh=ice_edge_thresh)
        for i in range(3)
    ]
    sic_bias_mar = [
        _mask_outside_outer_ice_edge(sic_bias_mar[i], sic_mod_mar[i], sic_obs_mar, thresh=ice_edge_thresh)
        for i in range(3)
    ]

    # ------------------------------------------------------------------
    # Monthly SIT fields
    # ------------------------------------------------------------------
    
    sit_mod_sep_raw = [clim_sit_1[sep], clim_sit_25[sep], clim_sit_12[sep]]
    sit_mod_mar_raw = [clim_sit_1[mar], clim_sit_25[mar], clim_sit_12[mar]]

    sit_obs_sep_raw = clim_sit_obs[sep]
    sit_obs_mar_raw = clim_sit_obs[mar]


    sit_bias_sep = []
    sit_bias_mar = []

    for i in range(3):
        domain_sep = (sic_mod_sep[i] >= ice_edge_thresh) | (sic_obs_sep >= ice_edge_thresh)
        mod_sep = np.where(sic_mod_sep[i] >= ice_edge_thresh, sit_mod_sep_raw[i], 0.0)
        obs_sep = np.where(sic_obs_sep >= ice_edge_thresh, sit_obs_sep_raw, 0.0)
        bias_sep = mod_sep - obs_sep
        bias_sep = np.where(domain_sep, bias_sep, np.nan)
        sit_bias_sep.append(bias_sep)

        domain_mar = (sic_mod_mar[i] >= ice_edge_thresh) | (sic_obs_mar >= ice_edge_thresh)
        mod_mar = np.where(sic_mod_mar[i] >= ice_edge_thresh, sit_mod_mar_raw[i], 0.0)
        obs_mar = np.where(sic_obs_mar >= ice_edge_thresh, sit_obs_mar_raw, 0.0)
        bias_mar = mod_mar - obs_mar
        bias_mar = np.where(domain_mar, bias_mar, np.nan)
        sit_bias_mar.append(bias_mar)

    # ------------------------------------------------------------------
    # Colormaps: make NaNs white
    # ------------------------------------------------------------------
    sic_cmap = plt.get_cmap(sic_bias_cmap).copy() if isinstance(sic_bias_cmap, str) else sic_bias_cmap.copy()
    sit_cmap = plt.get_cmap(sit_bias_cmap).copy() if isinstance(sit_bias_cmap, str) else sit_bias_cmap.copy()
    sic_cmap.set_bad('white')
    sit_cmap.set_bad('white')

    # ------------------------------------------------------------------
    # Figure and layout
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(11.8, 15.6))
    gs = gridspec.GridSpec(
        5, 4,
        width_ratios=[1, 1, 1, 0.065],
        height_ratios=[1, 1, 0.18, 1, 1],
        hspace=0.15,
        wspace=0.04
    )

    fig.text(0.50, 0.9, 'September bias', ha='center', va='bottom',
             fontsize=20, fontweight='bold')
    fig.text(0.50, 0.485, 'March bias', ha='center', va='bottom',
             fontsize=20, fontweight='bold')

    norm_sic = MidpointNormalize(
        vmin=np.min(sic_bias_levels),
        vmax=np.max(sic_bias_levels),
        midpoint=0.0
    )
    norm_sit = MidpointNormalize(
        vmin=np.min(sit_bias_levels),
        vmax=np.max(sit_bias_levels),
        midpoint=0.0
    )

    edge_colors = [PLOT_STYLE['ice_edge_color']] * 3

    def _draw_bias_panel(ax, data_bias, model_edge, obs_edge,
                         levels, cmap, norm, edge_color,
                         panel_letter, panel_title):
        cf = ax.contourf(
            lon, lat, data_bias,
            levels=levels,
            cmap=cmap,
            norm=norm,
            transform=ccrs.PlateCarree(),
            transform_first=True,
            extend='both',
            corner_mask=False,
            zorder=3
        )
        

        
        model_edge_plot = _prepare_outer_ice_edge_field(model_edge, thresh=ice_edge_thresh)
        obs_edge_plot   = _prepare_outer_ice_edge_field(obs_edge,   thresh=ice_edge_thresh)

        ax.contour(
            lon, lat, model_edge_plot,
            levels=[0.5],
            colors='blue',
            linewidths=1.5,
            linestyles='--',
            transform=ccrs.PlateCarree(),
            transform_first=True,
            zorder=6
            )

        ax.contour(
            lon, lat, obs_edge_plot,
            levels=[0.5],
            colors='k',
            linewidths=1.25,
            transform=ccrs.PlateCarree(),
            transform_first=True,
            zorder=7
            )

        ax.set_boundary(circle, transform=ax.transAxes)

        if hemisphere.lower() == 'nh':
            ax.set_extent([0, 359, 60, 90], crs=ccrs.PlateCarree())
        else:
            ax.set_extent([0, 359, -52.5, -90], crs=ccrs.PlateCarree())

        ax.add_feature(cfeature.LAND, color=PLOT_STYLE['land_color'], zorder=4)
        ax.coastlines(resolution='10m', linewidth=0.5, zorder=20)

        gl = ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,
            zorder=8,
            linewidth=0.8,
            color='gray',
            alpha=0.4,
            linestyle='-'
        )

        if hemisphere.lower() == 'nh':
            gl.ylocator = mticker.FixedLocator([60, 70, 80, 90])
        else:
            gl.ylocator = mticker.FixedLocator([-60, -70, -80, -90])

        ax.set_title(panel_title, loc='center', fontsize=14, fontweight='bold')
        ax.text(
            0.01, 1.02, panel_letter,
            transform=ax.transAxes,
            ha='left', va='bottom',
            fontweight='bold', fontsize=14
        )
        # Redraw land and coastlines on top
        ax.add_feature(cfeature.LAND, color=PLOT_STYLE['land_color'], zorder=50)
        ax.coastlines(resolution='10m', linewidth=0.6, zorder=51)

        return cf

    letters = list("abcdefghijkl")
    gs_rows = [0, 1, 3, 4]

    row_bias = [
        sic_bias_sep,
        sit_bias_sep,
        sic_bias_mar,
        sit_bias_mar
    ]
    row_model_edges = [
        sic_mod_sep,
        sic_mod_sep,
        sic_mod_mar,
        sic_mod_mar
    ]
    row_obs_edges = [
        [sic_obs_sep] * 3,
        [sic_obs_sep] * 3,
        [sic_obs_mar] * 3,
        [sic_obs_mar] * 3
    ]
    row_levels = [
        sic_bias_levels,
        sit_bias_levels,
        sic_bias_levels,
        sit_bias_levels
    ]
    row_cmaps = [
        sic_cmap,
        sit_cmap,
        sic_cmap,
        sit_cmap
    ]
    row_norms = [
        norm_sic,
        norm_sit,
        norm_sic,
        norm_sit
    ]
    row_titles = [
        col_titles_sic,
        col_titles_sit,
        col_titles_sic,
        col_titles_sit
    ]

    mappables = {}
    k = 0
    for i in range(4):
        for j in range(3):
            ax = fig.add_subplot(gs[gs_rows[i], j], projection=proj)
            cf = _draw_bias_panel(
                ax=ax,
                data_bias=row_bias[i][j],
                model_edge=row_model_edges[i][j],
                obs_edge=row_obs_edges[i][j],
                levels=row_levels[i],
                cmap=row_cmaps[i],
                norm=row_norms[i],
                edge_color=edge_colors[j],
                panel_letter=letters[k],
                panel_title=row_titles[i][j]
            )
            if j == 2:
                mappables[i] = cf
            k += 1

    cax0 = fig.add_subplot(gs[0, 3])
    cb0 = fig.colorbar(mappables[0], cax=cax0, orientation='vertical')
    cb0.set_label('SIC bias [%]')
    cb0.ax.tick_params(labelsize=8)

    cax1 = fig.add_subplot(gs[1, 3])
    cb1 = fig.colorbar(mappables[1], cax=cax1, orientation='vertical')
    cb1.set_label('SIT bias [m]')
    cb1.ax.tick_params(labelsize=8)

    cax2 = fig.add_subplot(gs[3, 3])
    cb2 = fig.colorbar(mappables[2], cax=cax2, orientation='vertical')
    cb2.set_label('SIC bias [%]')
    cb2.ax.tick_params(labelsize=8)

    cax3 = fig.add_subplot(gs[4, 3])
    cb3 = fig.colorbar(mappables[3], cax=cax3, orientation='vertical')
    cb3.set_label('SIT bias [m]')
    cb3.ax.tick_params(labelsize=8)

    fig.savefig(fname, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close(fig)

def make_spatial_climatology_difference_month_figure(
    diag_eorca1,
    diag_eorca025,
    diag_eorca12,
    obs,
    hemisphere='nh',
    month_idx=8,
    fname='spatial_climatology_difference_month.png',
    sic_obs_product='CDR',
    sic_clim_cmap=PLOT_STYLE['cmap_sic_climatology'],
    sit_clim_cmap=PLOT_STYLE['cmap_sit_climatology'],
    sic_diff_cmap='RdBu_r',   # more red-blue than cmocean curl
    sit_diff_cmap='RdBu_r',   # more red-blue than cmocean curl
    sic_levels=None,
    sit_levels=None,
    sic_diff_levels=None,
    sit_diff_levels=None
):
    proj = ccrs.NorthPolarStereo() if hemisphere.lower() == 'nh' else ccrs.SouthPolarStereo()
    suf = hemisphere.lower()

    if sic_levels is None:
        sic_levels = np.arange(0, 105, 5)
    if sit_levels is None:
        sit_levels = np.arange(0, 4.25, 0.25) if suf == 'nh' else np.arange(0, 3.25, 0.25)

    # Keep symmetric difference levels with an EVEN number of bins
    if sic_diff_levels is None:
        sic_diff_levels = np.arange(-100, 110, 10)   # 20 bins
    if sit_diff_levels is None:
        sit_diff_levels = np.arange(-1.6, 1.7, 0.1) if suf == 'nh' else np.arange(-1.0, 1.1, 0.1)

    sic_levels = np.asarray(sic_levels, dtype=float)
    sit_levels = np.asarray(sit_levels, dtype=float)
    sic_diff_levels = np.asarray(sic_diff_levels, dtype=float)
    sit_diff_levels = np.asarray(sit_diff_levels, dtype=float)

    sit_obs_name = 'PIOMAS' if suf == 'nh' else 'GIOMAS'
    month_name = 'September' if month_idx == 8 else 'March'

    if suf == 'nh':
        clim_sic_1  = compute_clim(diag_eorca1['sic_nh'])
        clim_sic_25 = compute_clim(diag_eorca025['sic_nh'])
        clim_sic_12 = compute_clim(diag_eorca12['sic_nh'])
        clim_sit_1  = compute_clim(diag_eorca1['sit_nh'])
        clim_sit_25 = compute_clim(diag_eorca025['sit_nh'])
        clim_sit_12 = compute_clim(diag_eorca12['sit_nh'])
    else:
        clim_sic_1  = compute_clim(diag_eorca1['sic_sh'])
        clim_sic_25 = compute_clim(diag_eorca025['sic_sh'])
        clim_sic_12 = compute_clim(diag_eorca12['sic_sh'])
        clim_sit_1  = compute_clim(diag_eorca1['sit_sh'])
        clim_sit_25 = compute_clim(diag_eorca025['sit_sh'])
        clim_sit_12 = compute_clim(diag_eorca12['sit_sh'])

    clim_sic_obs = obs['clim_sic'][sic_obs_product]
    clim_sit_obs = obs['clim_sit']
    lon = obs['lon']
    lat = obs['lat']

    sic_obs_raw = clim_sic_obs[month_idx]
    sit_obs_raw = clim_sit_obs[month_idx]

    sic_mod_raw = [
        clim_sic_1[month_idx],
        clim_sic_25[month_idx],
        clim_sic_12[month_idx]
    ]
    sit_mod_raw = [
        clim_sit_1[month_idx],
        clim_sit_25[month_idx],
        clim_sit_12[month_idx]
    ]

    sic_clim = [
        np.where(arr < 15, np.nan, arr)
        for arr in sic_mod_raw + [sic_obs_raw]
    ]

    sit_clim = [
        np.where(
            (sic_mod_raw + [sic_obs_raw])[i] < 15,
            np.nan,
            (sit_mod_raw + [sit_obs_raw])[i]
        )
        for i in range(4)
    ]

    def _mask_outside_outer_ice_edge(diff, model_sic, obs_sic, thresh=15.0):
        domain = (np.asarray(model_sic) >= thresh) | (np.asarray(obs_sic) >= thresh)
        out = np.array(diff, dtype=float, copy=True)
        out[~domain] = np.nan
        return out

    sic_diff = [m - sic_obs_raw for m in sic_mod_raw]
    sic_diff = [
        _mask_outside_outer_ice_edge(
            sic_diff[i],
            sic_mod_raw[i],
            sic_obs_raw,
            thresh=15.0
        )
        for i in range(3)
    ]

    sit_diff = []
    for i in range(3):
        domain = (sic_mod_raw[i] >= 15.0) | (sic_obs_raw >= 15.0)

        mod_for_diff = np.where(sic_mod_raw[i] >= 15.0, sit_mod_raw[i], 0.0)
        obs_for_diff = np.where(sic_obs_raw >= 15.0, sit_obs_raw, 0.0)

        diff_i = mod_for_diff - obs_for_diff
        diff_i = np.where(domain, diff_i, np.nan)
        sit_diff.append(diff_i)

    def _ensure_even_bins(levels):
        """Require an even number of color bins for symmetric white around zero."""
        nbins = len(levels) - 1
        if nbins % 2 != 0:
            raise ValueError(
                "Difference levels must define an EVEN number of bins "
                f"(got {nbins})."
            )

    def _make_center_white_cmap_and_norm(base_cmap, levels):
        """
        Create a discrete diverging cmap where the two central bins
        (just below and above zero) are white.
        """
        _ensure_even_bins(levels)

        nbins = len(levels) - 1
        base = plt.get_cmap(base_cmap) if isinstance(base_cmap, str) else base_cmap
        cols = base(np.linspace(0, 1, nbins))

        mid = nbins // 2
        cols[mid - 1] = np.array([1, 1, 1, 1])  # bin just below 0
        cols[mid]     = np.array([1, 1, 1, 1])  # bin just above 0

        cmap = colors.ListedColormap(cols)
        cmap.set_bad('white')

        norm = colors.BoundaryNorm(levels, ncolors=cmap.N, clip=False)
        return cmap, norm

    sic_diff_cmap_obj, norm_sic_diff = _make_center_white_cmap_and_norm(
        sic_diff_cmap, sic_diff_levels
    )
    sit_diff_cmap_obj, norm_sit_diff = _make_center_white_cmap_and_norm(
        sit_diff_cmap, sit_diff_levels
    )

    # Climatology norms
    norm_sic_clim = colors.BoundaryNorm(sic_levels, ncolors=plt.get_cmap(sic_clim_cmap).N)
    norm_sit_clim = colors.BoundaryNorm(sit_levels, ncolors=plt.get_cmap(sit_clim_cmap).N)

    fig = plt.figure(figsize=(15.3, 15.3))

    gs = gridspec.GridSpec(
        5, 5,
        width_ratios=[1, 1, 1, 1, 0.065],
        height_ratios=[1, 1, 0.1, 1, 1],
        hspace=0.25,
        wspace=0.15
    )

    fig.subplots_adjust(
        left=0.05,
        right=0.93,
        bottom=0.04,
        top=0.95
    )

    fig.text(
        0.49, 1.01,
        f'{month_name} climatology',
        ha='center',
        va='top',
        fontsize=22,
        fontweight='bold'
    )

    gap_ax = fig.add_subplot(gs[2, :4])
    gap_ax.axis('off')
    gap_ax.text(
        0.5, 0.55,
        f'{month_name} difference',
        ha='center',
        va='center',
        fontsize=22,
        fontweight='bold',
        transform=gap_ax.transAxes
    )

    titles_clim_sic = ['1°', '1/4°', '1/12°', 'NSIDC']
    titles_clim_sit = ['1°', '1/4°', '1/12°', sit_obs_name]
    titles_diff_sic = ['1° − NSIDC', '1/4° − NSIDC', '1/12° − NSIDC', '']
    titles_diff_sit = [
        f'1° − {sit_obs_name}',
        f'1/4° − {sit_obs_name}',
        f'1/12° − {sit_obs_name}',
        ''
    ]

    def _draw_manual_polar_grid(ax, hemisphere):
        meridians = np.arange(0, 360, 30)

        if hemisphere.lower() == 'nh':
            parallels = [60, 70, 80]
            lat_min, lat_max = 60, 90
            parallel_labels = [(60, '60°N'), (70, '70°N')]
        else:
            parallels = [-60, -70, -80]
            lat_min, lat_max = -90, -52.5
            parallel_labels = [(-60, '60°S'), (-70, '70°S')]

        lats_mer = np.linspace(lat_min, lat_max, 300)
        for lon0 in meridians:
            lons_mer = np.full_like(lats_mer, lon0, dtype=float)
            ax.plot(
                lons_mer,
                lats_mer,
                transform=ccrs.PlateCarree(),
                color='gray',
                linewidth=0.8,
                alpha=0.3,
                linestyle='-',
                zorder=8
            )

        lons_par = np.linspace(0, 359.9, 600)
        for lat0 in parallels:
            lats_par = np.full_like(lons_par, lat0, dtype=float)
            ax.plot(
                lons_par,
                lats_par,
                transform=ccrs.PlateCarree(),
                color='gray',
                linewidth=0.8,
                alpha=0.3,
                linestyle='-',
                zorder=8
            )

        meridian_labels = [
            (0.50, 1.00, '0°'),
            (1.00, 0.50, '90°E'),
            (0.50, 0.00, '180°'),
            (0.00, 0.50, '90°W')
        ]
        for x, y, txt in meridian_labels:
            ax.text(
                x,
                y,
                txt,
                transform=ax.transAxes,
                ha='center',
                va='center',
                fontsize=10,
                color='gray',
                clip_on=False,
                zorder=11
            )

        label_lon_for_parallels = 135
        for lat_lab, txt in parallel_labels:
            ax.text(
                label_lon_for_parallels,
                lat_lab,
                txt,
                transform=ccrs.PlateCarree(),
                ha='center',
                va='center',
                fontsize=10,
                color='gray',
                zorder=9,
                bbox=dict(
                    facecolor='white',
                    edgecolor='none',
                    alpha=0.65,
                    pad=0.2
                )
            )

    def _draw(
        ax,
        data,
        sic_edge,
        levels,
        cmap,
        norm,
        panel_title,
        panel_letter,
        show_edge=True,
        edge_style='single',
        obs_edge=None,
        extend_mode='both'
    ):
        cf = ax.contourf(
            lon,
            lat,
            data,
            levels=levels,
            cmap=cmap,
            norm=norm,
            transform=ccrs.PlateCarree(),
            transform_first=True,
            extend=extend_mode,
            zorder=3
        )

        if show_edge:
            if edge_style == 'bias' and obs_edge is not None:
                model_edge_plot = _prepare_outer_ice_edge_field(
                    sic_edge,
                    thresh=15.0
                )
                obs_edge_plot = _prepare_outer_ice_edge_field(
                    obs_edge,
                    thresh=15.0
                )

                ax.contour(
                    lon,
                    lat,
                    model_edge_plot,
                    levels=[0.5],
                    colors='blue',
                    linewidths=1.5,
                    linestyles='--',
                    transform=ccrs.PlateCarree(),
                    transform_first=True,
                    zorder=6
                )
                ax.contour(
                    lon,
                    lat,
                    obs_edge_plot,
                    levels=[0.5],
                    colors='k',
                    linewidths=1.25,
                    linestyles='-',
                    transform=ccrs.PlateCarree(),
                    transform_first=True,
                    zorder=7
                )
            else:
                ax.contour(
                    lon,
                    lat,
                    sic_edge,
                    levels=[15.0],
                    colors='k',
                    linewidths=1.2,
                    transform=ccrs.PlateCarree(),
                    transform_first=True,
                    zorder=6
                )

        ax.set_boundary(circle, transform=ax.transAxes)

        if hemisphere.lower() == 'nh':
            ax.set_extent([0, 359, 55, 90], crs=ccrs.PlateCarree())
        else:
            if month_idx == 8:  # September
                ax.set_extent([0, 359, -52.5, -90], crs=ccrs.PlateCarree())
            elif month_idx == 2:  # March
                ax.set_extent([0, 359, -60, -90], crs=ccrs.PlateCarree())
            else:
                ax.set_extent([0, 359, -60, -90], crs=ccrs.PlateCarree())

        ax.add_feature(cfeature.LAND, color=PLOT_STYLE['land_color'], zorder=4)
        ax.coastlines(resolution='10m', linewidth=0.5, zorder=5)

        _draw_manual_polar_grid(ax, hemisphere)

        ax.coastlines(resolution='10m', linewidth=0.7, zorder=10)

        ax.set_title(
            panel_title,
            loc='center',
            fontsize=16,
            fontweight='bold',
            pad=8
        )

        ax.text(
            0.01,
            1.01,
            panel_letter,
            transform=ax.transAxes,
            ha='left',
            va='bottom',
            fontweight='bold',
            fontsize=16
        )

        return cf

    letters = list('abcdefghijklmnop')
    mappables = {}
    k = 0

    clim_rows = [sic_clim, sit_clim]
    clim_edges = [
        sic_mod_raw + [sic_obs_raw],
        sic_mod_raw + [sic_obs_raw]
    ]
    clim_levels = [sic_levels, sit_levels]
    clim_cmaps = [sic_clim_cmap, sit_clim_cmap]
    clim_norms = [norm_sic_clim, norm_sit_clim]
    clim_titles = [titles_clim_sic, titles_clim_sit]

    # ------------------------------------------------------------------
    # Panels a-h: climatologies -> extend only at TOP
    # ------------------------------------------------------------------
    for i in range(2):
        for j in range(4):
            ax = fig.add_subplot(gs[i, j], projection=proj)
            cf = _draw(
                ax,
                clim_rows[i][j],
                clim_edges[i][j],
                clim_levels[i],
                clim_cmaps[i],
                clim_norms[i],
                clim_titles[i][j],
                letters[k],
                show_edge=True,
                extend_mode='max'
            )
            if j == 3:
                mappables[f'clim_{i}'] = cf
            k += 1

    diff_rows = [
        sic_diff + [np.full_like(sic_obs_raw, np.nan)],
        sit_diff + [np.full_like(sit_obs_raw, np.nan)]
    ]
    diff_edges = [
        sic_mod_raw + [sic_obs_raw],
        sic_mod_raw + [sic_obs_raw]
    ]
    diff_levels_rows = [sic_diff_levels, sit_diff_levels]
    diff_cmaps_rows = [sic_diff_cmap_obj, sit_diff_cmap_obj]
    diff_norms_rows = [norm_sic_diff, norm_sit_diff]
    diff_titles = [titles_diff_sic, titles_diff_sit]

    # ------------------------------------------------------------------
    # Difference panels -> extend both ends
    # ------------------------------------------------------------------
    for i in range(2):
        for j in range(4):
            ax = fig.add_subplot(gs[i + 3, j], projection=proj)

            if j == 3:
                ax.axis('off')
                continue

            cf = _draw(
                ax,
                diff_rows[i][j],
                diff_edges[i][j],
                diff_levels_rows[i],
                diff_cmaps_rows[i],
                diff_norms_rows[i],
                diff_titles[i][j],
                letters[k],
                show_edge=True,
                edge_style='bias',
                obs_edge=sic_obs_raw,
                extend_mode='both'
            )

            if j == 2:
                mappables[f'diff_{i}'] = cf

            k += 1

    # Colorbars
    cax0 = fig.add_subplot(gs[0, 4])
    cb0 = fig.colorbar(
        mappables['clim_0'],
        cax=cax0,
        orientation='vertical',
        extend='max'
    )
    cb0.set_label('SIC [%]', fontsize=12)
    cb0.ax.tick_params(labelsize=12)

    cax1 = fig.add_subplot(gs[1, 4])
    cb1 = fig.colorbar(
        mappables['clim_1'],
        cax=cax1,
        orientation='vertical',
        extend='max'
    )
    cb1.set_label('SIT [m]', fontsize=12)
    cb1.ax.tick_params(labelsize=12)

    cax2 = fig.add_subplot(gs[3, 4])
    cb2 = fig.colorbar(
        mappables['diff_0'],
        cax=cax2,
        orientation='vertical',
        extend='both'
    )
    cb2.set_label('SIC difference [%]', fontsize=12)
    cb2.ax.tick_params(labelsize=12)

    cax3 = fig.add_subplot(gs[4, 4])
    cb3 = fig.colorbar(
        mappables['diff_1'],
        cax=cax3,
        orientation='vertical',
        extend='both'
    )
    cb3.set_label('SIT difference [m]', fontsize=12)
    cb3.ax.tick_params(labelsize=12)

    fig.savefig(fname, bbox_inches='tight')
    plt.show()
    plt.close(fig)

# =============================================================================
# ## CALL THE FIGURES
# =============================================================================

## FIGURE 1

make_two_panel_basin_climatology_figure(
    models=models,
    obs_sie=obs_sie,
    obs_siv=obs_siv,
    fname='Fig1_arctic_SIE_SIV_climatology.png',
    obs_volume_label='PIOMAS'
)

## FIGURE 2

make_spatial_climatology_difference_month_figure(
    diag_eorca1=diag_eorca1,
    diag_eorca025=diag_eorca025,
    diag_eorca12=diag_eorca12,
    obs=obs_nh,
    hemisphere='nh',
    month_idx=8,
    fname='Fig2_arctic_spatial_climatologies.png',
    sic_obs_product='CDR',
    sic_levels=np.arange(0, 105, 5),
    sit_levels=np.arange(0, 3.3, 0.3),
    sic_diff_levels=np.arange(-100, 110, 10),
    sit_diff_levels=np.arange(-1.6, 1.8, 0.2)
)

## FIGURE 3

make_two_panel_basin_climatology_figure(
    models=models_sh,
    obs_sie=obs_sie_sh,
    obs_siv=obs_siv_sh,
    fname='Fig3_antarctic_SIE_SIV_climatology.png',
    obs_volume_label='GIOMAS'
)

## FIGURE 4

make_spatial_climatology_difference_month_figure(
    diag_eorca1=diag_eorca1,
    diag_eorca025=diag_eorca025,
    diag_eorca12=diag_eorca12,
    obs=obs_sh,
    hemisphere='sh',
    month_idx=8,
    fname='Fig4_antarctic_spatial_climatologies.png',
    sic_obs_product='CDR',
    sic_levels=np.arange(0, 105, 5),
    sit_levels=np.arange(0, 3.25, 0.25),
    sic_diff_levels=np.arange(-100, 110, 10),
    sit_diff_levels=np.arange(-1, 1.1, 0.1)
)

## FIGURE 5

make_spatial_climatology_difference_month_figure(
    diag_eorca1=diag_eorca1,
    diag_eorca025=diag_eorca025,
    diag_eorca12=diag_eorca12,
    obs=obs_nh,
    hemisphere='nh',
    month_idx=2,
    fname='Fig5_arctic_spatial_biases.png',
    sic_obs_product='CDR',
    sic_levels=np.arange(0, 105, 5),
    sit_levels=np.arange(0, 4.3, 0.3),
    sic_diff_levels=np.arange(-100, 110, 10),
    sit_diff_levels=np.arange(-1.6, 1.8, 0.2)
)

## FIGURE 6

make_spatial_climatology_difference_month_figure(
    diag_eorca1=diag_eorca1,
    diag_eorca025=diag_eorca025,
    diag_eorca12=diag_eorca12,
    obs=obs_sh,
    hemisphere='sh',
    month_idx=2,
    fname='Fig6_antarctic_spatial_biases.png',
    sic_obs_product='CDR',
    sic_levels=np.arange(0, 105, 5),
    sit_levels=np.arange(0, 3.25, 0.25),
    sic_diff_levels=np.arange(-100, 110, 10),
    sit_diff_levels=np.arange(-1, 1.1, 0.1)
)

# ## FIGURE 7

# make_spatial_climatology_difference_month_figure(
#     diag_eorca1=diag_eorca1,
#     diag_eorca025=diag_eorca025,
#     diag_eorca12=diag_eorca12,
#     obs=obs_sh,
#     hemisphere='sh',
#     month_idx=1,
#     fname='Fig7_february_antarctic_spatial_biases.png',
#     sic_obs_product='CDR',
#     sic_levels=np.arange(0, 105, 5),
#     sit_levels=np.arange(0, 2.5, 0.25),
#     sic_diff_levels=np.arange(-100, 110, 10),
#     sit_diff_levels=np.arange(-1, 1.1, 0.1)
# )

# =============================================================================
# EVENT-SPECIFIC MODEL-MINUS-OBS differences in SIC and SIT
# =============================================================================

def _event_mean_field(field3d, year, months, times):
    """Return mean field for a given year and list of zero-based month indices."""
    year = int(year)
    months = list(months)
    year_idx = np.where(np.asarray(times) == year)[0]
    if len(year_idx) == 0:
        raise ValueError(f"Year {year} not found in times array.")
    year_idx = int(year_idx[0])
    tidx = [year_idx * 12 + m for m in months]
    return np.nanmean(np.asarray(field3d)[tidx, :, :], axis=0)


def _event_label(year, months):
    mon_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    if len(months) == 1:
        return f"{mon_names[months[0]]} {year}"
    return f"{'-'.join([mon_names[m] for m in months])} mean {year}"

def make_spatial_bias_event_3x4_figure(
    diag_eorca1,
    diag_eorca025,
    diag_eorca12,
    obs,
    events,
    hemisphere='nh',
    fname='spatial_bias_event_3x4.png',
    sic_obs_product='CDR',
    sit_obs_name=None,
    sic_bias_levels=None,
    sit_bias_levels=None,
    sic_bias_cmap=cmocean.cm.balance,
    sit_bias_cmap=cmocean.cm.balance,
    model_sic_fields=None,
    model_sit_fields=None
):
    """
    Event-based 3 x 4 spatial bias figure (model minus obs).

    Columns:
        1 1°
        2 1/4°
        3 1/12°

    Rows:
        1 Event 1 SIC bias
        2 Event 1 SIT bias
        3 Event 2 SIC bias
        4 Event 2 SIT bias

    events: list of 2 dicts with keys
        - year: int
        - months: list of zero-based month indices
        - label: optional custom label
    """

    proj = ccrs.NorthPolarStereo() if hemisphere.lower() == 'nh' else ccrs.SouthPolarStereo()
    suf = hemisphere.lower()

    if sit_obs_name is None:
        sit_obs_name = 'PIOMAS' if suf == 'nh' else 'GIOMAS'

    col_titles_sic = ['1°', '1/4°', '1/12°']
    col_titles_sit = ['1°', '1/4°', '1/12°']

    if sic_bias_levels is None:
        sic_bias_levels = np.arange(-100, 110, 10)

    if sit_bias_levels is None:
        sit_bias_levels = np.arange(-1.6, 1.7, 0.1) if suf == 'nh' else np.arange(-1.0, 1.1, 0.1)

    lon = obs['lon']
    lat = obs['lat']
    ice_edge_thresh = 15

    if model_sic_fields is not None:
        sic_models = [np.asarray(f) for f in model_sic_fields]
    else:
        sic_key = f'sic_{suf}'
        sic_models = [diag_eorca1[sic_key], diag_eorca025[sic_key], diag_eorca12[sic_key]]

    if model_sit_fields is not None:
        sit_models = [np.asarray(f) for f in model_sit_fields]
    else:
        sit_key = f'sit_{suf}'
        sit_models = [diag_eorca1[sit_key], diag_eorca025[sit_key], diag_eorca12[sit_key]]
        
    sic_obs_all = obs['sic_products'][sic_obs_product]
    sit_obs_all = obs['sit']

    def _mask_outside_outer_ice_edge(bias, model_sic, obs_sic, thresh=15.0):
        model_ice = np.asarray(model_sic) >= thresh
        obs_ice = np.asarray(obs_sic) >= thresh
        inside_outer_edge = model_ice | obs_ice
        out = np.array(bias, dtype=float, copy=True)
        out[~inside_outer_edge] = np.nan
        return out

    sic_cmap = plt.get_cmap(sic_bias_cmap).copy() if isinstance(sic_bias_cmap, str) else sic_bias_cmap.copy()
    sit_cmap = plt.get_cmap(sit_bias_cmap).copy() if isinstance(sit_bias_cmap, str) else sit_bias_cmap.copy()
    sic_cmap.set_bad('white')
    sit_cmap.set_bad('white')

    norm_sic = MidpointNormalize(vmin=np.min(sic_bias_levels), vmax=np.max(sic_bias_levels), midpoint=0.0)
    norm_sit = MidpointNormalize(vmin=np.min(sit_bias_levels), vmax=np.max(sit_bias_levels), midpoint=0.0)

    fig = plt.figure(figsize=(11.8, 15.8))
    gs = gridspec.GridSpec(
        5, 4,
        width_ratios=[1, 1, 1, 0.065],
        height_ratios=[1, 1, 0.18, 1, 1],
        hspace=0.2,
        wspace=0.04
    )

    ev_labels = []
    row_bias = []
    row_model_edges = []
    row_obs_edges = []
    row_levels = []
    row_cmaps = []
    row_norms = []
    row_titles = []

    for iev, event in enumerate(events):
        year = int(event['year'])
        months = list(event['months'])
        label = event.get('label', _event_label(year, months))
        ev_labels.append(label)

        sic_mod_evt = [_event_mean_field(m, year, months, times) for m in sic_models]
        sit_mod_evt_raw = [_event_mean_field(m, year, months, times) for m in sit_models]

        sic_obs_evt = _event_mean_field(sic_obs_all, year, months, times)
        sit_obs_evt_raw = _event_mean_field(sit_obs_all, year, months, times)

        sic_bias_evt = [m - sic_obs_evt for m in sic_mod_evt]
        sic_bias_evt = [
            _mask_outside_outer_ice_edge(sic_bias_evt[i], sic_mod_evt[i], sic_obs_evt, thresh=ice_edge_thresh)
            for i in range(3)
        ]
        
        sit_bias_evt = []
        for i in range(3):
            domain_evt = (sic_mod_evt[i] >= ice_edge_thresh) | (sic_obs_evt >= ice_edge_thresh)

            mod_evt = np.where(sic_mod_evt[i] >= ice_edge_thresh, sit_mod_evt_raw[i], 0.0)
            obs_evt = np.where(sic_obs_evt   >= ice_edge_thresh, sit_obs_evt_raw,   0.0)

            mod_evt = np.nan_to_num(mod_evt, nan=0.0)
            obs_evt = np.nan_to_num(obs_evt, nan=0.0)

            bias_evt = mod_evt - obs_evt
            bias_evt = np.where(domain_evt, bias_evt, np.nan)

            sit_bias_evt.append(bias_evt)

        row_bias.extend([sic_bias_evt, sit_bias_evt])
        row_model_edges.extend([sic_mod_evt, sic_mod_evt])
        row_obs_edges.extend([[sic_obs_evt] * 3, [sic_obs_evt] * 3])
        row_levels.extend([sic_bias_levels, sit_bias_levels])
        row_cmaps.extend([sic_cmap, sit_cmap])
        row_norms.extend([norm_sic, norm_sit])
        row_titles.extend([col_titles_sic, col_titles_sit])

    fig.text(0.50, 0.92, f'{ev_labels[0]} difference', ha='center', va='bottom', fontsize=18, fontweight='bold')
    fig.text(0.50, 0.5, f'{ev_labels[1]} difference', ha='center', va='bottom', fontsize=18, fontweight='bold')

    def _draw_manual_polar_grid(ax, hemisphere):
        meridians = np.arange(0, 360, 30)

        if hemisphere.lower() == 'nh':
            parallels = [60, 70, 80]
            lat_min, lat_max = 60, 90
            parallel_labels = [(60, '60°N'), (70, '70°N')]
        else:
            parallels = [-60, -70, -80]
            lat_min, lat_max = -90, -52.5
            parallel_labels = [(-60, '60°S'), (-70, '70°S')]

        lats_mer = np.linspace(lat_min, lat_max, 300)
        for lon0 in meridians:
            lons_mer = np.full_like(lats_mer, lon0, dtype=float)
            ax.plot(
                lons_mer,
                lats_mer,
                transform=ccrs.PlateCarree(),
                color='gray',
                linewidth=0.8,
                alpha=0.3,
                linestyle='-',
                zorder=52
            )

        lons_par = np.linspace(0, 359.9, 600)
        for lat0 in parallels:
            lats_par = np.full_like(lons_par, lat0, dtype=float)
            ax.plot(
                lons_par,
                lats_par,
                transform=ccrs.PlateCarree(),
                color='gray',
                linewidth=0.8,
                alpha=0.3,
                linestyle='-',
                zorder=52
            )

        meridian_labels = [
            (0.50, 1.00, '0°'),
            (1.00, 0.50, '90°E'),
            (0.50, 0.00, '180°'),
            (0.00, 0.50, '90°W')
        ]
        for x, y, txt in meridian_labels:
            ax.text(
                x,
                y,
                txt,
                transform=ax.transAxes,
                ha='center',
                va='center',
                fontsize=10,
                color='gray',
                clip_on=False,
                zorder=52
            )

        label_lon_for_parallels = 135
        for lat_lab, txt in parallel_labels:
            ax.text(
                label_lon_for_parallels,
                lat_lab,
                txt,
                transform=ccrs.PlateCarree(),
                ha='center',
                va='center',
                fontsize=10,
                color='gray',
                zorder=52,
                bbox=dict(
                    facecolor='white',
                    edgecolor='none',
                    alpha=0.65,
                    pad=0.2
                )
            )

    def _draw_bias_panel(ax, data_bias, model_edge, obs_edge,
                         levels, cmap, norm, panel_letter, panel_title):
        cf = ax.contourf(
            lon, lat, data_bias,
            levels=levels,
            cmap=cmap,
            norm=norm,
            transform=ccrs.PlateCarree(),
            transform_first=True,
            extend='both',
            corner_mask=True,
            zorder=3
        )
        
        model_edge_plot = _prepare_outer_ice_edge_field(model_edge, thresh=ice_edge_thresh)
        obs_edge_plot   = _prepare_outer_ice_edge_field(obs_edge,   thresh=ice_edge_thresh)

        ax.contour(
            lon, lat, model_edge_plot,
            levels=[0.5],
            colors='red',
            linewidths=1.5,
            linestyles='--',
            transform=ccrs.PlateCarree(),
            transform_first=True,
            zorder=6
            )

        ax.contour(
            lon, lat, obs_edge_plot,
            levels=[0.5],
            colors='k',
            linewidths=1.25,
            transform=ccrs.PlateCarree(),
            transform_first=True,
            zorder=7
            )

        ax.set_boundary(circle, transform=ax.transAxes)
        if hemisphere.lower() == 'nh':
            ax.set_extent([0, 359, 60, 90], crs=ccrs.PlateCarree())
        else:
            ax.set_extent([0, 359, -52.5, -90], crs=ccrs.PlateCarree())

        ax.add_feature(cfeature.LAND, color='lightgray', zorder=4)
        ax.coastlines(resolution='10m', linewidth=0.5, zorder=20)

        ax.set_title(panel_title, loc='center', fontsize=14, fontweight='bold',pad=12)
        ax.text(0.01, 1.02, panel_letter, transform=ax.transAxes,
                ha='left', va='bottom', fontweight='bold', fontsize=14)
        
        # Redraw land and coastlines on top
        ax.add_feature(cfeature.LAND, color='lightgray', zorder=50)
        ax.coastlines(resolution='10m', linewidth=0.6, zorder=51)
        
        _draw_manual_polar_grid(ax, hemisphere)
        
        return cf

    letters = list('abcdefghijkl')
    gs_rows = [0, 1, 3, 4]
    mappables = {}
    k = 0
    for i in range(4):
        for j in range(3):
            ax = fig.add_subplot(gs[gs_rows[i], j], projection=proj)
            cf = _draw_bias_panel(
                ax=ax,
                data_bias=row_bias[i][j],
                model_edge=row_model_edges[i][j],
                obs_edge=row_obs_edges[i][j],
                levels=row_levels[i],
                cmap=row_cmaps[i],
                norm=row_norms[i],
                panel_letter=letters[k],
                panel_title=row_titles[i][j]
            )
            if j == 2:
                mappables[i] = cf
            k += 1

    cax0 = fig.add_subplot(gs[0, 3])
    cb0 = fig.colorbar(mappables[0], cax=cax0, orientation='vertical')
    cb0.set_label(f'SIC diff. vs {sic_obs_product} [%]')
    cb0.ax.tick_params(labelsize=10)

    cax1 = fig.add_subplot(gs[1, 3])
    cb1 = fig.colorbar(mappables[1], cax=cax1, orientation='vertical')
    cb1.set_label(f'SIT diff. vs {sit_obs_name} [m]')
    cb1.ax.tick_params(labelsize=10)

    cax2 = fig.add_subplot(gs[3, 3])
    cb2 = fig.colorbar(mappables[2], cax=cax2, orientation='vertical')
    cb2.set_label(f'SIC diff. vs {sic_obs_product} [%]')
    cb2.ax.tick_params(labelsize=10)

    cax3 = fig.add_subplot(gs[4, 3])
    cb3 = fig.colorbar(mappables[3], cax=cax3, orientation='vertical')
    cb3.set_label(f'SIT diff. vs {sit_obs_name} [m]')
    cb3.ax.tick_params(labelsize=10)

    fig.savefig(fname, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close(fig)

# -----------------------------------------------------------------------------
# Event-based plots
# Arctic: September 2007 and September 2012 lows
# Antarctic: March 2022 minimum and 2023 MJJ-mean low
# -----------------------------------------------------------------------------

make_spatial_bias_event_3x4_figure(
    diag_eorca1=diag_eorca1,
    diag_eorca025=diag_eorca025,
    diag_eorca12=diag_eorca12,
    obs=obs_nh,
    events=[
        {'year': 2007, 'months': [8], 'label': 'September 2007'},
        {'year': 2012, 'months': [8], 'label': 'September 2012'},
    ],
    hemisphere='nh',
    fname='Fig7_arctic_event_spatial_biases_2007_2012.png',
    sic_obs_product='CDR',
    sit_obs_name='PIOMAS',
    sic_bias_levels=np.arange(-100, 110, 10),
    sit_bias_levels=np.arange(-2, 2.2, 0.2)
)

make_spatial_bias_event_3x4_figure(
    diag_eorca1=diag_eorca1,
    diag_eorca025=diag_eorca025,
    diag_eorca12=diag_eorca12,
    obs=obs_sh,
    events=[
        {'year': 2022, 'months': [2], 'label': 'March 2022'},
        {'year': 2023, 'months': [4, 5, 6], 'label': 'May-July mean 2023'},
    ],
    hemisphere='sh',
    fname='Fig8_antarctic_event_spatial_biases_2022_2023.png',
    sic_obs_product='CDR',
    sit_obs_name='GIOMAS',
    sic_bias_levels=np.arange(-100, 110, 10),
    sit_bias_levels=np.arange(-1.6, 1.8, 0.2)
)

# =============================================================================
# ## ANOMALY APPROACH
# =============================================================================

# =============================================================================
# Daily regional sea-ice extent for selected events
# Non-anomaly approach, with observations added
# =============================================================================

# =============================================================================
# Read daily regridded SIC with chunking
# =============================================================================

DAILY_TIME_DIM = 'time_counter'  
DAILY_CHUNK = 30                  

open_daily_kwargs = {'chunks': {DAILY_TIME_DIM: DAILY_CHUNK}}

# eORCA1_ELIC_6
ds_daily_eORCA1_nh = xr.open_dataset(
    './output_regridded_daily/eORCA1_ELIC_6_1d_siconc_nh.nc',
    **open_daily_kwargs
)
sic_daily_eorca1_nh = ds_daily_eORCA1_nh.siconc

ds_daily_eORCA1_sh = xr.open_dataset(
    './output_regridded_daily/eORCA1_ELIC_6_1d_siconc_sh.nc',
    **open_daily_kwargs
)
sic_daily_eorca1_sh = ds_daily_eORCA1_sh.siconc

# eORCA025_ELIC_4
ds_daily_eORCA025_nh = xr.open_dataset(
    './output_regridded_daily/eORCA025_ELIC_4_1d_siconc_nh.nc',
    **open_daily_kwargs
)
sic_daily_eorca025_nh = ds_daily_eORCA025_nh.siconc

ds_daily_eORCA025_sh = xr.open_dataset(
    './output_regridded_daily/eORCA025_ELIC_4_1d_siconc_sh.nc',
    **open_daily_kwargs
)
sic_daily_eorca025_sh = ds_daily_eORCA025_sh.siconc

# eORCA12_ELIC_2
ds_daily_eORCA12_nh = xr.open_dataset(
    './output_regridded_daily/eORCA12_ELIC_2_1d_siconc_nh.nc',
    **open_daily_kwargs
)
sic_daily_eorca12_nh = ds_daily_eORCA12_nh.siconc

ds_daily_eORCA12_sh = xr.open_dataset(
    './output_regridded_daily/eORCA12_ELIC_2_1d_siconc_sh.nc',
    **open_daily_kwargs
)
sic_daily_eorca12_sh = ds_daily_eORCA12_sh.siconc

# -----------------------------------------------------------------------------
# Chunked daily observation reads
# -----------------------------------------------------------------------------

daily_obs_dir = '/Users/dtopal/scratch/projects/obs-data/daily-sic-v5/'
ifile_daily_obs_nh = daily_obs_dir + 'sic_psn25_20000101-20241231.nc'
ifile_daily_obs_sh = daily_obs_dir + 'sic_pss25_20000101-20241231.nc'


def _find_time_name(ds):
    for cand in ['time', 'time_counter', 'tdim', 't']:
        if cand in ds.coords or cand in ds.dims:
            return cand
    raise ValueError('No recognised time coordinate found.')


def _find_daily_sic_var(ds):
    """
    Try to identify the daily SIC variable automatically.
    """
    preferred = [
        'cdr_seaice_conc',
        'seaice_conc_cdr',
        'nsidc_cdr_seaice_conc',
        'sic',
        'siconc',
        'seaice_conc',
    ]
    for name in preferred:
        if name in ds.data_vars:
            return name

    # fallback: first 3D variable containing 'conc' or 'ice'
    for name, da in ds.data_vars.items():
        if da.ndim >= 3 and ('conc' in name.lower() or 'ice' in name.lower() or 'sic' in name.lower()):
            return name

    raise ValueError('Could not identify daily SIC variable in observation file.')


def open_daily_obs_sic_chunked(path, chunk_days=30):
    """
    Open daily obs SIC lazily with chunks, returning dataset, dataarray, time name, var name.
    """
    ds0 = xr.open_dataset(path)
    time_name = _find_time_name(ds0)
    var_name = _find_daily_sic_var(ds0)
    ds0.close()

    ds = xr.open_dataset(path, chunks={time_name: chunk_days})
    sic = ds[var_name]

    return ds, sic, time_name, var_name


ds_daily_obs_nh, sic_daily_obs_nh, time_daily_obs_nh, var_daily_obs_nh = open_daily_obs_sic_chunked(
    ifile_daily_obs_nh, chunk_days=30
)
ds_daily_obs_sh, sic_daily_obs_sh, time_daily_obs_sh, var_daily_obs_sh = open_daily_obs_sic_chunked(
    ifile_daily_obs_sh, chunk_days=30
)


def _normalize_daily_sic_block(sic_block):
    """Ensure daily SIC is numpy in percent."""
    sic_block = np.asarray(sic_block, dtype=float)
    if np.nanmax(sic_block) <= 1.0:
        sic_block = sic_block * 100.0
    return sic_block


def _select_time_coord(da):
    """Return the time coordinate name."""
    for cand in ['time_counter', 'time', 't', 'tdim']:
        if cand in da.coords or cand in da.dims:
            return cand
    raise ValueError("Could not identify time coordinate in daily SIC DataArray.")


def _build_region_mask_2d(region, lat, lon, hemisphere='nh', curvlinear='yes'):
    """
    Build a fixed 2D boolean mask for a single region on the target grid.
    """
    dummy = np.ones((1,) + np.asarray(lat).shape, dtype=float)

    if hemisphere.lower() == 'nh':
        masked = regionmask_arctic_seaice(dummy, region, lat, lon, curvlinear)
    else:
        masked = regionmask_antarctica_seaice(dummy, region, lat, lon, curvlinear)

    return np.isfinite(masked[0])


def compute_daily_regional_extent_chunked(
    sic_da,
    region_names,
    carea,
    lon,
    lat,
    start_date,
    end_date,
    hemisphere='nh',
    curvlinear='yes',
    threshold=15.0,
    chunk_days=30
):
    """
    Compute daily regional SIE from a lazily opened xarray DataArray without
    loading the full period into memory at once.

    Returns
    -------
    pandas.DataFrame
        Index: daily timestamps
        Columns: region_names
        Units: million km^2
    """
    time_name = _select_time_coord(sic_da)
    sic_sel = sic_da.sel({time_name: slice(start_date, end_date)})

    times_sel = pd.to_datetime(np.asarray(sic_sel[time_name].values))
    ntime = len(times_sel)

    if ntime == 0:
        raise ValueError(f"No daily data found between {start_date} and {end_date}")

    carea_np = np.asarray(carea)

    region_masks = {
        reg: _build_region_mask_2d(reg, lat, lon, hemisphere=hemisphere, curvlinear=curvlinear)
        for reg in region_names
    }

    out = {reg: np.full(ntime, np.nan, dtype=float) for reg in region_names}

    for i0 in range(0, ntime, chunk_days):
        i1 = min(i0 + chunk_days, ntime)

        sic_chunk = sic_sel.isel({time_name: slice(i0, i1)}).load().values
        sic_chunk = _normalize_daily_sic_block(sic_chunk)

        for reg in region_names:
            mask2d = region_masks[reg]
            sic_reg = np.where(mask2d[np.newaxis, :, :], sic_chunk, np.nan)
            out[reg][i0:i1] = compute_extent(sic_reg, carea_np, threshold, 1)

    return pd.DataFrame(out, index=times_sel)


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------

def plot_daily_pan_hemisphere_two_panel_with_obs(
    event_specs,
    daily_model_dict,
    daily_obs_da,
    pan_region_name,
    carea,
    lon,
    lat,
    hemisphere='nh',
    fname='daily_pan_two_panel_with_obs.png',
    curvlinear='yes',
    chunk_days=30
):
    """
    Two-panel figure showing only pan-Arctic or pan-Antarctic daily SIE.
    Each panel is one event/date range.
    Observations are added in black.
    """

    res_styles = {
        '1°': {'color': '#364FC7', 'ls': '-',  'lw': 2.2, 'alpha': 0.95},
        '1/4°': {'color': '#C92A2A', 'ls': '--', 'lw': 2.2, 'alpha': 0.95},
        '1/12°': {'color': '#FD7E14', 'ls': '-.', 'lw': 2.2, 'alpha': 0.95},
        'NSIDC': {'color': 'gray', 'ls': '-', 'lw': 2.8, 'alpha': 1.0},
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)
    fig.subplots_adjust(bottom=0.20, wspace=0.12, top=0.86)

    for ip, (ax, ev) in enumerate(zip(axes, event_specs)):
        # Obs
        df_obs = compute_daily_regional_extent_chunked(
            sic_da=daily_obs_da,
            region_names=[pan_region_name],
            carea=carea,
            lon=lon,
            lat=lat,
            start_date=ev['start'],
            end_date=ev['end'],
            hemisphere=hemisphere,
            curvlinear=curvlinear,
            threshold=15.0,
            chunk_days=chunk_days
        )

        ax.plot(
            df_obs.index,
            df_obs[pan_region_name].values,
            color=res_styles['NSIDC']['color'],
            linestyle=res_styles['NSIDC']['ls'],
            linewidth=res_styles['NSIDC']['lw'],
            alpha=res_styles['NSIDC']['alpha'],
            label='NSIDC',
            zorder=4
        )

        # Models
        for res_name, sic_da in daily_model_dict.items():
            df = compute_daily_regional_extent_chunked(
                sic_da=sic_da,
                region_names=[pan_region_name],
                carea=carea,
                lon=lon,
                lat=lat,
                start_date=ev['start'],
                end_date=ev['end'],
                hemisphere=hemisphere,
                curvlinear=curvlinear,
                threshold=15.0,
                chunk_days=chunk_days
            )

            sty = res_styles[res_name]
            ax.plot(
                df.index,
                df[pan_region_name].values,
                color=sty['color'],
                linestyle=sty['ls'],
                linewidth=sty['lw'],
                alpha=sty['alpha'],
                label=res_name,
                zorder=3
            )

        ax.set_title(ev['label'], fontweight='bold')
        ax.text(
            0.01, 1.02, ['a', 'b'][ip],
            transform=ax.transAxes,
            ha='left', va='bottom',
            fontweight='bold'
        )
        ax.set_ylabel(r'Extent [million km$^2$]')
        ax.grid(True, which='major', alpha=0.22, linewidth=0.7)
        ax.grid(True, which='minor', alpha=0.10, linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
        ax.tick_params(axis='x', rotation=35)

    # deduplicate legend
    handles_all, labels_all = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        handles_all.extend(h)
        labels_all.extend(l)

    seen = {}
    for h, l in zip(handles_all, labels_all):
        if l not in seen:
            seen[l] = h

    order = ['NSIDC', '1°', '1/4°', '1/12°']
    fig.legend(
        [seen[k] for k in order if k in seen],
        [k for k in order if k in seen],
        ncol=4,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.03),
        frameon=False,
        handlelength=3.0,
        columnspacing=1.6
    )

    if hemisphere.lower() == 'nh':
        fig.suptitle('Pan-Arctic daily sea-ice extent', y=0.98, fontweight='bold')
    else:
        fig.suptitle('Pan-Antarctic daily sea-ice extent', y=0.98, fontweight='bold')

    fig.savefig(fname, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close(fig)


def plot_daily_regions_subplots_single_event_with_obs(
    event_spec,
    daily_model_dict,
    daily_obs_da,
    region_names,
    carea,
    lon,
    lat,
    hemisphere='nh',
    fname='daily_regions_single_event_with_obs.png',
    curvlinear='yes',
    chunk_days=30
):
    """
    One figure for one event/date range.
    Separate subplot for each region.
    Observations are added as black lines.
    Pan-hemisphere region should be excluded before calling this.
    """

    nreg = len(region_names)
    ncols = 2
    nrows = int(np.ceil(nreg / ncols))

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(15.0, 3.8 * nrows),
        sharex=False,
        sharey=False,
        squeeze=False
    )
    fig.subplots_adjust(bottom=0.12, hspace=0.34, wspace=0.18, top=0.92)

    res_styles = {
        '1°': {'color': '#364FC7', 'ls': '-',  'lw': 2.0, 'alpha': 0.95},
        '1/4°': {'color': '#C92A2A', 'ls': '--', 'lw': 2.0, 'alpha': 0.95},
        '1/12°': {'color': '#FD7E14', 'ls': '-.', 'lw': 2.0, 'alpha': 0.95},
        'NSIDC': {'color': 'gray', 'ls': '-', 'lw': 2.6, 'alpha': 1.0},
    }

    # Compute obs once for this event
    df_obs = compute_daily_regional_extent_chunked(
        sic_da=daily_obs_da,
        region_names=region_names,
        carea=carea,
        lon=lon,
        lat=lat,
        start_date=event_spec['start'],
        end_date=event_spec['end'],
        hemisphere=hemisphere,
        curvlinear=curvlinear,
        threshold=15.0,
        chunk_days=chunk_days
    )

    # Compute all model data once for this event
    event_frames = {}
    for res_name, sic_da in daily_model_dict.items():
        event_frames[res_name] = compute_daily_regional_extent_chunked(
            sic_da=sic_da,
            region_names=region_names,
            carea=carea,
            lon=lon,
            lat=lat,
            start_date=event_spec['start'],
            end_date=event_spec['end'],
            hemisphere=hemisphere,
            curvlinear=curvlinear,
            threshold=15.0,
            chunk_days=chunk_days
        )

    letters = list('abcdefghijklmnopqrstuvwxyz')

    for i, region in enumerate(region_names):
        ax = axes.flat[i]

        # Obs
        ax.plot(
            df_obs.index,
            df_obs[region].values,
            color=res_styles['NSIDC']['color'],
            linestyle=res_styles['NSIDC']['ls'],
            linewidth=res_styles['NSIDC']['lw'],
            alpha=res_styles['NSIDC']['alpha'],
            label='NSIDC',
            zorder=4
        )

        # Models
        for res_name, df in event_frames.items():
            sty = res_styles[res_name]
            ax.plot(
                df.index,
                df[region].values,
                color=sty['color'],
                linestyle=sty['ls'],
                linewidth=sty['lw'],
                alpha=sty['alpha'],
                label=res_name,
                zorder=3
            )

        ax.set_title(region, fontweight='bold')
        ax.text(
            0.01, 1.02, letters[i],
            transform=ax.transAxes,
            ha='left', va='bottom',
            fontweight='bold'
        )
        ax.set_ylabel(r'Extent [million km$^2$]')
        ax.grid(True, which='major', alpha=0.22, linewidth=0.7)
        ax.grid(True, which='minor', alpha=0.10, linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
        ax.tick_params(axis='x', rotation=35)

    for j in range(nreg, nrows * ncols):
        axes.flat[j].axis('off')

    handles, labels = axes.flat[0].get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h

    order = ['NSIDC', '1°', '1/4°', '1/12°']
    fig.legend(
        [seen[k] for k in order if k in seen],
        [k for k in order if k in seen],
        ncol=4,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.02),
        frameon=False,
        handlelength=3.0,
        columnspacing=1.6
    )

    if hemisphere.lower() == 'nh':
        supt = f"Arctic regional daily sea-ice extent ({event_spec['label']})"
    else:
        supt = f"Antarctic regional daily sea-ice extent ({event_spec['label']})"

    fig.suptitle(supt, y=0.98, fontweight='bold')

    fig.savefig(fname, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close(fig)

# -----------------------------------------------------------------------------
# Event specifications
# -----------------------------------------------------------------------------

arctic_daily_events = [
    {'start': '2007-08-01', 'end': '2007-09-30', 'label': 'Aug–Sep 2007'},
    {'start': '2012-08-01', 'end': '2012-09-30', 'label': 'Aug–Sep 2012'},
]

antarctic_daily_events = [
    {'start': '2022-01-01', 'end': '2022-03-31', 'label': 'Jan–Mar 2022'},
    {'start': '2023-05-01', 'end': '2023-07-31', 'label': 'May–Jul 2023'},
]

daily_models_nh = {
    '1°': sic_daily_eorca1_nh,
    '1/4°': sic_daily_eorca025_nh,
    '1/12°': sic_daily_eorca12_nh,
}

daily_models_sh = {
    '1°': sic_daily_eorca1_sh,
    '1/4°': sic_daily_eorca025_sh,
    '1/12°': sic_daily_eorca12_sh,
}

arctic_regions_no_pan = [r for r in regions if r != 'pan-Arctic']
antarctic_regions_no_pan = [r for r in regions_sh if r != 'pan-Antarctic']


# -----------------------------------------------------------------------------
# Run figure calls
# -----------------------------------------------------------------------------

# Arctic pan-Arctic only, two dates in one figure
plot_daily_pan_hemisphere_two_panel_with_obs(
    event_specs=arctic_daily_events,
    daily_model_dict=daily_models_nh,
    daily_obs_da=sic_daily_obs_nh,
    pan_region_name='pan-Arctic',
    carea=carea_nh,
    lon=lon_nh,
    lat=lat_nh,
    hemisphere='nh',
    fname='Fig_arctic_daily_panArctic_2007_2012_with_obs.png',
    curvlinear='yes',
    chunk_days=30
)

# Arctic regional subplots, one figure per event, excluding pan-Arctic
plot_daily_regions_subplots_single_event_with_obs(
    event_spec=arctic_daily_events[0],
    daily_model_dict=daily_models_nh,
    daily_obs_da=sic_daily_obs_nh,
    region_names=arctic_regions_no_pan,
    carea=carea_nh,
    lon=lon_nh,
    lat=lat_nh,
    hemisphere='nh',
    fname='Fig_arctic_daily_regions_2007_with_obs.png',
    curvlinear='yes',
    chunk_days=30
)

plot_daily_regions_subplots_single_event_with_obs(
    event_spec=arctic_daily_events[1],
    daily_model_dict=daily_models_nh,
    daily_obs_da=sic_daily_obs_nh,
    region_names=arctic_regions_no_pan,
    carea=carea_nh,
    lon=lon_nh,
    lat=lat_nh,
    hemisphere='nh',
    fname='Fig_arctic_daily_regions_2012_with_obs.png',
    curvlinear='yes',
    chunk_days=30
)

# Antarctic pan-Antarctic only, two dates in one figure
plot_daily_pan_hemisphere_two_panel_with_obs(
    event_specs=antarctic_daily_events,
    daily_model_dict=daily_models_sh,
    daily_obs_da=sic_daily_obs_sh,
    pan_region_name='pan-Antarctic',
    carea=carea_sh,
    lon=lon_sh,
    lat=lat_sh,
    hemisphere='sh',
    fname='Fig_antarctic_daily_panAntarctic_2022_2023_with_obs.png',
    curvlinear='yes',
    chunk_days=30
)

# Antarctic regional subplots, one figure per event, excluding pan-Antarctic
plot_daily_regions_subplots_single_event_with_obs(
    event_spec=antarctic_daily_events[0],
    daily_model_dict=daily_models_sh,
    daily_obs_da=sic_daily_obs_sh,
    region_names=antarctic_regions_no_pan,
    carea=carea_sh,
    lon=lon_sh,
    lat=lat_sh,
    hemisphere='sh',
    fname='Fig_antarctic_daily_regions_2022_with_obs.png',
    curvlinear='yes',
    chunk_days=30
)

plot_daily_regions_subplots_single_event_with_obs(
    event_spec=antarctic_daily_events[1],
    daily_model_dict=daily_models_sh,
    daily_obs_da=sic_daily_obs_sh,
    region_names=antarctic_regions_no_pan,
    carea=carea_sh,
    lon=lon_sh,
    lat=lat_sh,
    hemisphere='sh',
    fname='Fig_antarctic_daily_regions_2023_with_obs.png',
    curvlinear='yes',
    chunk_days=30
)

## =============================================================================
# ANOMALY APPROACH
# =============================================================================

# -----------------------------------------------------------------------------
# Chunked daily observation reads
# -----------------------------------------------------------------------------

daily_obs_dir = '/Users/dtopal/scratch/projects/obs-data/daily-sic-v5/'
ifile_daily_obs_nh = daily_obs_dir + 'sic_psn25_20000101-20241231.nc'
ifile_daily_obs_sh = daily_obs_dir + 'sic_pss25_20000101-20241231.nc'


def _find_time_name(ds):
    for cand in ['time', 'time_counter', 'tdim', 't']:
        if cand in ds.coords or cand in ds.dims:
            return cand
    raise ValueError('No recognised time coordinate found.')


def _find_daily_sic_var(ds):
    """
    Try to identify the daily SIC variable automatically.
    """
    preferred = [
        'cdr_seaice_conc',
        'seaice_conc_cdr',
        'nsidc_cdr_seaice_conc',
        'sic',
        'siconc',
        'seaice_conc',
    ]
    for name in preferred:
        if name in ds.data_vars:
            return name

    for name, da in ds.data_vars.items():
        if da.ndim >= 3 and ('conc' in name.lower() or 'ice' in name.lower() or 'sic' in name.lower()):
            return name

    raise ValueError('Could not identify daily SIC variable in observation file.')


def open_daily_obs_sic_chunked(path, chunk_days=30):
    ds0 = xr.open_dataset(path)
    time_name = _find_time_name(ds0)
    var_name = _find_daily_sic_var(ds0)
    ds0.close()

    ds = xr.open_dataset(path, chunks={time_name: chunk_days})
    sic = ds[var_name]

    return ds, sic, time_name, var_name


ds_daily_obs_nh, sic_daily_obs_nh, time_daily_obs_nh, var_daily_obs_nh = open_daily_obs_sic_chunked(
    ifile_daily_obs_nh, chunk_days=30
)
ds_daily_obs_sh, sic_daily_obs_sh, time_daily_obs_sh, var_daily_obs_sh = open_daily_obs_sic_chunked(
    ifile_daily_obs_sh, chunk_days=30
)


def _normalize_daily_sic_block(sic_block):
    """Ensure daily SIC is numpy in percent."""
    sic_block = np.asarray(sic_block, dtype=float)
    if np.nanmax(sic_block) <= 1.0:
        sic_block = sic_block * 100.0
    return sic_block


def _select_time_coord(da):
    """Return the time coordinate name."""
    for cand in ['time_counter', 'time', 't', 'tdim']:
        if cand in da.coords or cand in da.dims:
            return cand
    raise ValueError("Could not identify time coordinate in daily SIC DataArray.")


def _build_region_mask_2d(region, lat, lon, hemisphere='nh', curvlinear='yes'):
    """
    Build a fixed 2D boolean mask for a single region on the target grid.
    """
    dummy = np.ones((1,) + np.asarray(lat).shape, dtype=float)

    if hemisphere.lower() == 'nh':
        masked = regionmask_arctic_seaice(dummy, region, lat, lon, curvlinear)
    else:
        masked = regionmask_antarctica_seaice(dummy, region, lat, lon, curvlinear)

    return np.isfinite(masked[0])


def compute_daily_regional_extent_chunked(
    sic_da,
    region_names,
    carea,
    lon,
    lat,
    start_date,
    end_date,
    hemisphere='nh',
    curvlinear='yes',
    threshold=15.0,
    chunk_days=30
):
    """
    Compute daily regional SIE from a lazily opened xarray DataArray without
    loading the full period into memory at once.

    Returns
    -------
    pandas.DataFrame
        Index: daily timestamps
        Columns: region_names
        Units: million km^2
    """
    time_name = _select_time_coord(sic_da)
    sic_sel = sic_da.sel({time_name: slice(start_date, end_date)})

    times_sel = pd.to_datetime(np.asarray(sic_sel[time_name].values))
    ntime = len(times_sel)

    if ntime == 0:
        raise ValueError(f"No daily data found between {start_date} and {end_date}")

    carea_np = np.asarray(carea)

    region_masks = {
        reg: _build_region_mask_2d(reg, lat, lon, hemisphere=hemisphere, curvlinear=curvlinear)
        for reg in region_names
    }

    out = {reg: np.full(ntime, np.nan, dtype=float) for reg in region_names}

    for i0 in range(0, ntime, chunk_days):
        i1 = min(i0 + chunk_days, ntime)

        sic_chunk = sic_sel.isel({time_name: slice(i0, i1)}).load().values
        sic_chunk = _normalize_daily_sic_block(sic_chunk)

        for reg in region_names:
            mask2d = region_masks[reg]
            sic_reg = np.where(mask2d[np.newaxis, :, :], sic_chunk, np.nan)
            out[reg][i0:i1] = compute_extent(sic_reg, carea_np, threshold, 1)

    return pd.DataFrame(out, index=times_sel)


def _drop_feb29_and_add_doy(df):
    """
    Remove Feb 29 so all years are aligned on a 365-day climatology.
    Adds doy_noleap column ranging from 1..365.
    """
    out = df.copy()
    is_feb29 = (out.index.month == 2) & (out.index.day == 29)
    out = out.loc[~is_feb29].copy()

    doy = out.index.dayofyear.values.astype(int)
    after_feb28_leap = out.index.is_leap_year & (out.index.month > 2)
    doy[after_feb28_leap] = doy[after_feb28_leap] - 1

    out['doy_noleap'] = doy
    return out


def smooth_daily_climatology_circular(df_clim, win1=11, win2=31):
    """
    Apply circular double smoothing to a 365-day climatology DataFrame.

    Parameters
    ----------
    df_clim : pandas.DataFrame
        Raw 365-day climatology indexed by doy_noleap = 1..365.
    win1 : int
        First centered running-mean window (default 11 days).
    win2 : int
        Second centered running-mean window (default 31 days).

    Returns
    -------
    pandas.DataFrame
        Double-smoothed 365-day climatology with same index/columns as df_clim.

    Notes
    -----
    Circular padding is used so late December and early January are treated
    as neighbours.
    """
    if len(df_clim) != 365:
        raise ValueError("df_clim must have exactly 365 rows.")
    if win1 % 2 == 0 or win2 % 2 == 0:
        raise ValueError("win1 and win2 must be odd integers for centered smoothing.")

    pad = max(win1 // 2, win2 // 2)

    df_ext = pd.concat(
        [df_clim.iloc[-pad:], df_clim, df_clim.iloc[:pad]],
        axis=0
    )

    df_s1 = df_ext.rolling(window=win1, center=True, min_periods=win1).mean()
    df_s2 = df_s1.rolling(window=win2, center=True, min_periods=win2).mean()

    df_out = df_s2.iloc[pad:pad + 365].copy()
    df_out.index = df_clim.index

    return df_out

def build_daily_regional_extent_cache(
    daily_products_dict,
    region_names,
    carea,
    lon,
    lat,
    full_start='2000-01-01',
    full_end='2024-12-31',
    hemisphere='nh',
    curvlinear='yes',
    threshold=15.0,
    chunk_days=30,
    clim_smooth_win1=11,
    clim_smooth_win2=31
):
    """
    For each product, compute full-period daily regional SIE once and store:
      - raw daily series
      - no-leap version with doy_noleap
      - raw daily climatology
      - double-smoothed daily climatology
    """
    cache = {}

    for prod_name, sic_da in daily_products_dict.items():
        print(f'Building daily cache for {hemisphere.upper()} {prod_name}')

        df_full = compute_daily_regional_extent_chunked(
            sic_da=sic_da,
            region_names=region_names,
            carea=carea,
            lon=lon,
            lat=lat,
            start_date=full_start,
            end_date=full_end,
            hemisphere=hemisphere,
            curvlinear=curvlinear,
            threshold=threshold,
            chunk_days=chunk_days
        )

        df_full_noleap = _drop_feb29_and_add_doy(df_full)

        # Raw 365-day climatology
        df_clim_raw = df_full_noleap.groupby('doy_noleap')[region_names].mean()

        # Double-smoothed 365-day climatology (11-day then 31-day by default)
        df_clim = smooth_daily_climatology_circular(
            df_clim_raw,
            win1=clim_smooth_win1,
            win2=clim_smooth_win2
        )

        cache[prod_name] = {
            'full': df_full,
            'full_noleap': df_full_noleap,
            'clim_raw': df_clim_raw,
            'clim': df_clim,
            'clim_smooth_win1': clim_smooth_win1,
            'clim_smooth_win2': clim_smooth_win2,
        }

    return cache


def extract_event_anomaly_from_cache(cache_entry, region_names, event_start, event_end):
    """
    Use precomputed double-smoothed climatology to get raw event series
    and anomalies quickly.

    Returns
    -------
    df_event : pandas.DataFrame
        Raw event-period daily SIE, after removing Feb 29 if present
    df_anom : pandas.DataFrame
        Event-period daily SIE anomalies relative to smoothed climatology
    """
    df_full = cache_entry['full']
    df_clim = cache_entry['clim']

    df_event = df_full.loc[pd.Timestamp(event_start):pd.Timestamp(event_end), region_names].copy()
    df_event_tmp = _drop_feb29_and_add_doy(df_event)

    clim_for_event = df_clim.loc[df_event_tmp['doy_noleap'].values, region_names].copy()
    clim_for_event.index = df_event_tmp.index

    df_anom = df_event_tmp[region_names] - clim_for_event

    return df_event_tmp[region_names], df_anom


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------

def plot_daily_pan_hemisphere_two_panel_anom_with_obs_cached(
    event_specs,
    cache,
    pan_region_name,
    hemisphere='nh',
    fname='daily_pan_two_panel_anom_with_obs.png'
):
    """
    Two-panel figure showing only pan-Arctic or pan-Antarctic daily SIE anomalies.
    Uses cached double-smoothed daily climatologies and event extraction.
    """

    styles = {
        'Obs':  {'color': 'gray',   'ls': '-',  'lw': 2.8, 'alpha': 0.8},
        '1°':   {'color': '#364FC7', 'ls': '-',  'lw': 2.2, 'alpha': 0.95},
        '1/4°': {'color': '#C92A2A', 'ls': '--', 'lw': 2.2, 'alpha': 0.95},
        '1/12°':{'color': '#FD7E14', 'ls': '-.', 'lw': 2.2, 'alpha': 0.95},
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)
    fig.subplots_adjust(bottom=0.20, wspace=0.12, top=0.86)

    order = ['Obs', '1°', '1/4°', '1/12°']

    for ip, (ax, ev) in enumerate(zip(axes, event_specs)):
        for prod_name in order:
            _, df_anom = extract_event_anomaly_from_cache(
                cache_entry=cache[prod_name],
                region_names=[pan_region_name],
                event_start=ev['start'],
                event_end=ev['end']
            )

            sty = styles[prod_name]
            ax.plot(
                df_anom.index,
                df_anom[pan_region_name].values,
                color=sty['color'],
                linestyle=sty['ls'],
                linewidth=sty['lw'],
                alpha=sty['alpha'],
                label=prod_name,
                zorder=4 if prod_name == 'Obs' else 3
            )

        ax.axhline(0.0, color='0.25', linewidth=1.0, alpha=0.8, zorder=1)
        ax.set_title(ev['label'], fontweight='bold')
        ax.text(
            0.01, 1.02, ['a', 'b'][ip],
            transform=ax.transAxes,
            ha='left', va='bottom',
            fontweight='bold'
        )
        ax.set_ylabel(r'Extent anomaly [million km$^2$]')
        ax.grid(True, which='major', alpha=0.22, linewidth=0.7)
        ax.grid(True, which='minor', alpha=0.10, linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
        ax.tick_params(axis='x', rotation=35)

    handles, labels = axes[0].get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h

    fig.legend(
        [seen[k] for k in order if k in seen],
        [k for k in order if k in seen],
        ncol=4,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.03),
        frameon=False,
        handlelength=3.0,
        columnspacing=1.6
    )

    if hemisphere.lower() == 'nh':
        fig.suptitle('Pan-Arctic daily sea ice extent anomaly', y=0.98, fontweight='bold')
    else:
        fig.suptitle('Pan-Antarctic daily sea ice extent anomaly', y=0.98, fontweight='bold')

    fig.savefig(fname, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close(fig)


def plot_daily_regions_subplots_single_event_anom_with_obs_cached(
    event_spec,
    cache,
    region_names,
    hemisphere='nh',
    fname='daily_regions_single_event_anom_with_obs.png'
):
    """
    One figure for one event/date range.
    Separate subplot for each region.
    Uses cached double-smoothed daily climatologies and event extraction.
    """

    nreg = len(region_names)
    ncols = 2
    nrows = int(np.ceil(nreg / ncols))

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(15.0, 3.8 * nrows),
        sharex=False,
        sharey=False,
        squeeze=False
    )
    fig.subplots_adjust(bottom=0.12, hspace=0.34, wspace=0.18, top=0.92)

    styles = {
        'Obs':  {'color': 'gray',   'ls': '-',  'lw': 2.6, 'alpha': 0.8},
        '1°':   {'color': '#364FC7', 'ls': '-',  'lw': 2.0, 'alpha': 0.95},
        '1/4°': {'color': '#C92A2A', 'ls': '--', 'lw': 2.0, 'alpha': 0.95},
        '1/12°':{'color': '#FD7E14', 'ls': '-.', 'lw': 2.0, 'alpha': 0.95},
    }

    order = ['Obs', '1°', '1/4°', '1/12°']

    event_anoms = {}
    for prod_name in order:
        _, df_anom = extract_event_anomaly_from_cache(
            cache_entry=cache[prod_name],
            region_names=region_names,
            event_start=event_spec['start'],
            event_end=event_spec['end']
        )
        event_anoms[prod_name] = df_anom

    letters = list('abcdefghijklmnopqrstuvwxyz')

    for i, region in enumerate(region_names):
        ax = axes.flat[i]

        for prod_name in order:
            df_anom = event_anoms[prod_name]
            sty = styles[prod_name]

            ax.plot(
                df_anom.index,
                df_anom[region].values,
                color=sty['color'],
                linestyle=sty['ls'],
                linewidth=sty['lw'],
                alpha=sty['alpha'],
                label=prod_name,
                zorder=4 if prod_name == 'Obs' else 3
            )

        ax.axhline(0.0, color='0.25', linewidth=1.0, alpha=0.8, zorder=1)
        ax.set_title(region, fontweight='bold')
        ax.text(
            0.01, 1.02, letters[i],
            transform=ax.transAxes,
            ha='left', va='bottom',
            fontweight='bold'
        )
        ax.set_ylabel(r'Extent anomaly [million km$^2$]')
        ax.grid(True, which='major', alpha=0.22, linewidth=0.7)
        ax.grid(True, which='minor', alpha=0.10, linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
        ax.tick_params(axis='x', rotation=35)

    for j in range(nreg, nrows * ncols):
        axes.flat[j].axis('off')

    handles, labels = axes.flat[0].get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h

    fig.legend(
        [seen[k] for k in order if k in seen],
        [k for k in order if k in seen],
        ncol=4,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.02),
        frameon=False,
        handlelength=3.0,
        columnspacing=1.6
    )

    if hemisphere.lower() == 'nh':
        supt = f"Arctic regional daily sea ice extent anomalies ({event_spec['label']})"
    else:
        supt = f"Antarctic regional daily sea ice extent anomalies ({event_spec['label']})"

    fig.suptitle(supt, y=0.98, fontweight='bold')

    fig.savefig(fname, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close(fig)


# -----------------------------------------------------------------------------
# Event specifications
# -----------------------------------------------------------------------------

arctic_daily_events = [
    {'start': '2007-08-01', 'end': '2007-09-30', 'label': 'Aug–Sep 2007'},
    {'start': '2012-08-01', 'end': '2012-09-30', 'label': 'Aug–Sep 2012'},
]

antarctic_daily_events = [
    {'start': '2022-01-01', 'end': '2022-03-31', 'label': 'Jan–Mar 2022'},
    {'start': '2023-05-01', 'end': '2023-07-31', 'label': 'May–Jul 2023'},
]

daily_products_nh_all = {
    'Obs': sic_daily_obs_nh,
    '1°': sic_daily_eorca1_nh,
    '1/4°': sic_daily_eorca025_nh,
    '1/12°': sic_daily_eorca12_nh,
}

daily_products_sh_all = {
    'Obs': sic_daily_obs_sh,
    '1°': sic_daily_eorca1_sh,
    '1/4°': sic_daily_eorca025_sh,
    '1/12°': sic_daily_eorca12_sh,
}

arctic_regions_no_pan = [r for r in regions if r != 'pan-Arctic']
antarctic_regions_no_pan = [r for r in regions_sh if r != 'pan-Antarctic']


# -----------------------------------------------------------------------------
# Build caches once (ONLY ONCE!!!)
# -----------------------------------------------------------------------------

daily_cache_nh = build_daily_regional_extent_cache(
    daily_products_dict=daily_products_nh_all,
    region_names=regions,
    carea=carea_nh,
    lon=lon_nh,
    lat=lat_nh,
    full_start='2000-01-01',
    full_end='2024-12-31',
    hemisphere='nh',
    curvlinear='yes',
    threshold=15.0,
    chunk_days=30,
    clim_smooth_win1=11,
    clim_smooth_win2=31
)

daily_cache_sh = build_daily_regional_extent_cache(
    daily_products_dict=daily_products_sh_all,
    region_names=regions_sh,
    carea=carea_sh,
    lon=lon_sh,
    lat=lat_sh,
    full_start='2000-01-01',
    full_end='2024-12-31',
    hemisphere='sh',
    curvlinear='yes',
    threshold=15.0,
    chunk_days=30,
    clim_smooth_win1=11,
    clim_smooth_win2=31
)

# -----------------------------------------------------------------------------
# Anomaly figures
# -----------------------------------------------------------------------------

# Arctic pan-Arctic only, two dates in one figure
plot_daily_pan_hemisphere_two_panel_anom_with_obs_cached(
    event_specs=arctic_daily_events,
    cache=daily_cache_nh,
    pan_region_name='pan-Arctic',
    hemisphere='nh',
    fname='Fig_arctic_daily_panArctic_anom_2007_2012_with_obs.png'
)

# Arctic regional subplots, one figure per event, excluding pan-Arctic
plot_daily_regions_subplots_single_event_anom_with_obs_cached(
    event_spec=arctic_daily_events[0],
    cache=daily_cache_nh,
    region_names=arctic_regions_no_pan,
    hemisphere='nh',
    fname='Fig_arctic_daily_regions_anom_2007_with_obs.png'
)

plot_daily_regions_subplots_single_event_anom_with_obs_cached(
    event_spec=arctic_daily_events[1],
    cache=daily_cache_nh,
    region_names=arctic_regions_no_pan,
    hemisphere='nh',
    fname='Fig_arctic_daily_regions_anom_2012_with_obs.png'
)

# Antarctic pan-Antarctic only, two dates in one figure
plot_daily_pan_hemisphere_two_panel_anom_with_obs_cached(
    event_specs=antarctic_daily_events,
    cache=daily_cache_sh,
    pan_region_name='pan-Antarctic',
    hemisphere='sh',
    fname='Fig_antarctic_daily_panAntarctic_anom_2022_2023_with_obs.png'
)

# Antarctic regional subplots, one figure per event, excluding pan-Antarctic
plot_daily_regions_subplots_single_event_anom_with_obs_cached(
    event_spec=antarctic_daily_events[0],
    cache=daily_cache_sh,
    region_names=antarctic_regions_no_pan,
    hemisphere='sh',
    fname='Fig_antarctic_daily_regions_anom_2022_with_obs.png'
)

plot_daily_regions_subplots_single_event_anom_with_obs_cached(
    event_spec=antarctic_daily_events[1],
    cache=daily_cache_sh,
    region_names=antarctic_regions_no_pan,
    hemisphere='sh',
    fname='Fig_antarctic_daily_regions_anom_2023_with_obs.png'
)



# =============================================================================
# MELT ONSET AND FREEZE ONSET CLIMATOLOGIES (ARCTIC, 2000-2024)
# =============================================================================


def first_continuous_melt_day(sic_series, time_array, consec_days=5, sic_thresh=0.95):
    melt = sic_series < sic_thresh  # Melt days (below threshold)
    count = 0
    for i in range(len(melt)):
        if melt[i]:
            count += 1
            if count >= consec_days:
                start_idx = i - consec_days + 1
                return pd.to_datetime(time_array[start_idx]).dayofyear
        else:
            count = 0
    return np.nan

def detect_continuous_melt_day_spatial(sic_year, time_array, consec_days=5, sic_thresh=0.95):
    continuous_onset = xr.apply_ufunc(
        first_continuous_melt_day,
        sic_year,
        input_core_dims=[['time_counter']],
        kwargs={'time_array': time_array, 'consec_days': consec_days, 'sic_thresh': sic_thresh},
        vectorize=True,
        dask='parallelized',
        output_dtypes=[float],
    )
    return continuous_onset

def detect_freeze_onset_derivative_fast(sic_year, time_array, start_day=180, min_continuous_days=5):
    """
    Vectorized version: Input shapes:
    - sic_year: (time, lat, lon)
    - time_array: (time,)
    
    Returns:
    - onset: (lat, lon) array of freeze onset DOY for that year
    """

    # Convert SIC to fraction if needed
    if np.nanmax(sic_year) > 1:
        sic_year = sic_year / 100.0

    # Compute day of year for time_array once
    doy = np.array([pd.Timestamp(t).dayofyear for t in time_array])

    # Filter for days after start_day
    valid = doy >= start_day
    sic_valid = sic_year[valid, ...]
    doy_valid = doy[valid]

    nt, ny, nx = sic_valid.shape
    onset = np.full((ny, nx), np.nan)

    # For each grid cell, find last minimum index in valid period, then check for continuous increase after it
    for j in range(ny):
        for i in range(nx):
            series = sic_valid[:, j, i]
            if np.all(np.isnan(series)):
                continue
            min_idx = np.nanargmin(series)

            # Check for continuous increase segment of length min_continuous_days + 1 after min_idx
            for start in range(min_idx, nt - min_continuous_days):
                segment = series[start:start + min_continuous_days + 1]
                if np.all(np.diff(segment) > 0):
                    onset[j, i] = doy_valid[start]
                    break

    return onset

def detect_freeze_onset_all_years(sic_da, start_day=180, min_continuous_days=5):
    years = np.unique(sic_da['time_counter.year'].values)
    
    onsets = []
    for year in years:
        print(f"Processing year {year}...")
        ds_year = sic_da.sel(time_counter=sic_da['time_counter.year'] == year)
        time_array = ds_year['time_counter'].values
        
        onset = detect_freeze_onset_derivative_fast(ds_year.values, time_array, start_day, min_continuous_days)
        onsets.append(onset)

    onsets = np.stack(onsets, axis=0)
    return onsets  

# -----------------------------------------------------------------------------
# Helpers for onset climatology
# -----------------------------------------------------------------------------

def _standardise_daily_sic_for_onset(sic_da):
    """
    Return daily SIC as DataArray with:
      - time coordinate named 'time_counter'
      - SIC in fraction [0, 1]
      - only years 2000-2024
      - sorted time
    """
    da = sic_da.copy()

    # Ensure time coordinate is called time_counter
    time_name = _select_time_coord(da)
    if time_name != 'time_counter':
        da = da.rename({time_name: 'time_counter'})

    da = da.sortby('time_counter')
    da = da.sel(time_counter=slice('2000-01-01', '2024-12-31'))

    # Convert to fraction if needed
    da = da.astype(float)
    vmax = da.max(skipna=True).compute().item() if hasattr(da.data, 'chunks') else float(da.max(skipna=True).values)
    if vmax > 1.0:
        da = da / 100.0

    return da


def compute_melt_onset_all_years(sic_da, consec_days=5, sic_thresh=0.95):
    sic_da = _standardise_daily_sic_for_onset(sic_da)
    years = np.unique(sic_da['time_counter.year'].values)

    onsets = []
    for year in years:
        print(f"Processing melt onset year {year}...")
        ds_year = sic_da.sel(time_counter=sic_da['time_counter.year'] == year)
        ds_year = ds_year.load()

        time_array = ds_year['time_counter'].values

        onset = detect_continuous_melt_day_spatial(
            ds_year,
            time_array=time_array,
            consec_days=consec_days,
            sic_thresh=sic_thresh
        )

        onsets.append(np.asarray(onset))

    onsets = np.stack(onsets, axis=0)
    return years, onsets


def compute_freeze_onset_all_years_da(sic_da, start_day=180, min_continuous_days=5):
    """
    Wrapper around your detect_freeze_onset_all_years for a daily SIC DataArray.
    Returns:
      years  : 1D numpy array
      onsets : numpy array with shape (year, y, x)
    """
    sic_da = _standardise_daily_sic_for_onset(sic_da)
    years = np.unique(sic_da['time_counter.year'].values)
    onsets = detect_freeze_onset_all_years(
        sic_da,
        start_day=start_day,
        min_continuous_days=min_continuous_days
    )
    return years, onsets


def build_onset_ds(onset_years, onset_stack, onset_clim, template_da, varname):
    """
    Build an xarray Dataset for saving annual onset maps and climatology.
    """
    template_da = _standardise_daily_sic_for_onset(template_da)

    # infer spatial dims from template
    spatial_dims = [d for d in template_da.dims if d != 'time_counter']
    if len(spatial_dims) != 2:
        raise ValueError(f"Expected 2 spatial dims, got {spatial_dims}")

    ydim, xdim = spatial_dims

    ds = xr.Dataset(
        {
            f'{varname}_yearly': (('year', ydim, xdim), onset_stack),
            f'{varname}_climatology': ((ydim, xdim), onset_clim),
        },
        coords={
            'year': onset_years,
            ydim: template_da[ydim],
            xdim: template_da[xdim],
        }
    )

    # Keep lon/lat coordinates if present
    for cname in template_da.coords:
        if cname not in ds.coords and cname != 'time_counter':
            if set(template_da[cname].dims).issubset(set(ds.dims)):
                ds = ds.assign_coords({cname: template_da[cname]})

    return ds


def _plot_onset_panel(ax, data2d, title, vmin, vmax, cmap, cbar_label=None):
    ax.set_boundary(circle, transform=ax.transAxes)

    p = ax.pcolormesh(
        lon_nh,
        lat_nh,
        data2d,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        zorder=3
    )

    ax.set_title(title)
    ax.set_extent([0, 359, 60, 90], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, color=PLOT_STYLE['land_color'], zorder=4)
    ax.coastlines(resolution='10m', linewidth=0.4, zorder=5)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        zorder=6,
        linewidth=0.8,
        color='gray',
        alpha=0.4,
        linestyle='-'
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.ylocator = mticker.FixedLocator([60, 70, 80, 90])

    return p


def make_onset_climatology_figure(data_dict, onset_type, fname):
    """
    data_dict keys must be:
      'NSIDC CDR', '1°', '1/4°', '1/12°'
    """
    proj = ccrs.NorthPolarStereo()
    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10),
        subplot_kw={'projection': proj}
    )

    if onset_type == 'melt':
        vmin, vmax = 60, 260
        cmap = cmocean.cm.thermal
        suptitle = 'Arctic melt onset climatology (2000-2024)'
        cbar_label = 'Day of year'
    elif onset_type == 'freeze':
        vmin, vmax = 180, 365
        cmap = cmocean.cm.ice_r
        suptitle = 'Arctic freeze onset climatology (2000-2024)'
        cbar_label = 'Day of year'
    else:
        raise ValueError("onset_type must be 'melt' or 'freeze'")

    order = ['NSIDC CDR', '1°', '1/4°', '1/12°']
    pcs = []

    for ax, name in zip(axes.flat, order):
        pc = _plot_onset_panel(
            ax=ax,
            data2d=data_dict[name],
            title=name,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap
        )
        pcs.append(pc)

    cbar = fig.colorbar(
        pcs[-1],
        ax=axes.ravel().tolist(),
        orientation='horizontal',
        shrink=0.85,
        pad=0.06
    )
    cbar.set_label(cbar_label)

    fig.suptitle(suptitle, y=0.98, fontweight='bold')
    fig.savefig(fname, bbox_inches='tight', dpi=300)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Daily SIC products to use
# -----------------------------------------------------------------------------

daily_onset_products_nh = {
    'NSIDC CDR': sic_daily_obs_nh,
    '1°': sic_daily_eorca1_nh,
    '1/4°': sic_daily_eorca025_nh,
    '1/12°': sic_daily_eorca12_nh,
}


# -----------------------------------------------------------------------------
# Compute annual onset maps and climatologies
# -----------------------------------------------------------------------------

melt_results_nh = {}
freeze_results_nh = {}

for prod_name, sic_da in daily_onset_products_nh.items():
    print(f'\nComputing Arctic melt onset for {prod_name}...')
    years_melt, melt_yearly = compute_melt_onset_all_years(
        sic_da,
        consec_days=5,
        sic_thresh=0.95
    )
    melt_clim = np.nanmean(melt_yearly, axis=0)

    melt_results_nh[prod_name] = {
        'years': years_melt,
        'yearly': melt_yearly,
        'clim': melt_clim,
    }

    print(f'Computing Arctic freeze onset for {prod_name}...')
    years_freeze, freeze_yearly = compute_freeze_onset_all_years_da(
        sic_da,
        start_day=180,
        min_continuous_days=5
    )
    freeze_clim = np.nanmean(freeze_yearly, axis=0)

    freeze_results_nh[prod_name] = {
        'years': years_freeze,
        'yearly': freeze_yearly,
        'clim': freeze_clim,
    }


# -----------------------------------------------------------------------------
# Save yearly onset maps + climatologies to NetCDF
# -----------------------------------------------------------------------------

for prod_name, sic_da in daily_onset_products_nh.items():
    safe_name = (
        prod_name.replace(' ', '_')
                 .replace('/', 'p')
                 .replace('°', 'deg')
    )

    ds_melt = build_onset_ds(
        onset_years=melt_results_nh[prod_name]['years'],
        onset_stack=melt_results_nh[prod_name]['yearly'],
        onset_clim=melt_results_nh[prod_name]['clim'],
        template_da=sic_da,
        varname='melt_onset'
    )
    ds_melt.to_netcdf(f'Arctic_melt_onset_climatology_2000_2024_{safe_name}.nc')

    ds_freeze = build_onset_ds(
        onset_years=freeze_results_nh[prod_name]['years'],
        onset_stack=freeze_results_nh[prod_name]['yearly'],
        onset_clim=freeze_results_nh[prod_name]['clim'],
        template_da=sic_da,
        varname='freeze_onset'
    )
    ds_freeze.to_netcdf(f'Arctic_freeze_onset_climatology_2000_2024_{safe_name}.nc')


# -----------------------------------------------------------------------------
# Build climatology maps for plotting
# -----------------------------------------------------------------------------

melt_clim_maps_nh = {
    k: v['clim'] for k, v in melt_results_nh.items()
}

freeze_clim_maps_nh = {
    k: v['clim'] for k, v in freeze_results_nh.items()
}


# -----------------------------------------------------------------------------
# Plot figures
# -----------------------------------------------------------------------------

make_onset_climatology_figure(
    data_dict=melt_clim_maps_nh,
    onset_type='melt',
    fname='Fig_arctic_melt_onset_climatology_2000_2024.png'
)

make_onset_climatology_figure(
    data_dict=freeze_clim_maps_nh,
    onset_type='freeze',
    fname='Fig_arctic_freeze_onset_climatology_2000_2024.png'
)


# =============================================================================
# READ SAVED ONSET NETCDFS AND PLOT PAN-ARCTIC KDEs
# =============================================================================

import seaborn as sns

sns.set_style("whitegrid")

def _read_clim_from_onset_netcdf(ncfile, varname):
    ds = xr.open_dataset(ncfile)
    arr = ds[varname].values
    ds.close()
    return arr

def _flatten_valid(arr):
    vals = np.asarray(arr).ravel()
    return vals[np.isfinite(vals)]

# -------------------------------------------------------------------------
# Read back Arctic melt onset climatologies
# -------------------------------------------------------------------------
melt_clim_nsidc = _read_clim_from_onset_netcdf(
    'Arctic_melt_onset_climatology_2000_2024_NSIDC_CDR.nc',
    'melt_onset_climatology'
)
melt_clim_eorca1 = _read_clim_from_onset_netcdf(
    'Arctic_melt_onset_climatology_2000_2024_1deg.nc',
    'melt_onset_climatology'
)
melt_clim_eorca025 = _read_clim_from_onset_netcdf(
    'Arctic_melt_onset_climatology_2000_2024_1p4deg.nc',
    'melt_onset_climatology'
)
melt_clim_eorca12 = _read_clim_from_onset_netcdf(
    'Arctic_melt_onset_climatology_2000_2024_1p12deg.nc',
    'melt_onset_climatology'
)

# -------------------------------------------------------------------------
# Read back Arctic freeze onset climatologies
# -------------------------------------------------------------------------
freeze_clim_nsidc = _read_clim_from_onset_netcdf(
    'Arctic_freeze_onset_climatology_2000_2024_NSIDC_CDR.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca1 = _read_clim_from_onset_netcdf(
    'Arctic_freeze_onset_climatology_2000_2024_1deg.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca025 = _read_clim_from_onset_netcdf(
    'Arctic_freeze_onset_climatology_2000_2024_1p4deg.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca12 = _read_clim_from_onset_netcdf(
    'Arctic_freeze_onset_climatology_2000_2024_1p12deg.nc',
    'freeze_onset_climatology'
)

APRIL_1_DOY = 31

melt_clim_nsidc = np.where(melt_clim_nsidc < APRIL_1_DOY, np.nan, melt_clim_nsidc)
melt_clim_eorca1 = np.where(melt_clim_eorca1 < APRIL_1_DOY, np.nan, melt_clim_eorca1)
melt_clim_eorca025 = np.where(melt_clim_eorca025 < APRIL_1_DOY, np.nan, melt_clim_eorca025)
melt_clim_eorca12 = np.where(melt_clim_eorca12 < APRIL_1_DOY, np.nan, melt_clim_eorca12)

melt_dist = {
    'NSIDC CDR': _flatten_valid(melt_clim_nsidc),
    '1°': _flatten_valid(melt_clim_eorca1),
    '1/4°': _flatten_valid(melt_clim_eorca025),
    '1/12°': _flatten_valid(melt_clim_eorca12),
}

melt_dist = {
    'NSIDC CDR': _flatten_valid(melt_clim_nsidc),
    '1°': _flatten_valid(melt_clim_eorca1),
    '1/4°': _flatten_valid(melt_clim_eorca025),
    '1/12°': _flatten_valid(melt_clim_eorca12),
}

freeze_dist = {
    'NSIDC CDR': _flatten_valid(freeze_clim_nsidc),
    '1°': _flatten_valid(freeze_clim_eorca1),
    '1/4°': _flatten_valid(freeze_clim_eorca025),
    '1/12°': _flatten_valid(freeze_clim_eorca12),
}

colors_onset = {
    'NSIDC CDR': 'black',
    '1°': '#0072B2',
    '1/4°': '#D55E00',
    '1/12°': '#009E73',
}


# =============================================================================
# Fig with both on the same panel
# =============================================================================

fig, ax = plt.subplots(1, 1, figsize=(10, 6))

line_styles = {
    'NSIDC CDR': {'color': 'black',   'linestyle': '-',  'linewidth': 2.8},
    '1°':        {'color': '#364FC7', 'linestyle': '-',  'linewidth': 2.4},
    '1/4°':      {'color': '#C92A2A', 'linestyle': '--', 'linewidth': 2.4},
    '1/12°':     {'color': '#FD7E14', 'linestyle': '-.', 'linewidth': 2.4},
}

line_styles_freeze = {
    'NSIDC CDR': {'color': 'gray',   'linestyle': '-',  'linewidth': 2.8, 'alpha': 0.8},
    '1°':        {'color': '#364FC7', 'linestyle': '-',  'linewidth': 2.4, 'alpha': 0.6},
    '1/4°':      {'color': '#C92A2A', 'linestyle': '--', 'linewidth': 2.4, 'alpha': 0.6},
    '1/12°':     {'color': '#FD7E14', 'linestyle': '-.', 'linewidth': 2.4, 'alpha': 0.6},
}

xticks = np.arange(1, 367, 15)
xtick_labels = pd.to_datetime(
    xticks, origin='2000-12-31', unit='D'
).strftime('%b %d')

# Melt KDEs
for name, vals in melt_dist.items():
    if len(vals) == 0:
        continue
    sns.kdeplot(
        vals,
        label=f'Melt ({name})',
        linewidth=line_styles[name]['linewidth'],
        color=line_styles[name]['color'],
        linestyle=line_styles[name]['linestyle'],
        ax=ax
    )

# Freeze KDEs
for name, vals in freeze_dist.items():
    if len(vals) == 0:
        continue
    sns.kdeplot(
        vals,
        label=f'Freeze ({name})',
        linewidth=line_styles_freeze[name]['linewidth'],
        color=line_styles_freeze[name]['color'],
        alpha=line_styles_freeze[name]['alpha'],
        linestyle=line_styles[name]['linestyle'],
        ax=ax
    )

ax.set_xticks(xticks)
ax.set_xticklabels(xtick_labels, rotation=45)
ax.set_xlim(1, 366)
ax.set_xlabel('Day of Year')
ax.set_ylabel('Probability Density')
ax.set_title('Pan-Arctic Melt and Freeze Onset Climatology Distributions', fontweight='bold')

ax.grid(True, which='major', alpha=0.22, linewidth=0.7)
ax.grid(True, which='minor', alpha=0.10, linewidth=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False, ncol=2)

plt.tight_layout()
plt.savefig('Fig_panArctic_melt_freeze_onset_kdes_same_axis.png', format='png', dpi=400)
plt.show()


# =============================================================================
# # ANTARCTIC MELT ONSET AND FREEZE ONSET CLIMATOLOGIES (2000-2024)
# =============================================================================

def _standardise_daily_sic_for_onset(sic_da):
    """
    Return daily SIC as DataArray with:
      - time coordinate renamed to 'time_counter'
      - SIC in fraction [0, 1]
      - sorted time
    """
    da = sic_da.copy()

    time_name = _select_time_coord(da)
    if time_name != 'time_counter':
        da = da.rename({time_name: 'time_counter'})

    da = da.sortby('time_counter').astype(float)

    vmax = da.max(skipna=True)
    if hasattr(vmax, "compute"):
        vmax = vmax.compute()
    vmax = float(vmax.values)

    if vmax > 1.0:
        da = da / 100.0

    return da


def _add_antarctic_season_year(da):
    t = pd.to_datetime(da['time_counter'].values)
    season_year = np.where(t.month >= 9, t.year, t.year - 1)
    da = da.assign_coords(season_year=('time_counter', season_year))
    return da


def _get_full_antarctic_season_years(da):

    season_years = np.unique(da['season_year'].values)
    valid_years = []

    for year in season_years:
        ds_season = da.sel(time_counter=da['season_year'] == year)
        times = pd.to_datetime(ds_season['time_counter'].values)

        if len(times) < 365:
            continue

        t0 = times[0]
        t1 = times[-1]

        if (t0.month == 9 and t0.day == 1) and (t1.month == 8 and t1.day in [30, 31]):
            valid_years.append(year)

    return np.array(valid_years)


def _season_day_array(time_array):
    return np.arange(1, len(time_array) + 1)

# -----------------------------------------------------------------------------
# Melt onset: Antarctic
# -----------------------------------------------------------------------------

def first_continuous_melt_day_seasonal(
    sic_series,
    season_day_array,
    consec_days=5,
    sic_thresh=0.95,
    start_day=120
):

    sic_series = np.asarray(sic_series, dtype=float)

    if np.all(np.isnan(sic_series)):
        return np.nan

    if np.nanmax(sic_series) > 1:
        sic_series = sic_series / 100.0

    valid = season_day_array >= start_day
    if not np.any(valid):
        return np.nan

    sic_valid = sic_series[valid]
    day_valid = season_day_array[valid]

    melt = sic_valid < sic_thresh
    count = 0

    for i in range(len(melt)):
        if melt[i]:
            count += 1
            if count >= consec_days:
                start_idx = i - consec_days + 1
                return float(day_valid[start_idx])
        else:
            count = 0

    return np.nan


def detect_continuous_melt_day_spatial_seasonal(
    sic_season,
    season_day_array,
    consec_days=5,
    sic_thresh=0.95,
    start_day=120
):
    if hasattr(sic_season.data, "chunks"):
        sic_season = sic_season.chunk({'time_counter': -1})

    continuous_onset = xr.apply_ufunc(
        first_continuous_melt_day_seasonal,
        sic_season,
        input_core_dims=[['time_counter']],
        kwargs={
            'season_day_array': season_day_array,
            'consec_days': consec_days,
            'sic_thresh': sic_thresh,
            'start_day': start_day
        },
        vectorize=True,
        dask='parallelized',
        output_dtypes=[float],
    )
    return continuous_onset


def compute_melt_onset_all_seasons_antarctic(
    sic_da,
    consec_days=5,
    sic_thresh=0.95,
    start_day=120
):
    sic_da = _standardise_daily_sic_for_onset(sic_da)
    sic_da = sic_da.sel(time_counter=slice('2000-09-01', '2024-08-31'))
    sic_da = _add_antarctic_season_year(sic_da)

    season_years = _get_full_antarctic_season_years(sic_da)

    onsets = []
    for year in season_years:
        print(f"Processing Antarctic melt onset season {year}/{year+1}...")
        ds_season = sic_da.sel(time_counter=sic_da['season_year'] == year)
        ds_season = ds_season.load()

        season_day = _season_day_array(ds_season['time_counter'].values)

        onset = detect_continuous_melt_day_spatial_seasonal(
            ds_season,
            season_day_array=season_day,
            consec_days=consec_days,
            sic_thresh=sic_thresh,
            start_day=start_day
        )

        onsets.append(np.asarray(onset))

    onsets = np.stack(onsets, axis=0)
    return season_years, onsets


# -----------------------------------------------------------------------------
# Freeze onset: Antarctic seasonal-year version, now faster via apply_ufunc
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Antarctic freeze onset:
# first day following the LAST instance of >= min_melt_days consecutive melt days
# Melt day is defined as SIC < sic_thresh
# Works on July->June seasonal years
# -----------------------------------------------------------------------------

def first_freeze_onset_after_last_melt_run_1d(
    sic_series,
    season_day_array,
    sic_thresh=0.95,
    min_melt_days=5,
    search_start_day=1
):

    sic_series = np.asarray(sic_series, dtype=float)

    if np.all(np.isnan(sic_series)):
        return np.nan

    if np.nanmax(sic_series) > 1:
        sic_series = sic_series / 100.0

    valid = season_day_array >= search_start_day
    if not np.any(valid):
        return np.nan

    sic_valid = sic_series[valid]
    day_valid = season_day_array[valid]

    melt = np.isfinite(sic_valid) & (sic_valid < sic_thresh)

    if len(melt) < min_melt_days:
        return np.nan

    # Find all runs of consecutive True values
    padded = np.concatenate(([False], melt, [False]))
    changes = np.diff(padded.astype(int))
    run_starts = np.where(changes == 1)[0]
    run_ends = np.where(changes == -1)[0] - 1

    run_lengths = run_ends - run_starts + 1
    good = run_lengths >= min_melt_days

    if not np.any(good):
        return np.nan

    # Last qualifying melt run
    last_start = run_starts[good][-1]
    last_end = run_ends[good][-1]

    # Freeze onset is first day after that run ends
    freeze_idx = last_end + 1

    if freeze_idx >= len(day_valid):
        return np.nan

    return float(day_valid[freeze_idx])


def detect_freeze_onset_spatial_after_last_melt_run(
    sic_season,
    season_day_array,
    sic_thresh=0.95,
    min_melt_days=5,
    search_start_day=1
):

    if hasattr(sic_season.data, "chunks"):
        sic_season = sic_season.chunk({'time_counter': -1})

    freeze_onset = xr.apply_ufunc(
        first_freeze_onset_after_last_melt_run_1d,
        sic_season,
        input_core_dims=[['time_counter']],
        kwargs={
            'season_day_array': season_day_array,
            'sic_thresh': sic_thresh,
            'min_melt_days': min_melt_days,
            'search_start_day': search_start_day
        },
        vectorize=True,
        dask='parallelized',
        output_dtypes=[float],
    )

    return freeze_onset


def compute_freeze_onset_all_seasons_antarctic(
    sic_da,
    sic_thresh=0.95,
    min_melt_days=5,
    search_start_day=120
):

    sic_da = _standardise_daily_sic_for_onset(sic_da)
    sic_da = sic_da.sel(time_counter=slice('2000-09-01', '2024-08-31'))
    sic_da = _add_antarctic_season_year(sic_da)

    season_years = _get_full_antarctic_season_years(sic_da)

    onsets = []
    for year in season_years:
        print(f"Processing Antarctic freeze onset season {year}/{year+1}...")
        ds_season = sic_da.sel(time_counter=sic_da['season_year'] == year)
        ds_season = ds_season.load()

        season_day = _season_day_array(ds_season['time_counter'].values)

        onset = detect_freeze_onset_spatial_after_last_melt_run(
            ds_season,
            season_day_array=season_day,
            sic_thresh=sic_thresh,
            min_melt_days=min_melt_days,
            search_start_day=search_start_day
        )

        onsets.append(np.asarray(onset))

    onsets = np.stack(onsets, axis=0)
    return season_years, onsets

def build_onset_ds_antarctic(onset_years, onset_stack, onset_clim, template_da, varname):
    """
    Build xarray Dataset with yearly onset maps and climatology.
    """
    template_da = _standardise_daily_sic_for_onset(template_da)

    spatial_dims = [d for d in template_da.dims if d != 'time_counter']
    if len(spatial_dims) != 2:
        raise ValueError(f"Expected 2 spatial dims, got {spatial_dims}")

    ydim, xdim = spatial_dims

    ds = xr.Dataset(
        {
            f'{varname}_yearly': (('season_year', ydim, xdim), onset_stack),
            f'{varname}_climatology': ((ydim, xdim), onset_clim),
        },
        coords={
            'season_year': onset_years,
            ydim: template_da[ydim],
            xdim: template_da[xdim],
        }
    )

    for cname in template_da.coords:
        if cname not in ds.coords and cname != 'time_counter':
            if set(template_da[cname].dims).issubset(set(ds.dims)):
                ds = ds.assign_coords({cname: template_da[cname]})

    ds['season_year'].attrs['long_name'] = 'Antarctic seasonal year'
    ds['season_year'].attrs['comment'] = 'Year Y means season July Y through June Y+1'

    return ds


def _plot_onset_panel_antarctic(ax, data2d, title, vmin, vmax, cmap):
    ax.set_boundary(circle, transform=ax.transAxes)

    p = ax.pcolormesh(
        lon_sh,
        lat_sh,
        data2d,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        zorder=3
    )

    ax.set_title(title, fontweight='bold')
    ax.set_extent([0, 359, -55, -90], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, color=PLOT_STYLE['land_color'], zorder=4)
    ax.coastlines(resolution='10m', linewidth=0.4, zorder=5)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        zorder=6,
        linewidth=0.8,
        color='gray',
        alpha=0.4,
        linestyle='-'
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.ylocator = mticker.FixedLocator([-55, -65, -75, -85])

    return p

def make_onset_climatology_figure_antarctic(data_dict, onset_type, fname):
    """
    data_dict keys:
      'NSIDC CDR', '1°', '1/4°', '1/12°'
    Values are seasonal-day climatologies on a September->August year.
    """

    def _seasonal_day_tick_positions_and_labels_antarctic(onset_type):
        """
        Return colorbar tick positions and exact calendar-date labels
        for a September->August seasonal calendar where:
            September 1 = 1
        """

        month_starts = {
            'Sep': 1,
            'Oct': 31,
            'Nov': 62,
            'Dec': 92,
            'Jan': 123,
            'Feb': 154,
            'Mar': 182,
            'Apr': 213,
            'May': 243,
            'Jun': 274,
            'Jul': 304,
            'Aug': 335,
        }

        if onset_type == 'melt':
            # approximately Nov->Apr in September->August seasonal-day coordinates
            ticks = [
                month_starts['Nov'],
                month_starts['Dec'],
                month_starts['Jan'],
                month_starts['Feb'],
                month_starts['Mar'],
                month_starts['Apr'],
            ]
            labels = ['1 Nov', '1 Dec', '1 Jan', '1 Feb', '1 Mar', '1 Apr']

        elif onset_type == 'freeze':
            # approximately Jan->Jun in September->August seasonal-day coordinates
            ticks = [
                month_starts['Jan'],
                month_starts['Feb'],
                month_starts['Mar'],
                month_starts['Apr'],
                month_starts['May'],
                month_starts['Jun'],
            ]
            labels = ['1 Jan', '1 Feb', '1 Mar', '1 Apr', '1 May', '1 Jun']

        else:
            raise ValueError("onset_type must be 'melt' or 'freeze'")

        return ticks, labels

    proj = ccrs.SouthPolarStereo()
    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10),
        subplot_kw={'projection': proj}
    )

    if onset_type == 'melt':
        vmin, vmax = 1, 320
        cmap = cmocean.cm.thermal
        suptitle = 'Antarctic melt onset climatology (September–August seasons, 2000/01–2023/24)'
    elif onset_type == 'freeze':
        vmin, vmax = 1, 365
        cmap = cmocean.cm.ice_r
        suptitle = 'Antarctic freeze onset climatology (September–August seasons, 2000/01–2023/24)'
    else:
        raise ValueError("onset_type must be 'melt' or 'freeze'")

    order = ['NSIDC CDR', '1°', '1/4°', '1/12°']
    pcs = []

    for ax, name in zip(axes.flat, order):
        pc = _plot_onset_panel_antarctic(
            ax=ax,
            data2d=data_dict[name],
            title=name,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap
        )
        pcs.append(pc)

    tick_positions, tick_labels = _seasonal_day_tick_positions_and_labels_antarctic(onset_type)

    cbar = fig.colorbar(
        pcs[-1],
        ax=axes.ravel().tolist(),
        orientation='horizontal',
        shrink=0.85,
        extend='both',
        pad=0.06,
        ticks=tick_positions
    )
    cbar.set_ticklabels(tick_labels)
    cbar.set_label('Exact calendar date')

    fig.suptitle(suptitle, y=0.98, fontweight='bold')
    fig.savefig(fname, bbox_inches='tight', dpi=300)
    plt.close(fig)

# -----------------------------------------------------------------------------
# Daily SIC products to use
# -----------------------------------------------------------------------------

daily_onset_products_sh = {
    'NSIDC CDR': sic_daily_obs_sh,
    '1°': sic_daily_eorca1_sh,
    '1/4°': sic_daily_eorca025_sh,
    '1/12°': sic_daily_eorca12_sh,
}


melt_results_sh = {}
freeze_results_sh = {}

for prod_name, sic_da in daily_onset_products_sh.items():
    print(f'\nComputing Antarctic melt onset for {prod_name}...')
    years_melt, melt_yearly = compute_melt_onset_all_seasons_antarctic(
        sic_da,
        consec_days=5,
        sic_thresh=0.85,
        start_day=1)
    melt_clim = np.nanmean(melt_yearly, axis=0)

    melt_results_sh[prod_name] = {
        'season_years': years_melt,
        'yearly': melt_yearly,
        'clim': melt_clim,
    }

    print(f'Computing Antarctic freeze onset for {prod_name}...')
    years_freeze, freeze_yearly = compute_freeze_onset_all_seasons_antarctic(
    sic_da,
    sic_thresh=0.85,
    min_melt_days=5,
    search_start_day=1
    )
    freeze_clim = np.nanmean(freeze_yearly, axis=0)

    freeze_results_sh[prod_name] = {
        'season_years': years_freeze,
        'yearly': freeze_yearly,
        'clim': freeze_clim,
    }

# -----------------------------------------------------------------------------
# Save yearly onset maps and climatologies to NetCDF
# -----------------------------------------------------------------------------

for prod_name, sic_da in daily_onset_products_sh.items():
    safe_name = (
        prod_name.replace(' ', '_')
                 .replace('/', 'p')
                 .replace('°', 'deg')
    )

    ds_melt = build_onset_ds_antarctic(
        onset_years=melt_results_sh[prod_name]['season_years'],
        onset_stack=melt_results_sh[prod_name]['yearly'],
        onset_clim=melt_results_sh[prod_name]['clim'],
        template_da=sic_da,
        varname='melt_onset'
    )
    ds_melt.to_netcdf(f'Antarctic_melt_onset_climatology_2000_2024_{safe_name}.nc')

    ds_freeze = build_onset_ds_antarctic(
        onset_years=freeze_results_sh[prod_name]['season_years'],
        onset_stack=freeze_results_sh[prod_name]['yearly'],
        onset_clim=freeze_results_sh[prod_name]['clim'],
        template_da=sic_da,
        varname='freeze_onset'
    )
    ds_freeze.to_netcdf(f'Antarctic_freeze_onset_climatology_2000_2024_{safe_name}.nc')


# -----------------------------------------------------------------------------
# Collect climatology maps for plotting
# -----------------------------------------------------------------------------

melt_clim_maps_sh = {k: v['clim'] for k, v in melt_results_sh.items()}
freeze_clim_maps_sh = {k: v['clim'] for k, v in freeze_results_sh.items()}


# -----------------------------------------------------------------------------
# Plot climatology maps
# -----------------------------------------------------------------------------

make_onset_climatology_figure_antarctic(
    data_dict=melt_clim_maps_sh,
    onset_type='melt',
    fname='Fig_antarctic_melt_onset_climatology_2000_2024.png'
)

make_onset_climatology_figure_antarctic(
    data_dict=freeze_clim_maps_sh,
    onset_type='freeze',
    fname='Fig_antarctic_freeze_onset_climatology_2000_2024.png'
)


# =============================================================================
# KDE PLOT FROM SAVED NETCDFS
# =============================================================================

import seaborn as sns
sns.set_style("whitegrid")

def _read_clim_from_onset_netcdf(ncfile, varname):
    ds = xr.open_dataset(ncfile)
    arr = ds[varname].values
    ds.close()
    return arr

def _flatten_valid(arr):
    vals = np.asarray(arr).ravel()
    return vals[np.isfinite(vals)]

# Read back saved climatologies
melt_clim_nsidc = _read_clim_from_onset_netcdf(
    'Antarctic_melt_onset_climatology_2000_2024_NSIDC_CDR.nc',
    'melt_onset_climatology'
)
melt_clim_eorca1 = _read_clim_from_onset_netcdf(
    'Antarctic_melt_onset_climatology_2000_2024_1deg.nc',
    'melt_onset_climatology'
)
melt_clim_eorca025 = _read_clim_from_onset_netcdf(
    'Antarctic_melt_onset_climatology_2000_2024_1p4deg.nc',
    'melt_onset_climatology'
)
melt_clim_eorca12 = _read_clim_from_onset_netcdf(
    'Antarctic_melt_onset_climatology_2000_2024_1p12deg.nc',
    'melt_onset_climatology'
)

freeze_clim_nsidc = _read_clim_from_onset_netcdf(
    'Antarctic_freeze_onset_climatology_2000_2024_NSIDC_CDR.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca1 = _read_clim_from_onset_netcdf(
    'Antarctic_freeze_onset_climatology_2000_2024_1deg.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca025 = _read_clim_from_onset_netcdf(
    'Antarctic_freeze_onset_climatology_2000_2024_1p4deg.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca12 = _read_clim_from_onset_netcdf(
    'Antarctic_freeze_onset_climatology_2000_2024_1p12deg.nc',
    'freeze_onset_climatology'
)

MELT_MIN_DAY = 20
MELT_MAX_DAY = 365

FREEZE_MIN_DAY = 1
FREEZE_MAX_DAY = 365

melt_clim_nsidc = np.where(
    (melt_clim_nsidc < MELT_MIN_DAY) | (melt_clim_nsidc > MELT_MAX_DAY),
    np.nan, melt_clim_nsidc
)
melt_clim_eorca1 = np.where(
    (melt_clim_eorca1 < MELT_MIN_DAY) | (melt_clim_eorca1 > MELT_MAX_DAY),
    np.nan, melt_clim_eorca1
)
melt_clim_eorca025 = np.where(
    (melt_clim_eorca025 < MELT_MIN_DAY) | (melt_clim_eorca025 > MELT_MAX_DAY),
    np.nan, melt_clim_eorca025
)
melt_clim_eorca12 = np.where(
    (melt_clim_eorca12 < MELT_MIN_DAY) | (melt_clim_eorca12 > MELT_MAX_DAY),
    np.nan, melt_clim_eorca12
)

freeze_clim_nsidc = np.where(
    (freeze_clim_nsidc < FREEZE_MIN_DAY) | (freeze_clim_nsidc > FREEZE_MAX_DAY),
    np.nan, freeze_clim_nsidc
)
freeze_clim_eorca1 = np.where(
    (freeze_clim_eorca1 < FREEZE_MIN_DAY) | (melt_clim_eorca1 > FREEZE_MAX_DAY),
    np.nan, freeze_clim_eorca1
)
freeze_clim_eorca025 = np.where(
    (freeze_clim_eorca025 < FREEZE_MIN_DAY) | (melt_clim_eorca025 > FREEZE_MAX_DAY),
    np.nan, freeze_clim_eorca025
)
freeze_clim_eorca12 = np.where(
    (freeze_clim_eorca12 < FREEZE_MIN_DAY) | (melt_clim_eorca12 > FREEZE_MAX_DAY),
    np.nan, freeze_clim_eorca12
)

melt_dist = {
    'NSIDC CDR': _flatten_valid(melt_clim_nsidc),
    '1°': _flatten_valid(melt_clim_eorca1),
    '1/4°': _flatten_valid(melt_clim_eorca025),
    '1/12°': _flatten_valid(melt_clim_eorca12),
}

freeze_dist = {
    'NSIDC CDR': _flatten_valid(freeze_clim_nsidc),
    '1°': _flatten_valid(freeze_clim_eorca1),
    '1/4°': _flatten_valid(freeze_clim_eorca025),
    '1/12°': _flatten_valid(freeze_clim_eorca12),
}

# =============================================================================
# PLOT
# =============================================================================

fig, ax = plt.subplots(1, 1, figsize=(10, 5.5))

line_styles = {
    'NSIDC CDR': {'color': 'black',   'linestyle': '-',  'linewidth': 2.8},
    '1°':        {'color': '#364FC7', 'linestyle': '-',  'linewidth': 2.4},
    '1/4°':      {'color': '#C92A2A', 'linestyle': '--', 'linewidth': 2.4},
    '1/12°':     {'color': '#FD7E14', 'linestyle': '-.', 'linewidth': 2.4},
}

# Freeze uses same colors/linestyles as melt, but alpha = 0.5
line_styles_freeze = {
    name: {**style, 'alpha': 0.5}
    for name, style in line_styles.items()
}

# September->August seasonal axis, labeled every 15 days as Month/Day
season_origin = pd.Timestamp('2001-09-01')

xticks = np.arange(1, 366, 15)
xtick_dates = season_origin + pd.to_timedelta(xticks - 1, unit='D')
xtick_labels = [d.strftime('%b %d').replace(' 0', ' ') for d in xtick_dates]

# -------------------------------------------------------------------------
# a  Melt and Freeze
# -------------------------------------------------------------------------

for name, vals in melt_dist.items():
    if len(vals) == 0:
        continue

    sns.kdeplot(
        vals,
        label=f'{name} melt',
        linewidth=line_styles[name]['linewidth'],
        color=line_styles[name]['color'],
        linestyle=line_styles[name]['linestyle'],
        ax=ax
    )

for name, vals in freeze_dist.items():
    if len(vals) == 0:
        continue

    sns.kdeplot(
        vals,
        label=f'{name} freeze',
        linewidth=line_styles_freeze[name]['linewidth'],
        color=line_styles_freeze[name]['color'],
        alpha=line_styles_freeze[name]['alpha'],
        linestyle=line_styles_freeze[name]['linestyle'],
        ax=ax
    )

ax.set_xticks(xticks)
ax.set_xticklabels(xtick_labels, rotation=45, ha='right')
ax.set_xlim(1, 365)

ax.set_xlabel('Day of Year')
ax.set_ylabel('Probability Density')
ax.set_title(
    'Pan-Antarctic Melt and Freeze Onset Climatology Distributions',
    fontweight='bold'
)

ax.grid(True, which='major', alpha=0.22, linewidth=0.7)
ax.grid(True, which='minor', alpha=0.10, linewidth=0.5)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.legend(frameon=False, ncol=2)

plt.tight_layout()
plt.savefig(
    'Fig_panAntarctic_melt_freeze_onset_kdes_one_panel.png',
    format='png',
    dpi=400
)
plt.show()

# =============================================================================
# ONSET CLIMATOLOGY BIAS MAPS RELATIVE TO NSIDC CDR
# =============================================================================

def _read_clim_from_onset_netcdf(ncfile, varname):
    ds = xr.open_dataset(ncfile)
    arr = ds[varname].values
    ds.close()
    return arr


def _plot_onset_bias_panel(ax, data2d, title, hemisphere, lon2d, lat2d, vmin, vmax, cmap):
    ax.set_boundary(circle, transform=ax.transAxes)

    p = ax.pcolormesh(
        lon2d,
        lat2d,
        data2d,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        zorder=3
    )

    ax.set_title(title, fontweight='bold')

    if hemisphere == 'nh':
        ax.set_extent([0, 359, 60, 90], crs=ccrs.PlateCarree())
    elif hemisphere == 'sh':
        ax.set_extent([0, 359, -55, -90], crs=ccrs.PlateCarree())
    else:
        raise ValueError("hemisphere must be 'nh' or 'sh'")

    ax.add_feature(cfeature.LAND, color=PLOT_STYLE['land_color'], zorder=4)
    ax.coastlines(resolution='10m', linewidth=0.4, zorder=5)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        zorder=6,
        linewidth=0.8,
        color='gray',
        alpha=0.4,
        linestyle='-'
    )
    gl.top_labels = False
    gl.right_labels = False

    if hemisphere == 'nh':
        gl.ylocator = mticker.FixedLocator([60, 70, 80, 90])
    else:
        gl.ylocator = mticker.FixedLocator([-55, -65, -75, -85])

    return p


def make_onset_bias_figure(bias_dict, hemisphere, onset_type, lon2d, lat2d, fname):
    if hemisphere == 'nh':
        proj = ccrs.NorthPolarStereo()
        hemi_name = 'Arctic'
    elif hemisphere == 'sh':
        proj = ccrs.SouthPolarStereo()
        hemi_name = 'Antarctic'
    else:
        raise ValueError("hemisphere must be 'nh' or 'sh'")

    fig, axes = plt.subplots(
        1, 3,
        figsize=(14, 10),
        subplot_kw={'projection': proj}
    )

    vmin, vmax = -60, 60
    cmap = cmocean.cm.balance

    if onset_type == 'melt':
        suptitle = f'{hemi_name} melt onset climatology bias relative to NSIDC CDR'
    elif onset_type == 'freeze':
        suptitle = f'{hemi_name} freeze onset climatology bias relative to NSIDC CDR'
    else:
        raise ValueError("onset_type must be 'melt' or 'freeze'")

    order = ['1°', '1/4°', '1/12°']
    panel_labels = ['a', 'b', 'c']
    pcs = []

    for ax, name, lab in zip(axes.flat[:3], order, panel_labels):
        pc = _plot_onset_bias_panel(
            ax=ax,
            data2d=bias_dict[name],
            title=name,
            hemisphere=hemisphere,
            lon2d=lon2d,
            lat2d=lat2d,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap
        )
        ax.text(
            0.01, 0.8, lab,
            transform=ax.transAxes,
            ha='left', va='bottom',
            fontweight='bold'
        )
        pcs.append(pc)

    # axes.flat[3].axis('off')

    cbar = fig.colorbar(
        pcs[-1],
        ax=axes.ravel().tolist(),
        orientation='horizontal',
        shrink=0.85,
        pad=0.06
    )
    cbar.set_label('Bias relative to NSIDC CDR [days]')

    # fig.suptitle(suptitle, y=0.98, fontweight='bold')
    fig.savefig(fname, bbox_inches='tight', dpi=300)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Read Arctic climatologies from disk
# -----------------------------------------------------------------------------

melt_clim_nsidc_nh = _read_clim_from_onset_netcdf(
    'Arctic_melt_onset_climatology_2000_2024_NSIDC_CDR.nc',
    'melt_onset_climatology'
)
melt_clim_eorca1_nh = _read_clim_from_onset_netcdf(
    'Arctic_melt_onset_climatology_2000_2024_1deg.nc',
    'melt_onset_climatology'
)
melt_clim_eorca025_nh = _read_clim_from_onset_netcdf(
    'Arctic_melt_onset_climatology_2000_2024_1p4deg.nc',
    'melt_onset_climatology'
)
melt_clim_eorca12_nh = _read_clim_from_onset_netcdf(
    'Arctic_melt_onset_climatology_2000_2024_1p12deg.nc',
    'melt_onset_climatology'
)

freeze_clim_nsidc_nh = _read_clim_from_onset_netcdf(
    'Arctic_freeze_onset_climatology_2000_2024_NSIDC_CDR.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca1_nh = _read_clim_from_onset_netcdf(
    'Arctic_freeze_onset_climatology_2000_2024_1deg.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca025_nh = _read_clim_from_onset_netcdf(
    'Arctic_freeze_onset_climatology_2000_2024_1p4deg.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca12_nh = _read_clim_from_onset_netcdf(
    'Arctic_freeze_onset_climatology_2000_2024_1p12deg.nc',
    'freeze_onset_climatology'
)

arctic_melt_bias = {
    '1°': melt_clim_eorca1_nh - melt_clim_nsidc_nh,
    '1/4°': melt_clim_eorca025_nh - melt_clim_nsidc_nh,
    '1/12°': melt_clim_eorca12_nh - melt_clim_nsidc_nh,
}

arctic_freeze_bias = {
    '1°': freeze_clim_eorca1_nh - freeze_clim_nsidc_nh,
    '1/4°': freeze_clim_eorca025_nh - freeze_clim_nsidc_nh,
    '1/12°': freeze_clim_eorca12_nh - freeze_clim_nsidc_nh,
}


# -----------------------------------------------------------------------------
# Read Antarctic climatologies from disk
# -----------------------------------------------------------------------------

melt_clim_nsidc_sh = _read_clim_from_onset_netcdf(
    'Antarctic_melt_onset_climatology_2000_2024_NSIDC_CDR.nc',
    'melt_onset_climatology'
)
melt_clim_eorca1_sh = _read_clim_from_onset_netcdf(
    'Antarctic_melt_onset_climatology_2000_2024_1deg.nc',
    'melt_onset_climatology'
)
melt_clim_eorca025_sh = _read_clim_from_onset_netcdf(
    'Antarctic_melt_onset_climatology_2000_2024_1p4deg.nc',
    'melt_onset_climatology'
)
melt_clim_eorca12_sh = _read_clim_from_onset_netcdf(
    'Antarctic_melt_onset_climatology_2000_2024_1p12deg.nc',
    'melt_onset_climatology'
)

freeze_clim_nsidc_sh = _read_clim_from_onset_netcdf(
    'Antarctic_freeze_onset_climatology_2000_2024_NSIDC_CDR.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca1_sh = _read_clim_from_onset_netcdf(
    'Antarctic_freeze_onset_climatology_2000_2024_1deg.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca025_sh = _read_clim_from_onset_netcdf(
    'Antarctic_freeze_onset_climatology_2000_2024_1p4deg.nc',
    'freeze_onset_climatology'
)
freeze_clim_eorca12_sh = _read_clim_from_onset_netcdf(
    'Antarctic_freeze_onset_climatology_2000_2024_1p12deg.nc',
    'freeze_onset_climatology'
)

antarctic_melt_bias = {
    '1°': melt_clim_eorca1_sh - melt_clim_nsidc_sh,
    '1/4°': melt_clim_eorca025_sh - melt_clim_nsidc_sh,
    '1/12°': melt_clim_eorca12_sh - melt_clim_nsidc_sh,
}

antarctic_freeze_bias = {
    '1°': freeze_clim_eorca1_sh - freeze_clim_nsidc_sh,
    '1/4°': freeze_clim_eorca025_sh - freeze_clim_nsidc_sh,
    '1/12°': freeze_clim_eorca12_sh - freeze_clim_nsidc_sh,
}

# -----------------------------------------------------------------------------
# Antarctic melt bias maps using the SAME mask as the KDE
# -----------------------------------------------------------------------------

MELT_MIN_DAY = 20
MELT_MAX_DAY = 365

def _mask_antarctic_melt_clim(arr):
    arr = np.asarray(arr).copy()
    arr[(arr < MELT_MIN_DAY) | (arr > MELT_MAX_DAY)] = np.nan
    return arr

melt_clim_nsidc_sh_masked = _mask_antarctic_melt_clim(melt_clim_nsidc_sh)
melt_clim_eorca1_sh_masked = _mask_antarctic_melt_clim(melt_clim_eorca1_sh)
melt_clim_eorca025_sh_masked = _mask_antarctic_melt_clim(melt_clim_eorca025_sh)
melt_clim_eorca12_sh_masked = _mask_antarctic_melt_clim(melt_clim_eorca12_sh)

antarctic_melt_bias = {
    '1°': np.where(
        np.isfinite(melt_clim_eorca1_sh_masked) & np.isfinite(melt_clim_nsidc_sh_masked),
        melt_clim_eorca1_sh_masked - melt_clim_nsidc_sh_masked,
        np.nan
    ),
    '1/4°': np.where(
        np.isfinite(melt_clim_eorca025_sh_masked) & np.isfinite(melt_clim_nsidc_sh_masked),
        melt_clim_eorca025_sh_masked - melt_clim_nsidc_sh_masked,
        np.nan
    ),
    '1/12°': np.where(
        np.isfinite(melt_clim_eorca12_sh_masked) & np.isfinite(melt_clim_nsidc_sh_masked),
        melt_clim_eorca12_sh_masked - melt_clim_nsidc_sh_masked,
        np.nan
    ),
}

# -----------------------------------------------------------------------------
# Plot all four figures
# -----------------------------------------------------------------------------

make_onset_bias_figure(
    bias_dict=arctic_melt_bias,
    hemisphere='nh',
    onset_type='melt',
    lon2d=lon_nh,
    lat2d=lat_nh,
    fname='Fig_arctic_melt_onset_bias_relative_to_NSIDC_CDR.png'
)

make_onset_bias_figure(
    bias_dict=arctic_freeze_bias,
    hemisphere='nh',
    onset_type='freeze',
    lon2d=lon_nh,
    lat2d=lat_nh,
    fname='Fig_arctic_freeze_onset_bias_relative_to_NSIDC_CDR.png'
)

make_onset_bias_figure(
    bias_dict=antarctic_melt_bias,
    hemisphere='sh',
    onset_type='melt',
    lon2d=lon_sh,
    lat2d=lat_sh,
    fname='Fig_antarctic_melt_onset_bias_relative_to_NSIDC_CDR.png'
)

make_onset_bias_figure(
    bias_dict=antarctic_freeze_bias,
    hemisphere='sh',
    onset_type='freeze',
    lon2d=lon_sh,
    lat2d=lat_sh,
    fname='Fig_antarctic_freeze_onset_bias_relative_to_NSIDC_CDR.png'
)
