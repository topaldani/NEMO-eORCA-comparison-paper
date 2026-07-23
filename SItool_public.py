#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Apr 30 10:14:23 2023

@author: topal
"""

import xarray as xr
import numpy as np
import pyresample
import sys
import numpy.ma as ma
from scipy.stats import linregress
from scipy.stats import pearsonr
from scipy import signal

hdir_mask = '/Users/dtopal/scratch/projects/obs-data/nasa-sic-v4/nc-files/'
interp           = 'yes'

output_variables = [
    
    'cyc_sie_nh', 'anom_sie_nh', 'cyc_sie_sh', 'anom_sie_sh',
    'cyc_sia_nh', 'anom_sia_nh', 'cyc_sia_sh', 'anom_sia_sh',
    'cyc_siv_nh', 'anom_siv_nh', 'cyc_siv_sh', 'anom_siv_sh',
    'cyc_sit_nh', 'anom_sit_nh', 'cyc_sit_sh', 'anom_sit_sh',
    'lon_nh', 'lat_nh', 'lon_sh', 'lat_sh', 'clim_sic_nh_masked',
    'clim_sic_sh_masked', 'clim_sit_nh', 'clim_sit_sh',
    'sic_nh','sic_sh','sit_masked2_nh','sit_masked2_sh'
]

output_variables_eANT = [
    
    'cyc_sie_sh', 'anom_sie_sh',
    'cyc_sia_sh', 'anom_sia_sh',
    'cyc_siv_sh', 'anom_siv_sh',
    'cyc_sit_sh', 'anom_sit_sh',
    'lon_sh', 'lat_sh','clim_sic_sh_masked',
    'clim_sit_sh','sic_sh','sit_masked2_sh'
]

siconc = 'siconc'
sithic = 'sivolu'
meltpond = 'meltpond'


def remap(lon, lat, field):
	nx, ny = lon.shape
	new_lon = np.zeros([nx,ny])
	new_lat = np.zeros([nx,ny])
	new_field = np.zeros([nx,ny])
	for i in range(nx):
		j = np.argmin(lon[i,:])
		new_lon[i,:] = np.append(lon[i,j:],lon[i,:j])
		new_lat[i,:] = np.append(lat[i,j:],lat[i,:j])
		new_field[i,:] = np.append(field[i,j:],field[i,:j])

	return new_lon, new_lat, new_field

def compute_eANT_interp(lat,lon,field):
  ''' Input: -latitude, longitude of the original grid
             -ice variable on the original grid
      Output: Interpolated the ice variable to the NASA CDR G02202-cdr grid
  '''
  tdim, ydim, xdim = field.shape

  if np.min(lat) > 0:
    # Northern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-nh.nc'
    dset = xr.open_dataset(access_pr_file)
    NHlat_curv = np.array(dset['latitude'][:,:])
    NHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=NHlon_curv, lats=NHlat_curv)
    #siconc_nearest interp
    NHconcentration = np.zeros((tdim,ydim,xdim))
    NHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000, fill_value=None) for tt in range(tdim)])
    idx = np.where(NHconcentration > 1000.00)
    NHconcentration[idx] = np.nan
    return NHconcentration
  elif np.max(lat) < 0:
    # Southern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-sh.nc'
    dset = xr.open_dataset(access_pr_file)
    SHlat_curv = np.array(dset['latitude'][:,:])
    SHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=SHlon_curv, lats=SHlat_curv)
    #sic_nearest interp
    SHconcentration = np.zeros((tdim,ydim,xdim))
    SHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000,  fill_value=None) for tt in range(tdim)])
    idx = np.where(SHconcentration > 1000.00)
    SHconcentration[idx] = np.nan
    return SHconcentration
  else:
    # Northern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-nh.nc'
    dset = xr.open_dataset(access_pr_file)
    NHlat_curv = np.array(dset['latitude'][:,:])
    NHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=NHlon_curv, lats=NHlat_curv)
    #siconc_nearest interp
    NHconcentration = np.zeros((tdim,ydim,xdim))
    NHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000, fill_value=None) for tt in range(tdim)])
    idx = np.where(NHconcentration > 1000.00)
    NHconcentration[idx] = np.nan
    # Southern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-sh.nc'
    dset = xr.open_dataset(access_pr_file)
    SHlat_curv = np.array(dset['latitude'][:,:])
    SHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=SHlon_curv, lats=SHlat_curv)
    #sic_nearest interp
    SHconcentration = np.zeros((tdim,ydim,xdim))
    SHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000,  fill_value=None) for tt in range(tdim)])
    idx = np.where(SHconcentration > 1000.00)
    SHconcentration[idx] = np.nan

    return SHconcentration

def compute_interp(lat,lon,field):
  ''' Input: -latitude, longitude of the original grid
             -ice variable on the original grid
      Output: Interpolated the ice variable to the NASA CDR G02202-cdr grid
  '''
  tdim, ydim, xdim = field.shape

  if np.min(lat) > 0:
    # Northern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-nh.nc'
    dset = xr.open_dataset(access_pr_file)
    NHlat_curv = np.array(dset['latitude'][:,:])
    NHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=NHlon_curv, lats=NHlat_curv)
    #siconc_nearest interp
    NHconcentration = np.zeros((tdim,ydim,xdim))
    NHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000, fill_value=None) for tt in range(tdim)])
    idx = np.where(NHconcentration > 1000.00)
    NHconcentration[idx] = np.nan
    return NHconcentration
  elif np.max(lat) < 0:
    # Southern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-sh.nc'
    dset = xr.open_dataset(access_pr_file)
    SHlat_curv = np.array(dset['latitude'][:,:])
    SHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=SHlon_curv, lats=SHlat_curv)
    #sic_nearest interp
    SHconcentration = np.zeros((tdim,ydim,xdim))
    SHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000,  fill_value=None) for tt in range(tdim)])
    idx = np.where(SHconcentration > 1000.00)
    SHconcentration[idx] = np.nan
    return SHconcentration
  else:
    # Northern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-nh.nc'
    dset = xr.open_dataset(access_pr_file)
    NHlat_curv = np.array(dset['latitude'][:,:])
    NHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=NHlon_curv, lats=NHlat_curv)
    #siconc_nearest interp
    NHconcentration = np.zeros((tdim,ydim,xdim))
    NHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000, fill_value=None) for tt in range(tdim)])
    idx = np.where(NHconcentration > 1000.00)
    NHconcentration[idx] = np.nan
    # Southern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-sh.nc'
    dset = xr.open_dataset(access_pr_file)
    SHlat_curv = np.array(dset['latitude'][:,:])
    SHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=SHlon_curv, lats=SHlat_curv)
    #sic_nearest interp
    SHconcentration = np.zeros((tdim,ydim,xdim))
    SHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000,  fill_value=None) for tt in range(tdim)])
    idx = np.where(SHconcentration > 1000.00)
    SHconcentration[idx] = np.nan

    return NHconcentration, SHconcentration

def compute_interp_piomas(lat,lon,field):
  ''' Input: -latitude, longitude of the original grid
             -ice variable on the original grid
      Output: Interpolated the ice variable to the NASA CDR G02202-cdr grid
  '''
  tdim, ydim, xdim = field.shape

  if np.min(lat) > 0:
    # Northern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-nh.nc'
    dset = xr.open_dataset(access_pr_file)
    NHlat_curv = np.array(dset['latitude'][:,:])
    NHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=NHlon_curv, lats=NHlat_curv)
    #siconc_nearest interp
    NHconcentration = np.zeros((tdim,ydim,xdim))
    NHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000, fill_value=None) for tt in range(tdim)])
    idx = np.where(NHconcentration > 1000.00)
    NHconcentration[idx] = np.nan
    return NHconcentration
  # elif np.max(lat) < 0:
  #   # Southern Hemisphere
  #   # load lat-lon of the target grid
  #   access_pr_file = hdir_mask+'G02202-cdr-ancillary-sh.nc'
  #   dset = xr.open_dataset(access_pr_file)
  #   SHlat_curv = np.array(dset['latitude'][:,:])
  #   SHlon_curv = np.array(dset['longitude'][:,:])
  #   #Create a pyresample object holding the origin grid:
  #   orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
  #   #Create another pyresample object for the target (curvilinear) grid:
  #   targ_def = pyresample.geometry.SwathDefinition(lons=SHlon_curv, lats=SHlat_curv)
  #   #sic_nearest interp
  #   SHconcentration = np.zeros((tdim,ydim,xdim))
  #   SHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000,  fill_value=None) for tt in range(tdim)])
  #   idx = np.where(SHconcentration > 1000.00)
  #   SHconcentration[idx] = np.nan
  #   return SHconcentration
  else:
    # Northern Hemisphere
    # load lat-lon of the target grid
    access_pr_file = hdir_mask+'G02202-cdr-ancillary-nh.nc'
    dset = xr.open_dataset(access_pr_file)
    NHlat_curv = np.array(dset['latitude'][:,:])
    NHlon_curv = np.array(dset['longitude'][:,:])
    #Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    #Create another pyresample object for the target (curvilinear) grid:
    targ_def = pyresample.geometry.SwathDefinition(lons=NHlon_curv, lats=NHlat_curv)
    #siconc_nearest interp
    NHconcentration = np.zeros((tdim,ydim,xdim))
    NHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000, fill_value=None) for tt in range(tdim)])
    idx = np.where(NHconcentration > 1000.00)
    NHconcentration[idx] = np.nan
    # # Southern Hemisphere
    # # load lat-lon of the target grid
    # access_pr_file = hdir_mask+'G02202-cdr-ancillary-sh.nc'
    # dset = xr.open_dataset(access_pr_file)
    # SHlat_curv = np.array(dset['latitude'][:,:])
    # SHlon_curv = np.array(dset['longitude'][:,:])
    # #Create a pyresample object holding the origin grid:
    # orig_def = pyresample.geometry.SwathDefinition(lons=lon, lats=lat)
    # #Create another pyresample object for the target (curvilinear) grid:
    # targ_def = pyresample.geometry.SwathDefinition(lons=SHlon_curv, lats=SHlat_curv)
    # #sic_nearest interp
    # SHconcentration = np.zeros((tdim,ydim,xdim))
    # SHconcentration = np.array([pyresample.kd_tree.resample_nearest(orig_def, np.array(field[tt, :, :]), targ_def, radius_of_influence = 500000,  fill_value=None) for tt in range(tdim)])
    # idx = np.where(SHconcentration > 1000.00)
    # SHconcentration[idx] = np.nan

    return NHconcentration

def compute_extent(concentration, cellarea, threshold = 15, mask = 1):
  '''Input: - sea ice concentration (%)
            - cellarea: array of grid cell areas (square meters)
            - Threshold over which to consider cell as ice covered
            - mask (1 on ocean, 0 on continent)
     Output: Sea ice extent in the region defined by the mask
  '''
  import sys
  import numpy as np
  
  if np.max(concentration) < 10.0:
    sys.exit("(compute_extent): concentration seems to not be in percent")

  if len(concentration.shape) == 3:
    nt, ny, nx = concentration.shape
    ext = np.asarray([np.nansum( (concentration[jt, :, :] > threshold) * cellarea * mask) / 1e12 for jt in range(nt)])
  elif len(concentration.shape) == 2:
    ext = np.nansum((concentration > threshold) * cellarea * mask) / 1e12
  else:
    sys.exit("(compute_extent): concentration has not 2 nor 3 dimensions")

  return ext

def compute_siext_metrics(extent, extent1):
  '''Input: - sea ice extent (10^6 km2) in the Arctic or Antarctic from two datasets
            
     Output: Errors between two ice extent datasets of mean cycle, anomaly variance and trend in the Arctic or Antarctic
  '''
  cycle = np.array([np.nanmean(extent[m::12]) for m in range(12)])
  cycle1 = np.array([np.nanmean(extent1[m::12]) for m in range(12)])
  ano = np.array([extent[j] - cycle[j%12] for j in range(len(extent))])
  ano1 = np.array([extent1[j] - cycle1[j%12] for j in range(len(extent1))])
  years = np.arange(1980, 2008, 1.0/12)
  parameter = np.polyfit(years, ano, 1)#1 linear function
  parameter1 = np.polyfit(years, ano1, 1)#1 linear function

  ndpm=[31,28,31,30,31,30,31,31,30,31,30,31]
  error_mean=np.sum(abs(cycle-cycle1)*ndpm)/np.sum(ndpm)
  error_std=abs(np.std(ano)-np.std(ano1))
  error_trend=abs(parameter[0]-parameter1[0])*10*12 #10^6 km2/decade 

  return error_mean, error_std, error_trend

def compute_siconc_metrics(concentration, concentration1, cellarea):
  ''' Input: - sea ice concentration (%) in the Arctic or Antarctic from two datasets
             - cellarea: array of grid cell areas in the Arctic or Antarctic (square meters)
      Output: Errors between two ice concentration datasets of mean cycle, anomaly variance and trend in the Arctic or Antarctic
  '''
  #Mean cycle, anomaly varaiance & trend
  #=========================================
  print('             ')
  print('1. MEAN CYCLE')
  print('=============')
  #1. Evaluation of the mean seasonal cycle
  #Here we conpute the mean monhly concentrations over the whole period
  nt, ny, nx = concentration.shape
  #Calculate the mean cycle...
  conc = np.array([np.nanmean(concentration[m::12,:,:], axis=0) for m in range(12)])
  conc1 = np.array([np.nanmean(concentration1[m::12,:,:], axis=0) for m in range(12)])
  #Now we prepare, for each cell, a variable containing the abs value of errors
  #Calculate errors on mean cycle...
  error_mean_conc=np.array([abs(conc[m,:,:] - conc1[m,:,:]) for m in range(12)])
  #Calculate the global error by hemisphere
  #We don't want take into account cells that are ice free (e.g. in tropics ) or with nan values. So creat two masks.
  mask=np.zeros(((12,ny,nx)))
  for jt in range(12):
    for jy in np.arange(ny):
      for jx in np.arange(nx):
        if conc[jt,jy,jx] == 0 and conc1[jt,jy,jx] == 0 :  
          mask[jt,jy,jx] = 0
        elif np.isnan(conc[jt,jy,jx]) or np.isnan(conc1[jt,jy,jx]):
          mask[jt,jy,jx] = 0
        else:
          mask[jt,jy,jx] = 1.0
  #Calculate the global error by hemisphere
  error_mean_monthly = np.array([(np.nansum(error_mean_conc[m,:,:]*cellarea*mask[m,:,:])/np.nansum(cellarea*mask[m,:,:])) for m in range(12)])
  ndpm=[31,28,31,30,31,30,31,31,30,31,30,31];
  error_mean=np.sum(error_mean_monthly*ndpm)/np.sum(ndpm)
  print(error_mean)
  #=======================================================================
  print('                ')
  print('ANOMALY VARIANCE')
  print('================')
  #2.Evaluate the variance of anomalies. The anomalies are defined as the signal minus the mean seasonal cycle
  nt, ny, nx = concentration.shape
  #Compute anomalies
  conc = np.array([np.nanmean(concentration[m::12,:,:], axis=0) for m in range(12)])
  conc1 = np.array([np.nanmean(concentration1[m::12,:,:], axis=0) for m in range(12)])
  ano_conc = np.array([(concentration[j,:,:] - conc[j%12,:,:]) for j in range(nt)])
  ano_conc1 = np.array([(concentration1[j,:,:] - conc1[j%12,:,:]) for j in range(nt)])
  #Compute std of anomalies
  std_ano_conc=np.nanstd(ano_conc,axis=0)
  std_ano_conc1=np.nanstd(ano_conc1,axis=0)
  #Compute errors on std
  error_std_conc=np.array(abs(std_ano_conc-std_ano_conc1))
  #Creat masks
  mask_std_conc=np.zeros((ny,nx))
  for jy in np.arange(ny):
    for jx in np.arange(nx):
      if std_ano_conc[jy,jx] == 0 and std_ano_conc1[jy,jx] ==0 :
        mask_std_conc[jy,jx] = 0
      elif np.isnan(std_ano_conc[jy,jx]) or np.isnan(std_ano_conc1[jy,jx]):
        mask_std_conc[jy,jx] = 0
      else:
        mask_std_conc[jy,jx] = 1.0
  #Compute global error on std
  error_std=np.nansum(error_std_conc*cellarea*mask_std_conc)/np.nansum(cellarea*mask_std_conc)
  print(error_std)
  #========================================================================
  print('     ')
  print('TREND')
  print('=====')
  #3.Evaluate the skill in each cell to reproduce the trend 
  months = np.arange(1, 337, 1)
  nt, ny, nx = concentration.shape
  #compute the trend of each cell
  trend_ano_conc=np.zeros((ny,nx))
  trend_ano_conc1=np.zeros((ny,nx))
  for jy in np.arange(ny):
    for jx in np.arange(nx):
      ano_concc=np.array(ano_conc[:,jy,jx])
      ano_concc1=np.array(ano_conc1[:,jy,jx])
      if (np.isnan(np.mean(ano_concc))) or (np.isnan(np.mean(ano_concc1))):
        trend_ano_conc[jy,jx]=np.nan
        trend_ano_conc1[jy,jx]=np.nan
      else:
        coeff = np.polyfit(months, ano_concc, 1)#1linear function
        trend_ano_conc[jy,jx]=coeff[0]
        coeff1 = np.polyfit(months, ano_concc1, 1)
        trend_ano_conc1[jy,jx]=coeff1[0]
  #Calculate error on trend
  error_trend_conc=12*10*abs(trend_ano_conc-trend_ano_conc1)#/decade
  #creat masks
  mask_trend_conc=np.zeros((ny,nx))
  for jy in np.arange(ny):
    for jx in np.arange(nx):
      if (trend_ano_conc[jy,jx] == 0) and (trend_ano_conc1[jy,jx]) ==0 :
        mask_trend_conc[jy,jx] = 0
      elif (np.isnan(trend_ano_conc[jy,jx])) or (np.isnan(trend_ano_conc1[jy,jx])):
        mask_trend_conc[jy,jx] = 0
      else:
        mask_trend_conc[jy,jx] = 1.0
  #Compute global error
  error_trend=np.nansum(error_trend_conc*cellarea*mask_trend_conc)/np.nansum(cellarea*mask_trend_conc)
  print(error_trend)

  return error_mean, error_std, error_trend

def deg2rad(angle):
  """
  Conversion from degrees to radians
  input   : angle: a float or a numpy array
  output  : equivalent in radians
  """
  return 2.0 * np.pi / 360.0 * angle

def compute_rotate(glamt, gphit, u, v, glamv, gphiv):
    ''' 
    Rotation of vectors from given source grid to reference frame.
    The NEMO ORCA source grid is handled.
    Input: -glamt: Longitude at T-points
           -gphit: Latitude  at T-points
           -glamv: Longitude at V-points
           -gphiv: Latitude  at V-points
           -u: zonal ice velocity on the original grid
           -v: meridional ice velocity on the original grid
    Output: Rotated ice vectors 
    '''
    import sys
    import numpy as np

    if len(u.shape) != 3 or len(v.shape) != 3:
        sys.exit("Velocity has not 3 dimensions")

    # Get dimensions
    nt, ny, nx = u.shape
    if v.shape != u.shape:
        sys.exit("Shapes do not conform")

    if glamt.shape != (ny, nx):
        sys.exit("Grid does not have the same dimensions as the vector data")

    # Create arrays of longitude and latitude shifted down by one row
    glamvp = np.concatenate((np.full((1, nx), np.nan), glamv[:-1, :]))
    gphivp = np.concatenate((np.full((1, nx), np.nan), gphiv[:-1, :]))

    NPx = 0.0 - 2.0 * np.tan(np.pi / 4.0 - deg2rad(gphit / 2.0)) * np.cos(deg2rad(glamt))
    NPy = 0.0 - 2.0 * np.tan(np.pi / 4.0 - deg2rad(gphit / 2.0)) * np.sin(deg2rad(glamt))
    NP = NPx ** 2 + NPy ** 2
    Dvx = 2.0 * np.tan(np.pi / 4.0 - deg2rad(gphiv / 2.0)) * np.cos(deg2rad(glamv)) - 2.0 * np.tan(
        np.pi / 4.0 - deg2rad(gphivp / 2.0)) * np.cos(deg2rad(glamvp))
    Dvy = 2.0 * np.tan(np.pi / 4.0 - deg2rad(gphiv / 2.0)) * np.sin(deg2rad(glamv)) - 2.0 * np.tan(
        np.pi / 4.0 - deg2rad(gphivp / 2.0)) * np.sin(deg2rad(glamvp))
    NP_Dv = np.sqrt((Dvx ** 2 + Dvy ** 2) * NP)

    # Computation of cosine and sine of angles between source and target grid
    gcost = (NPx * Dvx + NPy * Dvy) / NP_Dv
    gsint = (NPx * Dvy - NPy * Dvx) / NP_Dv

    # Projection of input components to target frame
    
    lat_rad = np.radians(gphit)
    hemisphere = np.sign(lat_rad)
    
    vy = hemisphere * (-v * gcost - u * gsint)
    ux = hemisphere * (-u * gcost + v * gsint)
    
    return ux, vy

def compute_interp_correct(lon, lat, ux, vy,ifile_mask_nh,ifile_mask_sh,ifile_siconc_nh,ifile_siconc_sh,hems):
  ''' Input: -latitude, longitude of the original grid
             -ice vectors on the original grid
      Output: Interpolated and corrected ice vectors 
  '''
  #Interp into NSIDC-0051 grid
  #Load NSIDC-0051 NH &SH grid and siconc
  
  tdim_drift = ux.shape[0] # Make sure drift and conc are of the same length
  
  dset   = xr.open_dataset(ifile_mask_nh)
  NHlat1 = np.array(dset['latitude'][:,:])
  NHlon1 = np.array(dset['longitude'][:,:])
  dset2  = xr.open_dataset(ifile_siconc_nh)
  NHconcentration1 = np.array(dset2.nsidc_nt_seaice_conc_monthly[0:tdim_drift])

  dset   = xr.open_dataset(ifile_mask_sh)
  SHlat1 = np.array(dset['latitude'][:,:])
  SHlon1 = np.array(dset['longitude'][:,:])
  dset2  = xr.open_dataset(ifile_siconc_sh)
  SHconcentration1 = np.array(dset2.nsidc_nt_seaice_conc_monthly[0:tdim_drift])

# Def dimensions

  tdim_nh,xdim_nh,ydim_nh = NHconcentration1.shape
  tdim_sh,xdim_sh,ydim_sh = SHconcentration1.shape

  lon_curv=lon
  lat_curv=lat
  a = lon_curv.shape[0]
  b = lon_curv.shape[1]
  for i in range(a):
    for j in range(b):
      if lon_curv[i,j]>180:
        lon_curv[i,j] = lon_curv[i,j]-360

  #Create a pyresample object holding the origin grid:
  orig_def = pyresample.geometry.SwathDefinition(lons=lon_curv, lats=lat_curv)
  #Create another pyresample object for the target (curvilinear) grid:
  if hems == 'n': #Arctic
    targ_def = pyresample.geometry.SwathDefinition(lons=NHlon1, lats=NHlat1)
    ux1 = np.zeros((tdim_nh,xdim_nh,ydim_nh))
    vy1 = np.zeros((tdim_nh,xdim_nh,ydim_nh))
  else:#Antarctic
    targ_def = pyresample.geometry.SwathDefinition(lons=SHlon1, lats=SHlat1)
    ux1 = np.zeros((tdim_sh,xdim_sh,ydim_sh))
    vy1 = np.zeros((tdim_sh,xdim_sh,ydim_sh))
  #sidrift_nearest interp
  ux1 = np.array([pyresample.kd_tree.resample_nearest(orig_def, ux[i, :, :], targ_def, radius_of_influence = 500000, fill_value=None) for i in range(tdim_nh)])
  idx = np.where(ux1 > 1000.00)
  ux1[idx] = np.nan
  vy1 = np.array([pyresample.kd_tree.resample_nearest(orig_def, vy[i, :, :], targ_def, radius_of_influence = 500000, fill_value=None) for i in range(tdim_nh)])
  idx = np.where(vy1 > 1000.00)
  vy1[idx] = np.nan

  #creat landmask of NSIDC-0051
  if hems == 'n': #Arctic
    land=np.zeros(((tdim_nh,xdim_nh,ydim_nh)))
    # print('land shape: ', land.shape)
    idx = np.where(np.isnan(NHconcentration1))
    land[idx] = 1
    #delete strange point
    idx = np.where((NHlat1>80) & (NHlon1>75) & (NHlon1<90))
    for i in range(tdim_nh):
      SQs=land[i,:,:]
      SQs[idx] = 0
      land[i,:,:]=SQs
      # print('land shape: ', land.shape)
  else: #Antarctic
    land=np.zeros(((tdim_sh,xdim_sh,ydim_sh)))
    idx = np.where(np.isnan(SHconcentration1))
    land[idx] = 1
    # print('land shape: ', land.shape)

  #Removed any data closer than 75 km (25km grid) to the coast  
  #Removed any data with sea-ice concentrations below 50%
  if hems == 'n': #Arctic
    land1=np.zeros(((tdim_nh,xdim_nh,ydim_nh)))
    land2=np.zeros(((tdim_nh,xdim_nh,ydim_nh))) 
    for t in range(tdim_nh):
      for i in range(xdim_nh):
        for j in range(ydim_nh-4):
          if abs(land[t,i,j]-land[t,i,j+1])==1:
            land1[t,i,j-3:j+4]=1
    for t in range(tdim_nh):
      for j in range(ydim_nh):
        for i in range(xdim_nh-4):
          if abs(land[t,i,j]-land[t,i+1,j])==1:
            land2[t,i-3:i+4,j]=1
    idx=np.where((land==1) | (land2==1) | (land1==1) | (NHconcentration1<50))#corrected
    ux1[idx]=np.nan
    vy1[idx]=np.nan
  else: #Antarctic
    land1=np.zeros(((tdim_sh,xdim_sh,ydim_sh)))
    land2=np.zeros(((tdim_sh,xdim_sh,ydim_sh))) 
    for t in range(tdim_sh):
      for i in range(xdim_sh):
        for j in range(ydim_sh-4):
          if abs(land[t,i,j]-land[t,i,j+1])==1:
            land1[t,i,j-3:j+4]=1
    for t in range(tdim_sh):
      for j in range(ydim_sh):
        for i in range(xdim_sh-4):
          if abs(land[t,i,j]-land[t,i+1,j])==1:
            land2[t,i-3:i+4,j]=1
    idx=np.where((land==1) | (land2==1) | (land1==1) | (SHconcentration1<50))#corrected
    ux1[idx]=np.nan
    vy1[idx]=np.nan

  return ux1, vy1

def compute_interp_nemo(lon, lat, ux, vy, ifile_mask_nh, ifile_mask_sh, ifile_siconc_nh, ifile_siconc_sh):
    ''' Input: -latitude, longitude of the original grid
               -ice vectors on the original grid
        Output: Interpolated and corrected ice vectors for NH and SH separately
    '''
    # Interp into NSIDC-0051 grid
    # Load NSIDC-0051 NH & SH grid and siconc
  
    tdim_drift = ux.shape[0]  # Make sure drift and conc are of the same length
  
    dset = xr.open_dataset(ifile_mask_nh)
    NHlat1 = np.array(dset['latitude'][:, :])
    NHlon1 = np.array(dset['longitude'][:, :])
    dset2 = xr.open_dataset(ifile_siconc_nh)
    NHconcentration1 = np.array(dset2.nsidc_nt_seaice_conc_monthly[0:tdim_drift])

    dset = xr.open_dataset(ifile_mask_sh)
    SHlat1 = np.array(dset['latitude'][:, :])
    SHlon1 = np.array(dset['longitude'][:, :])
    dset2 = xr.open_dataset(ifile_siconc_sh)
    SHconcentration1 = np.array(dset2.nsidc_nt_seaice_conc_monthly[0:tdim_drift])

    # Def dimensions

    tdim_nh, xdim_nh, ydim_nh = NHconcentration1.shape
    tdim_sh, xdim_sh, ydim_sh = SHconcentration1.shape

    lon_curv = lon
    lat_curv = lat
    mask = lon_curv > 180
    lon_curv[mask] -= 360
    # lon_curv[lon_curv > 180] -= 360

    # Create a pyresample object holding the origin grid:
    orig_def = pyresample.geometry.SwathDefinition(lons=lon_curv, lats=lat_curv)
  
    # Create another pyresample object for the target (curvilinear) grid:
    targ_def_nh = pyresample.geometry.SwathDefinition(lons=NHlon1, lats=NHlat1)
    targ_def_sh = pyresample.geometry.SwathDefinition(lons=SHlon1, lats=SHlat1)
    
    # Initialize arrays for interpolated ice vectors and land masks
    ux_nh = np.zeros((tdim_nh, xdim_nh, ydim_nh))
    vy_nh = np.zeros((tdim_nh, xdim_nh, ydim_nh))
    land_nh = np.zeros((tdim_nh, xdim_nh, ydim_nh))
    
    ux_sh = np.zeros((tdim_sh, xdim_sh, ydim_sh))
    vy_sh = np.zeros((tdim_sh, xdim_sh, ydim_sh))
    land_sh = np.zeros((tdim_sh, xdim_sh, ydim_sh))

    # sidrift_nearest interp for NH
    for i in range(tdim_nh):
        ux_nh[i, :, :] = pyresample.kd_tree.resample_nearest(orig_def, ux[i, :, :], targ_def_nh, radius_of_influence=500000, fill_value=None)
        vy_nh[i, :, :] = pyresample.kd_tree.resample_nearest(orig_def, vy[i, :, :], targ_def_nh, radius_of_influence=500000, fill_value=None)

    # Set values greater than 1000 to NaN for NH
    idx = np.where(ux_nh > 1000.00)
    ux_nh[idx] = np.nan
    idx = np.where(vy_nh > 1000.00)
    vy_nh[idx] = np.nan

    # create landmask of NSIDC-0051 for NH
    idx = np.where(np.isnan(NHconcentration1))
    land_nh[idx] = 1
    idx = np.where((NHlat1 > 80) & (NHlon1 > 75) & (NHlon1 < 90))
    land_nh[idx] = 0

    # Removed any data closer than 75 km (25km grid) to the coast and below 50% concentration for NH
    land1_nh = np.zeros((tdim_nh, xdim_nh, ydim_nh))
    land2_nh = np.zeros((tdim_nh, xdim_nh, ydim_nh))

    for t in range(tdim_nh):
        land1_nh[t, :, :-1] = np.abs(np.diff(land_nh[t, :, :], axis=1))
        land2_nh[t, :-1, :] = np.abs(np.diff(land_nh[t, :, :], axis=0))

    idx = np.where((land_nh == 1) | (land2_nh == 1) | (land1_nh == 1) | (NHconcentration1 < 50))
    ux_nh[idx] = np.nan
    vy_nh[idx] = np.nan

    # sidrift_nearest interp for SH
    for i in range(tdim_sh):
        ux_sh[i, :, :] = pyresample.kd_tree.resample_nearest(orig_def, ux[i, :, :], targ_def_sh, radius_of_influence=500000, fill_value=None)
        vy_sh[i, :, :] = pyresample.kd_tree.resample_nearest(orig_def, vy[i, :, :], targ_def_sh, radius_of_influence=500000, fill_value=None)

    # Set values greater than 1000 to NaN for SH
    idx = np.where(ux_sh > 1000.00)
    ux_sh[idx] = np.nan
    idx = np.where(vy_sh > 1000.00)
    vy_sh[idx] = np.nan

    # create landmask of NSIDC-0051 for SH
    idx = np.where(np.isnan(SHconcentration1))
    land_sh[idx] = 1

    # Removed any data closer than 25 km (25km grid) to the coast and below 50% concentration for SH
    land1_sh = np.zeros((tdim_sh, xdim_sh, ydim_sh))
    land2_sh = np.zeros((tdim_sh, xdim_sh, ydim_sh))

    for t in range(tdim_sh):
        land1_sh[t, :, :-1] = np.abs(np.diff(land_sh[t, :, :], axis=1))
        land2_sh[t, :-1, :] = np.abs(np.diff(land_sh[t, :, :], axis=0))

    idx = np.where((land_sh == 1) | (land2_sh == 1) | (land1_sh == 1) | (SHconcentration1 < 50))
    ux_sh[idx] = np.nan
    vy_sh[idx] = np.nan

    return ux_nh, vy_nh, ux_sh, vy_sh

def compute_MKE_metrics(MKE, MKE1):
  ''' Input: - Mean Kinetic Energy (MKE) in the Arctic or Antarctic from two datasets
      Output: Magnitude errors between two ice drift datasets in the Arctic or Antarctic
  '''
  nt, ny, nx = MKE.shape
  #Calculate the mean cycle...
  conc = np.array([np.nanmean(MKE[m::12,:,:], axis=0) for m in range(12)])
  conc1 = np.array([np.nanmean(MKE1[m::12,:,:], axis=0) for m in range(12)])
  
  #Now we prepare, for each cell, a variable containing the abs value of errors
  #Calculate errors on mean cycle...
  error_mean_conc=np.array([abs(conc[m,:,:] - conc1[m,:,:]) for m in range(12)])
  
  #Calculate the global error by hemisphere
  #We don't want take into account cells that are ice free (e.g. in tropics ) or with nan values. So creat two masks.
  mask=np.zeros(((12,ny,nx)))
  for jt in range(12):
    for jy in np.arange(ny):
      for jx in np.arange(nx):
        if conc[jt,jy,jx] == 0 and conc1[jt,jy,jx] == 0 :  
          mask[jt,jy,jx] = 0
        elif np.isnan(conc[jt,jy,jx]) or np.isnan(conc1[jt,jy,jx]):
          mask[jt,jy,jx] = 0
        else:
          mask[jt,jy,jx] = 1.0

  #Calculate the global error by hemisphere
  error_mean_monthly = np.array([(np.nansum(error_mean_conc[m,:,:]*mask[m,:,:])/np.nansum(mask[m,:,:])) for m in range(12)])
  ndpm=[31,28,31,30,31,30,31,31,30,31,30,31];
  error_mean=np.sum(error_mean_monthly*ndpm)/np.sum(ndpm)
  
  return error_mean

def compute_vectorcorr_metrics(u1, u2, v1, v2):
  ''' 
  Vector correlation coefficients based on crosby (1993)
      Input: - Ice vectors in the Arctic or Antarctic from two datasets
      Output: Vector correlation coefficients between two ice drift datasets in the Arctic or Antarctic
  '''
  nt, ny, nx = u1.shape
  idx=np.where(np.isnan(u1) | np.isnan(v1) | np.isnan(u2) | np.isnan(v2))#corrected
  u1[idx]=np.nan
  v1[idx]=np.nan
  u2[idx]=np.nan
  v2[idx]=np.nan

  u_1=ma.masked_invalid(u1)
  v_1=ma.masked_invalid(v1)
  u_2=ma.masked_invalid(u2)
  v_2=ma.masked_invalid(v2)

  #variance u  covariance uv
  u1u2=np.zeros((ny,nx))
  u1u1=np.zeros((ny,nx))
  u2u2=np.zeros((ny,nx))
  u1v1=np.zeros((ny,nx))
  v1v1=np.zeros((ny,nx))
  u1v2=np.zeros((ny,nx))
  v2v2=np.zeros((ny,nx))
  u2v2=np.zeros((ny,nx))
  v1v2=np.zeros((ny,nx))
  v1u2=np.zeros((ny,nx))
  for i in range(ny):
    for j in range(nx):
      u1u2[i,j] = ma.cov(u_1[:,i,j],u_2[:,i,j],rowvar=True)[0,1]
      u1u1[i,j] = ma.cov(u_1[:,i,j],u_2[:,i,j],rowvar=True)[0,0]
      u2u2[i,j] = ma.cov(u_1[:,i,j],u_2[:,i,j],rowvar=True)[1,1]
      u1v1[i,j] = ma.cov(u_1[:,i,j],v_1[:,i,j],rowvar=True)[0,1]
      v1v1[i,j] = ma.cov(u_1[:,i,j],v_1[:,i,j],rowvar=True)[1,1] 
      u1v2[i,j] = ma.cov(u_1[:,i,j],v_2[:,i,j],rowvar=True)[0,1]
      v2v2[i,j] = ma.cov(u_1[:,i,j],v_2[:,i,j],rowvar=True)[1,1]
      u2v2[i,j] = ma.cov(u_2[:,i,j],v_2[:,i,j],rowvar=True)[0,1]
      v1v2[i,j] = ma.cov(v_1[:,i,j],v_2[:,i,j],rowvar=True)[0,1]
      v1u2[i,j] = ma.cov(v_1[:,i,j],u_2[:,i,j],rowvar=True)[0,1]

  f0=u1u1*(u2u2*(v1v2)**2+v2v2*(v1u2)**2)+v1v1*(u2u2*(u1v2)**2+v2v2*(u1u2)**2)+2*(u1v1*u1v2*v1u2*u2v2)+2*(u1v1*u1u2*v1v2*u2v2)
  f1=-2*(u1u1*v1u2*v1v2*u2v2)-2*(v1v1*u1u2*u1v2*u2v2)-2*(u2u2*u1v1*u1v2*v1v2)-2*(v2v2*u1v1*u1u2*v1u2)
  f=f0+f1
  g=(u1u1*v1v1-u1v1**2)*(u2u2*v2v2-u2v2**2)
  idx=np.where(g==0)
  g[idx]=np.nan
  corr=f/g/2
  #if number less than 11, the correlation coefficient is not valid
  #keep significant ice-motion vector correlation coefficients at a level of 99%
  n=np.ones(((nt,ny,nx)))
  idx=np.where(np.isnan(u_1) | np.isnan(v_1) | np.isnan(u_2) | np.isnan(v_2))
  n[idx]=0
  n1 = np.array(np.squeeze([np.nansum(n,axis=0)]))
  Q=n1*corr
  idx=np.where(n1<11)
  corr[idx]=np.nan
  idx=np.where(Q<8)  
  corr[idx]=np.nan
  corrmean=np.nanmean(corr)
  
  return corr, corrmean

def compute_siedge_metrics(concentration, concentration1, cellarea):
  ''' Input: - sea ice concentration (%) in the Arctic or Antarctic from two datasets
             - cellarea: array of grid cell areas in the Arctic or Antarctic (square meters)
      Output: Intergrated Ice Edge Error (IIEE) in the Arctic or Antarctic
  ''' 
  nt, ny, nx = concentration.shape
  concmask=np.zeros(((nt,ny,nx)))
  conc1mask=np.zeros(((nt,ny,nx)))
  idx = np.where(concentration >=15)
  concmask[idx] = 1
  idx = np.where(concentration1 >=15)
  conc1mask[idx] = 1
  IIEE=np.array([np.nansum(np.abs(concmask[jt,:,:]-conc1mask[jt,:,:])*cellarea[:,:]) for jt in range(nt)])/10**12
  AEE=np.abs(np.array([np.nansum((concmask[jt,:,:]-conc1mask[jt,:,:])*cellarea[:,:]) for jt in range(nt)])/10**12)
  ME=IIEE-AEE

  cycle = np.array([np.nanmean(IIEE[m::12]) for m in range(12)])
  ndpm=[31,28,31,30,31,30,31,31,30,31,30,31]
  error_mean=np.sum(cycle*ndpm)/np.sum(ndpm) 

  return IIEE, AEE, ME, error_mean



