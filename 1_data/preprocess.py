"""
Step 1: merge the lake observations with the daily ERA5 weather.

    python3 1_data/preprocess.py        # from the repository root

Reads   data/oxygen_data_clean.csv   temperature and DO profiles with lake attributes and Secchi depth
        data/ERA5_daily_means.csv    daily ERA5 weather per ERA5 cell (ERA_id)
        data/lakes_list.csv          lake -> ERA5 cell (ERA_id)
Writes  outputs/data_final.csv       observations matched to their day's weather (input of prepare_data.py)

Profiles are averaged per lake, day and depth; weather lags (1-10 days) and rolling means (14-90 days) are
added and rows without a full weather history are dropped; implausible values (T, DO or Secchi >= 40) and
lakes outside North America (lon -170 to -50, lat 5 to 85) are removed.
"""
import os

import numpy as np
import pandas as pd


df_oxygen = pd.read_csv('data/oxygen_data_clean.csv')
df_oxygen['date'] = pd.to_datetime(df_oxygen['date'])
df_oxygen['date'] = df_oxygen["date"].dt.floor("D")
df_oxygen = df_oxygen.groupby(["lake_id",'name', "date",'depth'], as_index=False).mean(numeric_only=True)

era5_drivers = pd.read_csv('data/ERA5_daily_means.csv')
era5_drivers['date'] = pd.to_datetime(era5_drivers['date'])
era5_drivers.rename(columns={'ERA_id':'lake_id'}, inplace=True)   # NB: here 'lake_id' is the ERA5 cell, mapped to the lakes below
era5_drivers['date'] = era5_drivers["date"].dt.floor("D")
era5_drivers = era5_drivers.groupby(["lake_id", "date"], as_index=False).mean(numeric_only=True)


era5_drivers.rename(columns={'Air_Temperature_celsius':'air_temp',
                             'Shortwave_Radiation_Downwelling_wattPerMeterSquared':'short_wave',
                             'Longwave_Radiation_Downwelling_wattPerMeterSquared':'long_wave',
                             'Relative_Humidity_percent':'humidity',
                             'Ten_Meter_Elevation_Wind_Speed_meterPerSecond':'wind_speed',
                             'Rain_kilogramPerMeterSquarePerSecond':'rain',
                             'Snow_kilogramPerMeterSquarePerSecond':'snow'}, inplace=True)
                             

era5_variables = era5_drivers.columns[2:]


def add_lags_and_rolls(df, variables, lags, rolls):
    
  df.sort_values(by=['lake_id','date'], inplace=True)
  
  # For each variable
  for var in variables:
    # Add lags
    for lag in lags:
      df[f"{var}_lag{lag}"] = df.groupby('lake_id')[var].shift(lag)
    
    # Add rolling means
    for roll in rolls:
      df[f"{var}_roll{roll}"] = df.groupby('lake_id')[var].shift(1).rolling(window=roll, min_periods=1).mean().reset_index(level=0, drop=True)
  
  df['month_sin'] = np.sin(2 * np.pi * df['date'].dt.month / 12)
  df['month_cos'] = np.cos(2 * np.pi * df['date'].dt.month / 12)
  
  df['day_sin'] = np.sin(2 * np.pi * df['date'].dt.dayofyear / 366)
  df['day_cos'] = np.cos(2 * np.pi * df['date'].dt.dayofyear / 366)
  return df.dropna()


lags = np.arange(1,11)
rolls = [14,30,60,90]

era5_drivers_augm = add_lags_and_rolls(era5_drivers, era5_variables, lags, rolls)

#####################################################################################

# match each lake to its own ERA5 cell (lakes_list.csv: lake_id -> ERA_id)
lake_to_era = pd.read_csv('data/lakes_list.csv', usecols=['lake_id', 'ERA_id'])
df_oxygen = df_oxygen.merge(lake_to_era, on='lake_id', how='left')
df_combined = pd.merge(df_oxygen, era5_drivers_augm.rename(columns={'lake_id': 'ERA_id'}),
                       on=['ERA_id', 'date'], how='left').drop(columns='ERA_id')
df_combined.dropna(subset=era5_variables, inplace=True)


df_combined = df_combined[df_combined.temp < 40]
df_combined = df_combined[df_combined.do_con < 40]
df_combined = df_combined[df_combined.secchi < 40]

df_combined = df_combined[df_combined["lon"].between(-170, -50) & df_combined["lat"].between(5, 85)].copy()
os.makedirs('outputs', exist_ok=True)
df_combined.to_csv('outputs/data_final.csv')
