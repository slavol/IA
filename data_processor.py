import pandas as pd
import requests
import numpy as np

def process_all_data(uploaded_file, time_col, power_col, lat, lon, solar_area, solar_type, prices):
    """
    Funcția principală care curăță datele, extrage vremea și calculează prețurile.
    """
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, sep=None, engine='python')
    
    df = df[[time_col, power_col]].copy()
    df[time_col] = pd.to_datetime(df[time_col], dayfirst=True, errors='coerce')
    df.dropna(subset=[time_col], inplace=True)
    df.set_index(time_col, inplace=True)
    
    df[power_col] = pd.to_numeric(df[power_col], errors='coerce')
    df.loc[df[power_col] < 0, power_col] = 0 
    
    df_hourly = df.resample('h').mean()
    df_hourly[power_col] = df_hourly[power_col].interpolate(method='linear').fillna(0)
    df_hourly.rename(columns={power_col: 'Consum_kW'}, inplace=True)

    start_date = df_hourly.index.min().strftime('%Y-%m-%d')
    end_date = df_hourly.index.max().strftime('%Y-%m-%d')
    
    url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}&hourly=shortwave_radiation,temperature_2m&timezone=auto"
    resp = requests.get(url).json()
    
    weather_df = pd.DataFrame({
        'Datetime': pd.to_datetime(resp['hourly']['time']),
        'Radiatie_W_m2': resp['hourly']['shortwave_radiation'],
        'Temperatura_C': resp['hourly']['temperature_2m']
    })
    weather_df.set_index('Datetime', inplace=True)
    weather_df.index = weather_df.index.tz_localize(None)
    df_hourly.index = df_hourly.index.tz_localize(None)

    eficienta = 0.26 if "Urmărire" in solar_type else 0.20
    weather_df['Productie_Solara_kW'] = (weather_df['Radiatie_W_m2'] * solar_area * eficienta) / 1000.0

    final_df = df_hourly.join(weather_df, how='inner')

    # Aplicăm prețurile personalizate din interfață
    def get_custom_price(hour):
        if 18 <= hour <= 22: return prices['peak']
        elif 10 <= hour <= 16: return prices['day']
        elif 0 <= hour <= 6: return prices['night']
        else: return prices['standard']
            
    final_df['Pret_RON_kWh'] = final_df.index.hour.map(get_custom_price)
    
    final_df['Ora'] = final_df.index.hour
    final_df['Ziua_Saptamanii'] = final_df.index.dayofweek

    return final_df