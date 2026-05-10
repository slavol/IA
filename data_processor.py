import pandas as pd
import requests
import numpy as np
from functools import lru_cache


def _detect_separator(uploaded_file):
    uploaded_file.seek(0)
    sample = uploaded_file.read(4096)
    uploaded_file.seek(0)
    if isinstance(sample, bytes):
        sample = sample.decode("utf-8", errors="ignore")

    candidates = [";", ",", "\t", "|"]
    counts = {sep: sample.count(sep) for sep in candidates}
    separator = max(counts, key=counts.get)
    return separator if counts[separator] > 0 else None


def _read_csv_fast(uploaded_file):
    separator = _detect_separator(uploaded_file)
    if separator:
        return pd.read_csv(uploaded_file, sep=separator, na_values=["?"])
    return pd.read_csv(uploaded_file, sep=None, engine="python", na_values=["?"])


@lru_cache(maxsize=32)
def _fetch_weather(lat, lon, start_date, end_date):
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start_date}&end_date={end_date}"
        "&hourly=shortwave_radiation,temperature_2m&timezone=auto"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    resp = response.json()
    if 'hourly' not in resp:
        reason = resp.get('reason', 'API-ul meteo nu a returnat date orare.')
        raise ValueError(f"Eroare Open-Meteo: {reason}")
    return resp

def process_all_data(uploaded_file, time_col, power_col, lat, lon, solar_area, solar_type, prices, clock_col=None):
    """
    Funcția principală care curăță datele, extrage vremea și calculează prețurile.
    """
    uploaded_file.seek(0)
    df = _read_csv_fast(uploaded_file)
    
    selected_cols = [time_col, power_col]
    if clock_col:
        selected_cols.append(clock_col)
    df = df[selected_cols].copy()

    if clock_col:
        datetime_series = df[time_col].astype(str).str.strip() + " " + df[clock_col].astype(str).str.strip()
        datetime_col = "Datetime"
    else:
        datetime_series = df[time_col]
        datetime_col = time_col

    df[datetime_col] = pd.to_datetime(datetime_series, dayfirst=True, errors='coerce')
    df.dropna(subset=[datetime_col], inplace=True)
    df.set_index(datetime_col, inplace=True)
    
    df[power_col] = pd.to_numeric(df[power_col], errors='coerce')
    df.loc[df[power_col] < 0, power_col] = 0 
    df = df[[power_col]]
    
    df_hourly = df.resample('h').mean()
    df_hourly[power_col] = df_hourly[power_col].interpolate(method='linear').fillna(0)
    df_hourly.rename(columns={power_col: 'Consum_kW'}, inplace=True)

    start_date = df_hourly.index.min().strftime('%Y-%m-%d')
    end_date = df_hourly.index.max().strftime('%Y-%m-%d')
    
    resp = _fetch_weather(round(float(lat), 4), round(float(lon), 4), start_date, end_date)
    
    weather_df = pd.DataFrame({
        'Datetime': pd.to_datetime(resp['hourly']['time']),
        'Radiatie_W_m2': resp['hourly']['shortwave_radiation'],
        'Temperatura_C': resp['hourly']['temperature_2m']
    })
    weather_df.set_index('Datetime', inplace=True)
    weather_df.index = weather_df.index.tz_localize(None)
    df_hourly.index = df_hourly.index.tz_localize(None)

    # 430 W pe 1.9 m² înseamnă aproximativ 22.6% eficiență STC.
    # Factorul de sistem modelează pierderi reale și câștigul orientării cu urmărire.
    panel_efficiency = 430 / (1.9 * 1000)
    system_factor = 0.95 if "Urmărire" in solar_type else 0.78
    eficienta = panel_efficiency * system_factor
    weather_df['Productie_Solara_kW'] = (weather_df['Radiatie_W_m2'] * solar_area * eficienta) / 1000.0

    final_df = df_hourly.join(weather_df, how='inner')

    # Aplicăm prețurile personalizate din interfață
    def get_custom_price(hour):
        if 18 <= hour <= 22: return prices['peak']
        elif 10 <= hour <= 16: return prices['day']
        elif 0 <= hour <= 6: return prices['night']
        else: return prices['standard']
            
    final_df['Pret_RON_kWh'] = final_df.index.hour.map(get_custom_price)
    final_df['Pret_Export_RON_kWh'] = prices.get('export', 0.0)
    
    final_df['Ora'] = final_df.index.hour
    final_df['Ziua_Saptamanii'] = final_df.index.dayofweek

    return final_df
