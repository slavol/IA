import streamlit as st
import pandas as pd
from io import BytesIO
from data_processor import process_all_data
from ml_model import train_predictive_model
from rl_environment import SmartHomeEnv, train_rl_agent

st.set_page_config(page_title="Management Energetic", layout="wide")

PANEL_AREA_M2 = 1.9
PANEL_POWER_W = 430
FIXED_SYSTEM_FACTOR = 0.78
TRACKING_SYSTEM_FACTOR = 0.95
MAX_BATTERY_POWER_KW = 5.0

SEASON_TARGETS = {
    "Iarnă": (1, 15),
    "Primăvară": (4, 15),
    "Vară": (7, 15),
    "Toamnă": (10, 15),
}


def closest_available_timestamp(index, month, day):
    target = pd.Timestamp(year=index.min().year, month=month, day=day)
    if target < index.min():
        target = pd.Timestamp(year=index.min().year + 1, month=month, day=day)
    distances = (index - target).to_series(index=index).abs()
    return distances.idxmin()


def first_timestamp_on_or_after(index, selected_date):
    selected_timestamp = pd.Timestamp(selected_date)
    valid_index = index[index >= selected_timestamp]
    if len(valid_index) == 0:
        return index[-1]
    return valid_index[0]


def estimate_solar_output(df, panel_count, solar_type):
    panel_efficiency = PANEL_POWER_W / (PANEL_AREA_M2 * 1000)
    system_factor = TRACKING_SYSTEM_FACTOR if "Urmărire" in solar_type else FIXED_SYSTEM_FACTOR
    solar_area = panel_count * PANEL_AREA_M2
    return (df['Radiatie_W_m2'] * solar_area * panel_efficiency * system_factor) / 1000.0


def simulate_system_bill(df, panel_count, battery_capacity, solar_type):
    solar = estimate_solar_output(df, panel_count, solar_type)
    prices = df['Pret_RON_kWh'].to_numpy()
    consumption = df['Consum_kW'].to_numpy()
    solar_values = solar.to_numpy()

    battery = battery_capacity / 2.0
    max_power = min(MAX_BATTERY_POWER_KW, max(battery_capacity, 0.0))
    discharge_price = df['Pret_RON_kWh'].median()

    total_cost = 0.0
    total_import = 0.0
    total_surplus = 0.0

    for consum, productie, price in zip(consumption, solar_values, prices):
        net = productie - consum

        if net >= 0:
            charge = min(net, max_power, battery_capacity - battery)
            battery += charge
            surplus = net - charge
            import_kwh = 0.0
        else:
            demand = -net
            discharge = 0.0
            if price >= discharge_price:
                discharge = min(demand, max_power, battery)
                battery -= discharge
            demand -= discharge

            import_kwh = max(demand, 0.0)
            surplus = 0.0

        total_import += import_kwh
        total_surplus += surplus
        total_cost += import_kwh * price

    return total_cost, total_import, total_surplus


def recommend_system_size(df, solar_type, target_bill_ratio=0.10, max_panels=40, max_battery=40):
    baseline_cost = (df['Consum_kW'] * df['Pret_RON_kWh']).sum()
    target_cost = baseline_cost * target_bill_ratio
    total_consumption = df['Consum_kW'].sum()
    best = None

    for panel_count in range(4, max_panels + 1, 2):
        for battery in range(0, max_battery + 1, 5):
            cost, import_kwh, surplus_kwh = simulate_system_bill(df, panel_count, battery, solar_type)
            reduction = (baseline_cost - cost) / baseline_cost if baseline_cost > 0 else 0
            surplus_ratio = surplus_kwh / total_consumption if total_consumption > 0 else 0
            near_zero_penalty = max(cost - target_cost, 0) * 3.0
            equipment_penalty = panel_count * 12.0 + battery * 8.0
            surplus_penalty = surplus_kwh * 0.08
            oversize_penalty = max(surplus_ratio - 0.35, 0) * baseline_cost
            score = cost + near_zero_penalty + equipment_penalty + surplus_penalty + oversize_penalty
            result = {
                'panel_count': panel_count,
                'area': panel_count * PANEL_AREA_M2,
                'battery': battery,
                'cost': cost,
                'import_kwh': import_kwh,
                'surplus_kwh': surplus_kwh,
                'surplus_ratio': surplus_ratio,
                'reduction': reduction,
                'score': score,
            }

            if best is None or result['score'] < best['score']:
                best = result

    return baseline_cost, best, best['cost'] <= target_cost


@st.cache_data(show_spinner=False)
def process_uploaded_data_cached(file_bytes, time_col, power_col, lat, lon, solar_area, solar_type, prices, clock_col):
    return process_all_data(
        BytesIO(file_bytes),
        time_col,
        power_col,
        lat,
        lon,
        solar_area,
        solar_type,
        prices,
        clock_col=clock_col,
    )


@st.cache_data(show_spinner=False)
def recommend_system_size_cached(df, solar_type, max_panels, max_battery):
    return recommend_system_size(
        df,
        solar_type,
        max_panels=max_panels,
        max_battery=max_battery,
    )

# --- BARA LATERALĂ: TOATE SETĂRILE ---
with st.sidebar:
    st.title("Configurare sistem")
    st.markdown("Definește parametrii de simulare înainte de procesarea datelor.")
    
    with st.expander("Setări locuință și baterie", expanded=True):
        lat = st.number_input("Latitudine", value=45.75, format="%.4f")
        lon = st.number_input("Longitudine", value=21.22, format="%.4f")
        panel_count = st.number_input("Număr panouri solare", value=14, min_value=0, step=1)
        solar_area = panel_count * PANEL_AREA_M2
        st.caption(f"Folosit în calcul: {solar_area:.1f} m², aproximativ {panel_count * PANEL_POWER_W / 1000:.1f} kWp.")
        solar_type = st.selectbox("Tip orientare", ["Fixă", "Urmărire solară"])
        battery_capacity = st.number_input("Capacitate baterie (kWh)", value=10.0, min_value=1.0)
        max_recommend_panels = st.number_input("Limită recomandare panouri", value=40, min_value=4, max_value=120, step=2)
        max_recommend_battery = st.number_input("Limită recomandare baterie (kWh)", value=40, min_value=0, max_value=120, step=5)

    with st.expander("Tarife energie (RON/kWh)", expanded=False):
        price_night = st.number_input("Noapte (00:00-06:00)", value=0.40, step=0.05)
        price_day = st.number_input("Zi/Prânz (10:00-16:00)", value=0.20, step=0.05)
        price_peak = st.number_input("Vârf (18:00-22:00)", value=1.50, step=0.05)
        price_standard = st.number_input("Standard (Restul orelor)", value=0.68, step=0.05)
        prices = {'night': price_night, 'day': price_day, 'peak': price_peak, 'standard': price_standard}

    with st.expander("Parametri de antrenare", expanded=False):
        st.markdown("**Model predictiv LSTM**")
        epochs_ml = st.slider("Epoci de antrenare (LSTM)", min_value=5, max_value=100, value=20)
        st.markdown("**Agent de optimizare PPO**")
        timesteps_rl = st.slider("Pași de simulare (PPO)", min_value=5000, max_value=50000, value=20000, step=5000)

# --- ZONA PRINCIPALĂ ---
st.title("Sistem de management energetic")
st.markdown("Analizează consumul, producția solară și strategia de utilizare a bateriei.")

# Creăm Tab-urile
tab1, tab2, tab3 = st.tabs(["1. Date și preprocesare", "2. Antrenare", "3. Simulare și rezultate"])

# ================= TAB 1: PREPROCESARE =================
with tab1:
    st.header("Încărcare istoric consum")
    uploaded_file = st.file_uploader("Încarcă fișierul CSV de la contor", type=['csv', 'txt'])

    if uploaded_file is not None:
        try:
            file_bytes = uploaded_file.getvalue()
            df_preview = pd.read_csv(BytesIO(file_bytes), sep=None, engine='python', nrows=5)
            cols = df_preview.columns.tolist()
            time_like_cols = [col for col in cols if col.lower() in ("time", "ora", "hour")]
            default_clock = time_like_cols[0] if time_like_cols else "(niciuna)"
            clock_options = ["(niciuna)"] + cols

            col1, col2, col3 = st.columns(3)
            with col1:
                time_col = st.selectbox("Coloana dată / dată și oră:", options=cols)
            with col2:
                clock_col_ui = st.selectbox(
                    "Coloana oră (opțional):",
                    options=clock_options,
                    index=clock_options.index(default_clock)
                )
            with col3:
                power_col = st.selectbox("Coloana consum (kW):", options=cols)
            clock_col = None if clock_col_ui == "(niciuna)" else clock_col_ui
                
            if st.button("Procesează datele", use_container_width=True):
                with st.status("Se pregătește setul de date...", expanded=True) as status:
                    st.write("Se citește fișierul și se agregă datele la nivel orar.")
                    st.write("Se verifică istoricul meteo. Rezultatele sunt memorate pentru încărcări repetate.")
                    df_procesat = process_uploaded_data_cached(
                        file_bytes,
                        time_col,
                        power_col,
                        lat,
                        lon,
                        solar_area,
                        solar_type,
                        prices,
                        clock_col,
                    )
                    st.session_state['dataset'] = df_procesat
                    st.session_state['config'] = {
                        'battery_capacity': battery_capacity,
                        'panel_count': panel_count,
                        'solar_area': solar_area,
                    }
                    st.session_state.pop('lstm_model', None)
                    st.session_state.pop('lstm_scaler', None)
                    st.session_state.pop('rl_model', None)
                    status.update(label="Datele au fost procesate.", state="complete", expanded=False)
                st.success("Datele au fost procesate. Continuă cu antrenarea modelelor.")
                preview_chart = df_procesat[['Consum_kW', 'Productie_Solara_kW']].rename(columns={
                    'Consum_kW': 'Consum kW',
                    'Productie_Solara_kW': 'Producție solară kW',
                })
                st.line_chart(preview_chart.head(14 * 24))

                daily = df_procesat[['Consum_kW', 'Productie_Solara_kW']].resample('D').sum()
                current_coverage = (
                    daily['Productie_Solara_kW'].sum() / daily['Consum_kW'].sum() * 100
                    if daily['Consum_kW'].sum() > 0 else 0
                )
                per_panel_daily = daily['Productie_Solara_kW'].sum() / max(panel_count, 1) / max(len(daily), 1)

                st.subheader("Diagnostic rapid al datelor")
                q1, q2, q3 = st.columns(3)
                q1.metric("Consum mediu zilnic", f"{daily['Consum_kW'].mean():.1f} kWh")
                q2.metric("Producție medie / panou / zi", f"{per_panel_daily:.2f} kWh")
                q3.metric("Acoperire solară brută", f"{current_coverage:.1f} %")
                st.caption(
                    "Acoperirea solară brută compară energia produsă total cu energia consumată total. "
                    "Nu înseamnă automat factură zero, deoarece producția și consumul apar la ore diferite."
                )

                st.subheader("Recomandare dimensionare sistem")
                with st.status("Se calculează recomandarea de dimensionare...", expanded=True) as status:
                    st.write("Se testează combinații de panouri și baterii în limitele alese.")
                    st.write("Se penalizează surplusul mare și sistemele supradimensionate.")
                    baseline_cost, recommendation, reached_target = recommend_system_size_cached(
                        df_procesat,
                        solar_type,
                        max_recommend_panels,
                        max_recommend_battery,
                    )
                    status.update(label="Recomandarea a fost calculată.", state="complete", expanded=False)

                r1, r2, r3 = st.columns(3)
                r1.metric(
                    "Panouri recomandate",
                    f"{recommendation['panel_count']:.0f}",
                    f"{recommendation['area']:.1f} m² / {recommendation['panel_count'] * PANEL_POWER_W / 1000:.1f} kWp"
                )
                r2.metric("Baterie recomandată", f"{recommendation['battery']:.0f} kWh")
                r3.metric("Factură estimată", f"{recommendation['cost']:.2f} RON", f"{recommendation['reduction'] * 100:.1f} % reducere")

                if reached_target:
                    st.success(
                        "Recomandarea atinge pragul de factură aproape zero pentru datele analizate "
                        "(sub 10% din factura fără panouri), fără să urmărească supradimensionarea agresivă."
                    )
                else:
                    st.warning(
                        "În limitele testate, factura aproape zero nu este atinsă complet. "
                        "Recomandarea afișată este cea mai echilibrată variantă găsită între cost, surplus și mărimea sistemului. "
                        "Pentru o factură mai mică, crește limitele maxime de panouri sau baterie."
                    )

                st.caption(
                    f"Referință: fără panouri, factura estimată pe perioada analizată este "
                    f"{baseline_cost:.2f} RON. Recomandarea ar cumpăra din rețea aproximativ "
                    f"{recommendation['import_kwh']:.1f} kWh și ar avea surplus solar estimat de "
                    f"{recommendation['surplus_kwh']:.1f} kWh "
                    f"({recommendation['surplus_ratio'] * 100:.1f}% din consumul analizat)."
                )
        except Exception as e:
            st.error(f"Eroare: {e}")

# ================= TAB 2: ANTRENARE MODELE =================
with tab2:
    st.header("Antrenare modele")
    if 'dataset' in st.session_state:
        st.info("Se antrenează modelul predictiv LSTM și agentul PPO pentru controlul bateriei.")
        
        if st.button("Pornește antrenarea", type="primary", use_container_width=True):
            
            # Etapa 1: ML
            with st.status("Pasul 1/2: antrenare model predictiv LSTM", expanded=True) as status:
                df_procesat = st.session_state['dataset']
                model_lstm, scaler_lstm = train_predictive_model(
                    df_procesat,
                    seq_length=24,
                    epochs=epochs_ml,
                )
                st.session_state['lstm_model'] = model_lstm
                st.session_state['lstm_scaler'] = scaler_lstm
                status.update(label="Pasul 1/2 finalizat: modelul LSTM a fost antrenat.", state="complete", expanded=False)
            
            # Etapa 2: RL
            with st.status("Pasul 2/2: antrenare agent PPO pentru controlul bateriei", expanded=True) as status:
                rl_model, rl_env = train_rl_agent(
                    df_procesat,
                    st.session_state['config']['battery_capacity'],
                    timesteps=timesteps_rl,
                )
                st.session_state['rl_model'] = rl_model
                status.update(label="Pasul 2/2 finalizat: agentul PPO a fost antrenat.", state="complete", expanded=False)
            
            st.success("Antrenarea s-a încheiat. Continuă cu simularea.")
    else:
        st.warning("Încarcă și procesează datele înainte de antrenare.")

# ================= TAB 3: SIMULARE & REZULTATE =================
with tab3:
    st.header("Rezultate financiare")
    if 'rl_model' in st.session_state:
        dataset = st.session_state['dataset']
        st.caption(
            "Raportul estimează factura de energie cumpărată din rețea. "
            "Surplusul produs de panouri este afișat separat și nu este scăzut ca venit din factură."
        )

        selection_mode = st.radio(
            "Alege perioada de simulare",
            ["Anotimp", "Dată manuală"],
            horizontal=True,
        )

        if selection_mode == "Anotimp":
            selected_season = st.selectbox("Anotimp", list(SEASON_TARGETS.keys()), index=0)
            month, day = SEASON_TARGETS[selected_season]
            start_timestamp = closest_available_timestamp(dataset.index, month, day)
        else:
            selected_date = st.date_input(
                "Data de start",
                value=dataset.index.min().date(),
                min_value=dataset.index.min().date(),
                max_value=dataset.index.max().date(),
            )
            start_timestamp = first_timestamp_on_or_after(dataset.index, selected_date)

        zile_simulare = st.slider("Perioadă simulare (Zile):", min_value=1, max_value=30, value=7)
        st.write(f"Perioada selectată începe la: {start_timestamp.strftime('%Y-%m-%d %H:%M')}")
        
        if st.button("Generează raport financiar", type="primary"):
            with st.spinner("Se rulează simularea..."):
                start_position = dataset.index.get_indexer([start_timestamp], method='nearest')[0]
                end_position = start_position + zile_simulare * 24
                df_test = dataset.iloc[start_position:end_position].copy()
                model = st.session_state['rl_model']
                battery_capacity = st.session_state['config']['battery_capacity']
                
                df_test['Cerere_Neta'] = df_test['Consum_kW'] - df_test['Productie_Solara_kW']
                df_test['Import_Fara_Sistem_kWh'] = df_test['Consum_kW']
                df_test['Import_Cu_Solar_kWh'] = df_test['Cerere_Neta'].clip(lower=0)
                df_test['Surplus_Solar_kWh'] = (-df_test['Cerere_Neta']).clip(lower=0)
                df_test['Cost_Fara_Sistem'] = df_test['Import_Fara_Sistem_kWh'] * df_test['Pret_RON_kWh']
                df_test['Cost_Cu_Solar'] = df_test['Import_Cu_Solar_kWh'] * df_test['Pret_RON_kWh']
                cost_fara_sistem = df_test['Cost_Fara_Sistem'].sum()
                cost_cu_solar = df_test['Cost_Cu_Solar'].sum()
                
                env_test = SmartHomeEnv(df_test, battery_capacity=battery_capacity)
                obs, _ = env_test.reset()
                
                cost_cu_baterie = 0.0
                istoric_baterie, istoric_costuri, istoric_import, istoric_surplus = [], [], [], []
                
                for i in range(len(df_test)):
                    action, _states = model.predict(obs, deterministic=True)
                    istoric_baterie.append(obs[-1])
                    baterie_veche = env_test.current_battery
                    
                    obs, reward, done, truncated, info = env_test.step(action)
                    modificare_baterie = env_test.current_battery - baterie_veche
                    
                    cerere_retea = modificare_baterie - (
                        df_test.iloc[i]['Productie_Solara_kW'] - df_test.iloc[i]['Consum_kW']
                    )
                    import_retea = max(cerere_retea, 0.0)
                    surplus_retea = max(-cerere_retea, 0.0)
                    cost_ora = import_retea * df_test.iloc[i]['Pret_RON_kWh']
                    
                    cost_cu_baterie += cost_ora
                    istoric_costuri.append(cost_ora)
                    istoric_import.append(import_retea)
                    istoric_surplus.append(surplus_retea)
                    if done:
                        break
                    
                df_test['Cost_Cu_Baterie'] = istoric_costuri
                df_test['Import_Cu_Baterie_kWh'] = istoric_import
                df_test['Surplus_Cu_Baterie_kWh'] = istoric_surplus
                df_test['Nivel_Baterie'] = istoric_baterie
                
                # Vizualizare Modernă
                economie_solar = cost_fara_sistem - cost_cu_solar
                economie_baterie = cost_cu_solar - cost_cu_baterie
                economie_totala = cost_fara_sistem - cost_cu_baterie
                procent_total = (economie_totala / cost_fara_sistem) * 100 if cost_fara_sistem > 0 else 0
                procent_baterie = (economie_baterie / cost_cu_solar) * 100 if cost_cu_solar > 0 else 0

                st.subheader("Rezumat pe înțelesul utilizatorului")
                m1, m2, m3 = st.columns(3)
                m1.metric("Factura estimată fără panouri", f"{cost_fara_sistem:.2f} RON")
                m2.metric("Factura estimată cu panouri și baterie", f"{cost_cu_baterie:.2f} RON")
                m3.metric("Economie totală estimată", f"{economie_totala:.2f} RON", f"{procent_total:.1f} %")

                d1, d2, d3 = st.columns(3)
                d1.metric("Doar panourile reduc factura cu", f"{economie_solar:.2f} RON")
                d2.metric("Bateria mai adaugă", f"{economie_baterie:.2f} RON", f"{procent_baterie:.1f} % față de solar")
                d3.metric("Surplus solar nefolosit", f"{df_test['Surplus_Cu_Baterie_kWh'].sum():.1f} kWh")

                st.info(
                    f"Interpretare: în perioada selectată, fără panouri ai plăti aproximativ "
                    f"{cost_fara_sistem:.2f} RON. Cu panouri și baterie, factura estimată scade la "
                    f"{cost_cu_baterie:.2f} RON. Diferența este economia totală. "
                    f"Dacă există surplus solar, acesta este energie produsă peste consumul casei în acea perioadă."
                )
                
                st.divider()
                st.subheader("Nivelul bateriei")
                st.area_chart(df_test['Nivel_Baterie'] / battery_capacity * 100, color="#2ecc71")
                
                st.subheader("Evoluția costurilor")
                cost_chart = df_test[['Cost_Fara_Sistem', 'Cost_Cu_Solar', 'Cost_Cu_Baterie']].rename(
                    columns={
                        'Cost_Fara_Sistem': 'Fără panouri',
                        'Cost_Cu_Solar': 'Cu panouri',
                        'Cost_Cu_Baterie': 'Cu panouri și baterie',
                    }
                )
                st.line_chart(cost_chart)

                st.subheader("Energie cumpărată din rețea")
                import_chart = df_test[[
                    'Import_Fara_Sistem_kWh',
                    'Import_Cu_Solar_kWh',
                    'Import_Cu_Baterie_kWh',
                ]].rename(
                    columns={
                        'Import_Fara_Sistem_kWh': 'Fără panouri',
                        'Import_Cu_Solar_kWh': 'Cu panouri',
                        'Import_Cu_Baterie_kWh': 'Cu panouri și baterie',
                    }
                )
                st.line_chart(import_chart)
                
                st.subheader("Export raport")
                st.write("Descarcă rezultatele orare pentru analiză detaliată.")
                csv_data = df_test.to_csv(index=True).encode('utf-8')
                st.download_button(
                    label="Descarcă raportul CSV",
                    data=csv_data,
                    file_name='raport_energie.csv',
                    mime='text/csv',
                    type="primary"
                )
    else:
        st.warning("Antrenează modelele înainte de generarea raportului.")
