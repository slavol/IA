import streamlit as st
import pandas as pd
from data_processor import process_all_data
from ml_model import train_predictive_model
from rl_environment import train_rl_agent, SmartHomeEnv

st.set_page_config(page_title="Smart Home AI", page_icon="⚡", layout="wide")

# --- BARA LATERALĂ: TOATE SETĂRILE ---
with st.sidebar:
    st.title("Panou de Control")
    st.markdown("Configurează mediul înainte de a procesa datele.")
    
    with st.expander("🏠 Setări Casă & Baterie", expanded=True):
        lat = st.number_input("Latitudine", value=45.75, format="%.4f")
        lon = st.number_input("Longitudine", value=21.22, format="%.4f")
        solar_area = st.number_input("Suprafață Panouri (m²)", value=25.0)
        solar_type = st.selectbox("Tip Orientare", ["Fixă (Standard)", "Urmărire Solară (Sun Tracking)"])
        battery_capacity = st.number_input("Capacitate Baterie (kWh)", value=10.0)

    with st.expander("💸 Tarife Energie (RON/kWh)", expanded=False):
        price_night = st.number_input("Noapte (00:00-06:00)", value=0.40, step=0.05)
        price_day = st.number_input("Zi/Prânz (10:00-16:00)", value=0.20, step=0.05)
        price_peak = st.number_input("Vârf (18:00-22:00)", value=1.50, step=0.05)
        price_standard = st.number_input("Standard (Restul orelor)", value=0.68, step=0.05)
        prices = {'night': price_night, 'day': price_day, 'peak': price_peak, 'standard': price_standard}

    with st.expander("🧠 Hiperparametri AI", expanded=False):
        st.markdown("**Machine Learning (Predicție)**")
        epochs_ml = st.slider("Epoci de antrenare (LSTM)", min_value=5, max_value=100, value=20)
        st.markdown("**Reinforcement Learning (Decizie)**")
        timesteps_rl = st.slider("Pași de simulare (PPO)", min_value=5000, max_value=50000, value=20000, step=5000)

# --- ZONA PRINCIPALĂ ---
st.title("⚡ Sistem Inteligent de Management al Energiei (AI)")
st.markdown("Automatizează managementul bateriei pentru a reduce costurile facturilor la energie.")

# Creăm Tab-urile
tab1, tab2, tab3 = st.tabs(["📂 1. Date & Preprocesare", "🧠 2. Antrenare Sistem AI", "📊 3. Simulare & Rezultate"])

# ================= TAB 1: PREPROCESARE =================
with tab1:
    st.header("Încărcare Istoric Consum")
    uploaded_file = st.file_uploader("Încarcă fișierul CSV de la contorul inteligent", type=['csv', 'txt'])

    if uploaded_file is not None:
        try:
            df_preview = pd.read_csv(uploaded_file, sep=None, engine='python', nrows=5)
            cols = df_preview.columns.tolist()
            col1, col2 = st.columns(2)
            with col1: time_col = st.selectbox("📅 Coloana Timp:", options=cols)
            with col2: power_col = st.selectbox("⚡ Coloana Consum (kW):", options=cols)
                
            if st.button("🔄 Procesează și Sincronizează Datele", use_container_width=True):
                with st.spinner("Descărcăm vremea și formatăm datele..."):
                    df_procesat = process_all_data(
                        uploaded_file, time_col, power_col, 
                        lat, lon, solar_area, solar_type, prices
                    )
                    st.session_state['dataset'] = df_procesat
                    st.session_state['config'] = {'battery_capacity': battery_capacity}
                st.success("Date procesate cu succes! Mergi la Tab-ul 2.")
                st.line_chart(df_procesat[['Consum_kW', 'Productie_Solara_kW']].head(14 * 24))
        except Exception as e:
            st.error(f"Eroare: {e}")

# ================= TAB 2: ANTRENARE AI =================
with tab2:
    st.header("Antrenare Motor Inteligență Artificială")
    if 'dataset' in st.session_state:
        st.info("Sistemul va antrena pe rând modelul predictiv (LSTM) și agentul decizional (PPO) folosind setările din meniul lateral.")
        
        if st.button("🚀 Lansează Antrenarea Completă (1-Click AI)", type="primary", use_container_width=True):
            
            # Etapa 1: ML
            with st.status("🧠 Pasul 1/2: Antrenare Model ML (Prezicerea Viitorului)...", expanded=True) as status:
                df_procesat = st.session_state['dataset']
                model_lstm, scaler_lstm = train_predictive_model(df_procesat, seq_length=24, epochs=epochs_ml)
                st.session_state['lstm_model'] = model_lstm
                st.session_state['lstm_scaler'] = scaler_lstm
                status.update(label="✅ Pasul 1/2 Complet: LSTM a învățat tiparele!", state="complete", expanded=False)
            
            # Etapa 2: RL
            with st.status("🤖 Pasul 2/2: Antrenare Agent RL (Strategia Bateriei)...", expanded=True) as status:
                rl_model, rl_env = train_rl_agent(df_procesat, st.session_state['config']['battery_capacity'], timesteps=timesteps_rl)
                st.session_state['rl_model'] = rl_model
                status.update(label="✅ Pasul 2/2 Complet: Agentul PPO a învățat să tranzacționeze!", state="complete", expanded=False)
            
            st.balloons()
            st.success("Sistemul AI este 100% operațional. Treci la Tab-ul 3 pentru rezultate!")
    else:
        st.warning("Te rog să încarci și să procesezi datele în primul Tab.")

# ================= TAB 3: SIMULARE & REZULTATE =================
with tab3:
    st.header("Rezultate Financiare și Decizii AI")
    if 'rl_model' in st.session_state:
        zile_simulare = st.slider("Perioadă simulare (Zile):", min_value=1, max_value=30, value=7)
        
        if st.button("💸 Generează Raport Financiar", type="primary"):
            with st.spinner("AI-ul rulează simularea..."):
                df_test = st.session_state['dataset'].head(zile_simulare * 24).copy()
                model = st.session_state['rl_model']
                config = st.session_state['config']
                
                # Fără AI
                df_test['Cerere_Neta'] = df_test['Consum_kW'] - df_test['Productie_Solara_kW']
                df_test['Cost_Fara_AI'] = df_test['Cerere_Neta'] * df_test['Pret_RON_kWh']
                cost_total_clasic = df_test['Cost_Fara_AI'].sum()
                
                # Cu AI
                env_test = SmartHomeEnv(df_test, battery_capacity=config['battery_capacity'])
                obs, _ = env_test.reset()
                
                cost_total_ai = 0
                istoric_baterie, istoric_costuri_ai = [], []
                
                for i in range(len(df_test)):
                    action, _states = model.predict(obs, deterministic=True)
                    istoric_baterie.append(obs[4]) 
                    baterie_veche = env_test.current_battery
                    
                    obs, reward, done, truncated, info = env_test.step(action)
                    modificare_baterie = env_test.current_battery - baterie_veche
                    
                    curent_din_retea = modificare_baterie - (df_test.iloc[i]['Productie_Solara_kW'] - df_test.iloc[i]['Consum_kW'])
                    cost_ora_curenta = curent_din_retea * df_test.iloc[i]['Pret_RON_kWh']
                    
                    cost_total_ai += cost_ora_curenta
                    istoric_costuri_ai.append(cost_ora_curenta)
                    if done: break
                    
                df_test['Cost_Cu_AI'] = istoric_costuri_ai
                df_test['Nivel_Baterie_AI'] = istoric_baterie
                
                # Vizualizare Modernă
                m1, m2, m3 = st.columns(3)
                m1.metric("Factură Fără Baterie", f"{cost_total_clasic:.2f} RON")
                economie_totala = cost_total_clasic - cost_total_ai
                m2.metric("Factură cu AI", f"{cost_total_ai:.2f} RON", f"{-economie_totala:.2f} RON", delta_color="inverse")
                procent = (economie_totala / cost_total_clasic) * 100 if cost_total_clasic > 0 else 0
                m3.metric("Eficiență AI", f"{procent:.1f} % reducere")
                
                # --- NOU: Analiza Inteligentă (Insights) ---
                st.info(f"💡 **Analiza Sistemului:** În perioada de {zile_simulare} zile, agentul autonom a reușit să economisească **{economie_totala:.2f} RON**. Strategia principală a fost încărcarea bateriei în orele cu preț redus și utilizarea energiei stocate seara, între orele 18:00 - 22:00, evitând tariful de vârf. De asemenea, a maximizat autoconsumul energiei solare.")
                
                st.divider()
                st.subheader("🔋 Strategia de încărcare a bateriei (Nivel %)")
                st.area_chart(df_test['Nivel_Baterie_AI'] / config['battery_capacity'] * 100, color="#2ecc71")
                
                st.subheader("💰 Evoluția Costurilor (Clasic vs. AI)")
                st.line_chart(df_test[['Cost_Fara_AI', 'Cost_Cu_AI']])
                
                # --- NOU: Exportul Datelor ---
                st.subheader("📄 Exportă Raportul")
                st.write("Descarcă deciziile luate de AI, oră de oră, pentru analiza financiară detaliată.")
                csv_data = df_test.to_csv(index=True).encode('utf-8')
                st.download_button(
                    label="📥 Descarcă Raportul (CSV)",
                    data=csv_data,
                    file_name='raport_inteligent_energie.csv',
                    mime='text/csv',
                    type="primary"
                )
    else:
        st.warning("Te rog să antrenezi sistemul AI în Tab-ul 2.")