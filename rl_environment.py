import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

class SmartHomeEnv(gym.Env):
    """
    Mediu personalizat pentru Reinforcement Learning care simulează o casă smart.
    """
    def __init__(self, df, battery_capacity=10.0):
        super(SmartHomeEnv, self).__init__()
        
        self.df = df
        self.battery_capacity = battery_capacity
        self.max_steps = len(df) 
        self.current_step = 0
        
        # Starea inițială a bateriei (începem cu ea pe jumătate plină)
        self.current_battery = battery_capacity / 2.0
        
        # --- ACȚIUNEA (Action Space) ---
        # Valoare continuă între -1 (Descărcare maximă) și 1 (Încărcare maximă)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        # --- STAREA (Observation Space) ---
        # Agentul vede 5 lucruri: [Ora, Consum, Producție Solară, Preț_Curent, Nivel_Baterie]
        # Folosim limite largi pentru a acoperi orice valoare din realitate
        # --- STAREA (Observation Space) ---
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -1.0, 0.0], dtype=np.float32), 
            high=np.array([24.0, 100.0, 100.0, 10.0, self.battery_capacity], dtype=np.float32), 
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        """Se apelează la începutul fiecărui episod de antrenament."""
        super().reset(seed=seed)
        self.current_step = 0
        self.current_battery = self.battery_capacity / 2.0
        return self._get_observation(), {}

    def _get_observation(self):
        # Protejăm împotriva indexului în afara limitelor (la finalul simulării)
        idx = self.current_step if self.current_step < len(self.df) else len(self.df) - 1
        
        row = self.df.iloc[idx]
        obs = np.array([
            row['Ora'],
            row['Consum_kW'],
            row['Productie_Solara_kW'],
            row['Pret_RON_kWh'],
            self.current_battery
        ], dtype=np.float32)
        return obs

    def step(self, action):
        """Logica principală: ce se întâmplă când agentul ia o decizie."""
        row = self.df.iloc[self.current_step]
        consum = row['Consum_kW']
        productie_solara = row['Productie_Solara_kW']
        pret = row['Pret_RON_kWh']
        
        # 1. Calculăm balanța energetică a casei (dacă e negativă, avem nevoie de curent)
        net_energy = productie_solara - consum
        
        # 2. Aplicăm acțiunea agentului asupra bateriei
        # Puterea maximă a invertorului este, să zicem, de 5 kW pe oră
        max_power = 5.0 
        battery_action = action[0] * max_power
        
        # Actualizăm nivelul bateriei asigurându-ne că nu scade sub 0 și nu trece de capacitatea maximă
        old_battery = self.current_battery
        self.current_battery += battery_action
        self.current_battery = np.clip(self.current_battery, 0, self.battery_capacity)
        
        # Energia reală mutată în/din baterie
        actual_battery_change = self.current_battery - old_battery
        
        # 3. Calculăm cât curent tragem din Rețeaua Națională (Grid)
        # Dacă grid_demand e pozitiv, CUMPĂRĂM curent. Dacă e negativ, VINDEM.
        grid_demand = actual_battery_change - net_energy
        
        # 4. Funcția de Recompensă (Reward)
        # Factura plătește energia cumpărată din rețea. Surplusul/exportul nu este tratat ca venit aici,
        # ca să evităm strategii nerealiste în care agentul descarcă bateria doar ca să "vândă" la preț de import.
        cost = max(grid_demand, 0.0) * pret
        reward = -cost
        
        # Penalizare ușoară dacă încearcă acțiuni imposibile (ex: să descarce o baterie goală), 
        # pentru a-l învăța limitele fizice mai repede.
        if (battery_action > 0 and self.current_battery == self.battery_capacity) or \
           (battery_action < 0 and self.current_battery == 0):
            reward -= 0.5

        # Trecem la ora următoare
        self.current_step += 1
        done = self.current_step >= self.max_steps
        truncated = False

        
        return self._get_observation(), reward, done, truncated, {}


def train_rl_agent(df, battery_capacity, timesteps=10000):
    """Inițializează mediul și antrenează agentul PPO."""
    env = SmartHomeEnv(df, battery_capacity=battery_capacity)
    
    # Folosim PPO (Proximal Policy Optimization) - un algoritm de top de la OpenAI
    model = PPO("MlpPolicy", env, verbose=0, learning_rate=0.0005)
    
    # Antrenăm modelul
    model.learn(total_timesteps=timesteps)
    
    return model, env
