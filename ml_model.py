import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 1. Definim Arhitectura Rețelei Neuronale (LSTM)
class SmartHomeLSTM(nn.Module):
    def __init__(self, input_size=2, hidden_layer_size=50, output_size=2):
        super().__init__()
        self.hidden_layer_size = hidden_layer_size
        
        # Stratul LSTM care extrage tiparele din timp
        self.lstm = nn.LSTM(input_size, hidden_layer_size, batch_first=True)
        
        # Stratul liniar final care ne dă predicția concretă
        self.linear = nn.Linear(hidden_layer_size, output_size)

    def forward(self, input_seq):
        lstm_out, _ = self.lstm(input_seq)
        # Luăm doar ultima predicție din secvență
        predictions = self.linear(lstm_out[:, -1, :])
        return predictions

# 2. Funcția de pregătire a datelor (Sliding Window)
def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:(i + seq_length)]
        y = data[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# 3. Funcția principală de antrenare apelată din interfață
def train_predictive_model(df, seq_length=24, epochs=50):
    """
    Antrenează modelul LSTM pentru a prezice Consumul și Producția Solară.
    """

    # FIX PENTRU REPRODUCTIBILITATE: Forțăm PyTorch și NumPy să genereze aceleași numere "aleatoare"
    torch.manual_seed(42)
    np.random.seed(42)


    # Extragem doar coloanele pe care vrem să le prezicem
    target_columns = ['Consum_kW', 'Productie_Solara_kW']
    data = df[target_columns].values
    
    # Scalăm datele între 0 și 1 (Rețelele neuronale învață mult mai bine așa)
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)
    
    # Creăm ferestrele de timp (ex: ne uităm la ultimele 24h pentru a prezice următoarea oră)
    X, y = create_sequences(data_scaled, seq_length)
    
    # Convertim în tensori PyTorch
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    
    # Inițializăm modelul
    model = SmartHomeLSTM(input_size=2, hidden_layer_size=64, output_size=2)
    loss_function = nn.MSELoss() # Mean Squared Error
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Bucla de antrenare
    model.train()
    for i in range(epochs):
        optimizer.zero_grad()
        y_pred = model(X_tensor)
        
        single_loss = loss_function(y_pred, y_tensor)
        single_loss.backward()
        optimizer.step()
        
        # (Opțional) Aici ai putea trimite progresul către Streamlit, dar pentru simplitate printăm în consolă
        print(f'Epoca {i+1}/{epochs} - Loss: {single_loss.item():.4f}')
        
    # Returnăm modelul antrenat și scaler-ul (avem nevoie de el ca să readucem predicțiile la valorile reale în kW)
    return model, scaler
