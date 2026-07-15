import torch
import torch.nn as nn

torch.manual_seed(42)  # reproducibilidad

# 1) Datos: recta verdadera y = 2x + 1 + ruido
X = torch.linspace(-1, 1, 100).unsqueeze(1)   # (100, 1)
y = 2 * X + 1 + 0.1 * torch.randn_like(X)     # (100, 1)

# 2) Modelo: una sola neurona lineal
modelo = nn.Linear(in_features=1, out_features=1)

# 3) Pérdida y optimizador (¡SGD PURO, sin momentum!)
loss_fn = nn.MSELoss()
optimizador = torch.optim.SGD(modelo.parameters(), lr=0.02)