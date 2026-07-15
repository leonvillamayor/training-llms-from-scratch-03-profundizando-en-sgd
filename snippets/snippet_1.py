"""
Episodio 3 — Profundizando en SGD
Demuestra: Gradiente Descendente (Batch), Mini-Batch SGD y SGD puro.
Analogía: un estudiante aprendiendo a sumar; ajustamos sus parámetros
(weight, bias) midiendo el "error" (loss) tras cada predicción.

Requiere: numpy>=1.26, matplotlib>=3.8
Ejecutar: python sgd_intuicion.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


# ---------- 1. "Datos": pares (a, b) -> a + b, con ruido como en la vida real ----------
rng = np.random.default_rng(seed=42)
N = 1_000
a = rng.uniform(-5, 5, size=N)
b = rng.uniform(-5, 5, size=N)
noise = rng.normal(0, 0.3, size=N)          # un poco de ruido: la realidad nunca es perfecta
y = a + b + noise                           # target: la suma "real" con errores de medición

X = np.column_stack([a, b]).astype(np.float64)   # features: [a, b]
y = y.astype(np.float64)


# ---------- 2. Modelo y función de pérdida (MSE) ----------
def predict(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Nuestro 'estudiante': una combinación lineal y = X @ w + b."""
    return X @ w + b


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error: una forma común de medir el 'error'."""
    return float(np.mean((y_true - y_pred) ** 2))


def gradients(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray):
    """Gradientes exactos de MSE respecto a w y b."""
    n = X.shape[0]
    error = y_pred - y_true
    dw = (2.0 / n) * (X.T @ error)          # vector de tamaño 2
    db = float((2.0 / n) * error.sum())
    return dw, db


# ---------- 3. Tres "ritmos" de aprendizaje ----------
def fit(
    X: np.ndarray,
    y: np.ndarray,
    *,
    batch_size: int,            # si es 1 -> SGD puro; si es N -> GD (batch); si no -> mini-batch
    lr: float = 0.05,
    epochs: int = 30,
):
    w = np.zeros(X.shape[1])                # empezamos "sin saber nada"
    b = 0.0
    losses: list[float] = []

    for _ in range(epochs):
        perm = rng.permutation(X.shape[0])  # barajamos cada epoch: orden estocástico
        for start in range(0, X.shape[0], batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X[idx], y[idx]

            y_pred = predict(xb, w, b)
            dw, db = gradients(xb, yb, y_pred)

            # El "ajuste" de los parámetros: el corazón del descenso por gradiente
            w -= lr * dw
            b -= lr * db

        # Pérdida al final de cada epoch (sobre todo el dataset) para comparar de forma justa
        losses.append(mse(y, predict(X, w, b)))

    return w, b, losses


# ---------- 4. Comparamos las tres modalidades ----------
configs = {
    "Batch GD (batch_size=N)": fit(X, y, batch_size=N, lr=0.1, epochs=80),
    "Mini-batch SGD (size=32)": fit(X, y, batch_size=32, lr=0.1, epochs=80),
    "SGD puro (batch_size=1)":  fit(X, y, batch_size=1,  lr=0.01, epochs=80),
}
final_weights = {name: (w, b) for name, (_, w, b, _) in {k: (*v[:2], v[2]) for k, v in configs.items()}.items()}

# ---------- 5. Curvas de pérdida: la "evidencia" ----------
plt.figure(figsize=(8, 5))
for name, (_, _, losses) in configs.items():
    plt.plot(losses, label=name)
plt.xlabel("Epoch")
plt.ylabel("MSE (loss sobre todo el dataset)")
plt.title("¿Por qué 'estocástico'? Ritmos de descenso por gradiente")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ---------- 6. Verificación rápida: el 'estudiante' aprendió a sumar ----------
w_gd, b_gd, _ = configs["Batch GD (batch_size=N)"]
print(f"Pesos finales (Batch GD): w ≈ {w_gd.round(3)}, b ≈ {b_gd.round(3)}")
print("Esperado: w ≈ [1, 1], b ≈ 0   ->  el modelo ha aprendido a sumar")