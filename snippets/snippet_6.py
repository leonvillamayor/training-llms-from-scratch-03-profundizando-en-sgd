"""
Mini-lab: viendo a SGD aprender una función con PyTorch
Episodio 3 — Training LLMs from Scratch (nivel básico)

Objetivo:
    Entrenar una red diminuta (1 -> 1, sin capas ocultas) para que aprenda
    la función y = 2x + 1 a partir de datos con ruido. Compararemos DOS
    configuraciones del optimizador SGD:
        - "lr_demasiado_alto" : diverge / oscila
        - "lr_adecuado"        : converge rápido

Requisitos:
    pip install torch matplotlib  (matplotlib es opcional, solo para graficar)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn


# ---------- 1. Reproducibilidad ---------------------------------------------
def seed_everything(seed: int = 42) -> None:
    """Fija todas las semillas para que el experimento sea reproducible."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------- 2. Dataset sintético -------------------------------------------
@dataclass
class ToyDataset:
    """y = 2x + 1 + ruido gaussiano. Emula un 'problema de regresión' mínimo."""
    x: torch.Tensor
    y: torch.Tensor

    @classmethod
    def make(cls, n_samples: int = 200, noise_std: float = 0.5) -> "ToyDataset":
        x = torch.linspace(-3.0, 3.0, n_samples).unsqueeze(1)  # (N, 1)
        ruido = torch.randn(n_samples, 1) * noise_std
        y = 2.0 * x + 1.0 + ruido
        return cls(x=x, y=y)


# ---------- 3. Modelo diminuto ----------------------------------------------
class TinyRegressor(nn.Module):
    """Una neurona: y_hat = w * x + b. Ideal para VER el gradiente en acción."""
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features=1, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


# ---------- 4. Bucle de entrenamiento ---------------------------------------
def train(
    model: nn.Module,
    data: ToyDataset,
    *,
    lr: float,
    epochs: int = 60,
    log_every: int = 10,
) -> list[float]:
    """
    Entrena con SGD PURO (sin momentum) y MSE.
    Devuelve el historial de loss para inspección posterior.
    """
    # Re-inicializamos los pesos al mismo punto en cada experimento,
    # así la única variable que cambia es el learning rate.
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.zeros_(p)

    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    losses: list[float] = []
    for epoch in range(1, epochs + 1):
        # Forward
        preds = model(data.x)
        loss = criterion(preds, data.y)

        # Backward + paso de optimización
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            w = model.linear.weight.item()
            b = model.linear.bias.item()
            print(
                f"  epoch {epoch:>3d} | loss={loss.item():.4f} | "
                f"w={w:+.3f}  b={b:+.3f}  (objetivo: w≈+2.000, b≈+1.000)"
            )

    return losses


# ---------- 5. Comparativa de learning rates --------------------------------
def compare_learning_rates() -> None:
    print("=" * 70)
    print(" Mini-lab SGD: ¿qué pasa cuando elegimos mal el learning rate?")
    print("=" * 70)

    seed_everything(42)
    data = ToyDataset.make(n_samples=200, noise_std=0.5)

    # (a) Learning rate DEMASIADO ALTO -> esperamos que diverja/oscile
    print("\n[Experimento A] SGD con lr=0.5 (demasiado alto)")
    model_a = TinyRegressor()
    losses_a = train(model_a, data, lr=0.5, epochs=60)

    # (b) Learning rate ADECUADO -> esperamos convergencia suave
    print("\n[Experimento B] SGD con lr=0.05 (adecuado)")
    model_b = TinyRegressor()
    losses_b = train(model_b, data, lr=0.05, epochs=60)

    # Resumen final
    print("\n--- Resumen final ---")
    for tag, losses, m in [("lr=0.5", losses_a, model_a),
                           ("lr=0.05", losses_b, model_b)]:
        print(
            f"{tag}: loss_final={losses[-1]:.4f} | "
            f"w={m.linear.weight.item():+.3f} b={m.linear.bias.item():+.3f}"
        )

    # Graficar (opcional, no rompe el lab si no hay matplotlib)
    _try_plot(losses_a, losses_b)


def _try_plot(losses_a: list[float], losses_b: list[float]) -> None:
    """Intenta graficar; si matplotlib no está, no pasa nada."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib no disponible: omitiendo gráfico)")
        return

    plt.figure(figsize=(7, 4))
    plt.plot(losses_a, label="lr=0.5 (demasiado alto)", color="crimson")
    plt.plot(losses_b, label="lr=0.05 (adecuado)", color="seagreen")
    plt.yscale("log")
    plt.xlabel("Época")
    plt.ylabel("MSE loss (escala log)")
    plt.title("Curvas de aprendizaje: SGD puro")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("sgd_mini_lab.png", dpi=120)
    print("\nGráfico guardado en: sgd_mini_lab.png")


if __name__ == "__main__":
    compare_learning_rates()