"""
Gráficas del modelo directo y Wadati.
"""

import numpy as np
import matplotlib.pyplot as plt


def graficar_domocronas(modelo, resultados, ax=None):
    """Grafica tiempo vs distancia para ondas P y S."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
        show = True
    else:
        show = False

    distancias = np.array([r["distancia"] for r in resultados])
    tp = np.array([r["tp"] for r in resultados])
    ts = np.array([r["ts"] for r in resultados])

    ax.scatter(distancias, tp, marker="o", s=80, label="Onda P")
    ax.scatter(distancias, ts, marker="s", s=80, label="Onda S")

    d_linea = np.linspace(0, np.max(distancias) * 1.1, 100)
    ax.plot(d_linea, d_linea / modelo.vp + modelo.t0, label=f"Vp={modelo.vp}")
    ax.plot(d_linea, d_linea / modelo.vs + modelo.t0, label=f"Vs={modelo.vs:.2f}")

    ax.set_xlabel("Distancia hipocentral (km)")
    ax.set_ylabel("Tiempo de arribo (s)")
    ax.set_title("Domocronas (medio homogéneo)")
    ax.grid(True, linestyle=":")
    ax.legend()

    if show:
        plt.tight_layout()
        plt.show()


def graficar_wadati(wadati, ax=None):
    """Grafica diagrama de Wadati."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
        show = True
    else:
        show = False

    m, b, r2 = wadati.ajustar_recta()

    ax.scatter(wadati.tp, wadati.delta_t, s=80)

    x_line = np.linspace(0, np.max(wadati.tp) * 1.1, 100)
    ax.plot(x_line, m * x_line + b)

    ax.set_xlabel("tP (s)")
    ax.set_ylabel("tS - tP (s)")
    ax.set_title("Diagrama de Wadati")
    ax.grid(True, linestyle=":")

    texto = f"Pendiente = {m:.4f}\nIntercepto = {b:.4e}\nR² = {r2:.6f}"
    ax.text(0.05 * np.max(wadati.tp), 0.8 * np.max(wadati.delta_t), texto)

    if show:
        plt.tight_layout()
        plt.show()

    return m, b, r2
