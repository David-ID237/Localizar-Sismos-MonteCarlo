"""
Experimento 4: Impacto de errores en el modelo de velocidad.

Cuatro modos de variación:
  "vp"    : varía Vp, Vs se recalcula manteniendo Vp/Vs real
  "vs"    : varía sólo Vs cambiando la razón Vp/Vs (Vp fija)
  "ambos" : varía Vp y Vs por el mismo factor (Vp/Vs se conserva)
  "vp_vs" : varía sólo la razón Vp/Vs (Vp fija)

En todos los casos los datos sintéticos se generan con los valores
*reales* y la localización se hace con los valores *erróneos*,
simulando el efecto de usar un modelo incorrecto.
"""

import numpy as np
from core.modelo_directo import ModeloDirecto
from core.montecarlo import MonteCarloLocalizador
from utils.geometria import distancia_superficial


# Factores de variación: 1.0 = valor real, 0.9 = -10 %, 1.1 = +10 %, etc.
VARIACIONES_DEFAULT = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]


def experimento_velocidad(red, fuente_real,
                          vp_real, vp_vs_real,
                          variaciones=None,
                          tipo="vp",
                          n_mc=50000):
    """
    Evalúa el impacto de errores en el modelo de velocidad.

    Args:
        red          : RedEstaciones
        fuente_real  : array [lon, lat, z]
        vp_real      : Vp verdadero [km/s]
        vp_vs_real   : razón Vp/Vs verdadera
        variaciones  : lista de factores multiplicativos.
                       Default: de 0.80 a 1.20 en pasos de 0.05
        tipo         : "vp" | "vs" | "ambos" | "vp_vs"
        n_mc         : muestras Monte Carlo por localización

    Returns:
        dict con claves:
            "variacion"    : factor aplicado
            "vp_usado"     : Vp usado en la localización
            "vp_vs_usado"  : Vp/Vs usado en la localización
            "error_h"      : error horizontal [km]
            "error_v"      : error vertical   [km]
            "error_total"  : error 3D         [km]
            "rms"          : RMS residual      [s]
    """
    if variaciones is None:
        variaciones = VARIACIONES_DEFAULT

    # Observaciones sintéticas con el modelo REAL
    modelo_real = ModeloDirecto(red, vp_real, vp_vs_real)
    obs = modelo_real.calcular_tiempos(fuente_real)

    salida = {
        "variacion":   [],
        "vp_usado":    [],
        "vp_vs_usado": [],
        "error_h":     [],
        "error_v":     [],
        "error_total": [],
        "rms":         [],
    }

    for var in variaciones:
        if tipo == "vp":
            # Vp cambia, Vp/Vs se mantiene → Vs cambia proporcionalmente
            vp_test    = vp_real * var
            vp_vs_test = vp_vs_real

        elif tipo == "vs":
            # Vs cambia → equivalente a variar la razón Vp/Vs con Vp fija
            # Si Vs_test = Vs_real * var, entonces
            # Vp/Vs_test = Vp_real / (Vs_real * var) = (Vp/Vs)_real / var
            vp_test    = vp_real
            vp_vs_test = vp_vs_real / var

        elif tipo == "ambos":
            # Vp y Vs cambian por el mismo factor → Vp/Vs se conserva
            vp_test    = vp_real * var
            vp_vs_test = vp_vs_real

        elif tipo == "vp_vs":
            # Solo varía la razón Vp/Vs, Vp permanece fija
            vp_test    = vp_real
            vp_vs_test = vp_vs_real * var

        else:
            raise ValueError(
                f"Tipo '{tipo}' no reconocido. "
                "Use 'vp', 'vs', 'ambos' o 'vp_vs'."
            )

        mc = MonteCarloLocalizador(red, vp_test)
        _, sol_geo, rms = mc.buscar(obs, n_muestras=n_mc)
        lon_est, lat_est, z_est, _ = sol_geo

        err_h = distancia_superficial(
            fuente_real[1], fuente_real[0], lat_est, lon_est
        )
        err_v = abs(fuente_real[2] - z_est)

        salida["variacion"].append(var)
        salida["vp_usado"].append(vp_test)
        salida["vp_vs_usado"].append(vp_vs_test)
        salida["error_h"].append(err_h)
        salida["error_v"].append(err_v)
        salida["error_total"].append(np.sqrt(err_h**2 + err_v**2))
        salida["rms"].append(rms)

    return salida
