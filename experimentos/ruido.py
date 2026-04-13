"""
Experimento 1: Ruido gaussiano en tiempos de arribo Tp y Ts.

Modela dos fuentes de error de lectura:
  a) Lector descuidado   -> sigma pequeño (0.02 – 0.05 s)
  b) Sismograma ruidoso  -> sigma grande  (0.1 – 0.5 s)
"""

import numpy as np
from core.modelo_directo import ModeloDirecto
from core.montecarlo import MonteCarloLocalizador
from utils.geometria import distancia_superficial


# Niveles de sigma recomendados (segundos)
# 0.0  = sin ruido (caso base)
# 0.02 = lector cuidadoso
# 0.05 = lector normal
# 0.10 = lector descuidado
# 0.20 = sismograma algo ruidoso
# 0.50 = sismograma muy ruidoso
SIGMAS_DEFAULT = [0.0, 0.02, 0.05, 0.10, 0.20, 0.50]


def experimento_ruido(red, fuente_real, vp, vp_vs,
                      sigmas_p=None, sigmas_s=None,
                      n_repeticiones=10, n_mc=50000):
    """
    Evalúa el impacto del ruido gaussiano en la localización.

    Para cada nivel de sigma se repite la localización n_repeticiones veces
    (cada vez con una realización distinta del ruido) y se devuelven
    media y desviación estándar del error.

    Args:
        red            : RedEstaciones
        fuente_real    : array [lon, lat, z]
        vp, vp_vs      : parámetros del modelo de velocidad
        sigmas_p       : lista de sigma para Tp (s). Default: SIGMAS_DEFAULT
        sigmas_s       : lista de sigma para Ts (s). Default: igual a sigmas_p
        n_repeticiones : realizaciones por nivel de ruido
        n_mc           : muestras Monte Carlo por localización

    Returns:
        dict con claves:
            "sigmas"        : lista de sigmas usados
            "errores_h"     : lista de (media, std) del error horizontal [km]
            "errores_v"     : lista de (media, std) del error vertical   [km]
            "errores_total" : lista de (media, std) del error 3D         [km]
            "rms"           : lista de (media, std) del RMS residual     [s]
    """
    if sigmas_p is None:
        sigmas_p = SIGMAS_DEFAULT
    if sigmas_s is None:
        sigmas_s = sigmas_p

    modelo = ModeloDirecto(red, vp, vp_vs)
    resultados_base = modelo.calcular_tiempos(fuente_real)

    salida = {
        "sigmas":        [],
        "errores_h":     [],
        "errores_v":     [],
        "errores_total": [],
        "rms":           [],
    }

    for sigma_p, sigma_s in zip(sigmas_p, sigmas_s):
        errores_h, errores_v, errores_t, rms_vals = [], [], [], []

        for _ in range(n_repeticiones):
            obs = modelo.agregar_ruido(
                [r.copy() for r in resultados_base],
                sigma_p=sigma_p,
                sigma_s=sigma_s,
            )

            mc = MonteCarloLocalizador(red, vp)
            _, sol_geo, rms = mc.buscar(obs, n_muestras=n_mc)
            lon_est, lat_est, z_est, _ = sol_geo

            err_h = distancia_superficial(
                fuente_real[1], fuente_real[0], lat_est, lon_est
            )
            err_v = abs(fuente_real[2] - z_est)

            errores_h.append(err_h)
            errores_v.append(err_v)
            errores_t.append(np.sqrt(err_h**2 + err_v**2))
            rms_vals.append(rms)

        salida["sigmas"].append(sigma_p)
        salida["errores_h"].append((np.mean(errores_h),     np.std(errores_h)))
        salida["errores_v"].append((np.mean(errores_v),     np.std(errores_v)))
        salida["errores_total"].append((np.mean(errores_t), np.std(errores_t)))
        salida["rms"].append((np.mean(rms_vals),            np.std(rms_vals)))

    return salida
