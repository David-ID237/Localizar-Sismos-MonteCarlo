"""
Experimento 3: Impacto del número de estaciones en la localización.

Prueba: 3, 10, 100 y 1000 estaciones distribuidas aleatoriamente.
Para cada N se hacen n_repeticiones con distintas semillas para
obtener estadísticas robustas.
"""

import numpy as np
from core.modelo_directo import ModeloDirecto
from core.montecarlo import MonteCarloLocalizador
from utils.geometria import distancia_superficial
from .geometria_red import generar_estaciones_aleatorias


NUMS_DEFAULT = [3, 10, 100, 1000]


def experimento_num_estaciones(fuente_real, centro_lat, centro_lon,
                                radio_km, vp, vp_vs,
                                nums_estaciones=None,
                                n_repeticiones=5,
                                n_mc=50000):
    """
    Evalúa el impacto del número de estaciones en la localización.

    Para cada N, genera n_repeticiones redes distintas (distinta semilla)
    y promedia los errores.

    Args:
        fuente_real      : array [lon, lat, z]
        centro_lat/lon   : centro geográfico de la red
        radio_km         : radio de distribución aleatoria
        vp, vp_vs        : parámetros del modelo
        nums_estaciones  : lista de enteros, default [3, 10, 100, 1000]
        n_repeticiones   : redes distintas por valor de N
        n_mc             : muestras Monte Carlo por localización

    Returns:
        dict con claves:
            "n_estaciones"  : lista de N probados
            "errores_total" : lista de (media, std) del error 3D [km]
            "rms"           : lista de (media, std) del RMS      [s]
    """
    if nums_estaciones is None:
        nums_estaciones = NUMS_DEFAULT

    salida = {
        "n_estaciones":  [],
        "errores_h":     [],
        "errores_v":     [],
        "errores_total": [],
        "rms":           [],
    }

    for n in nums_estaciones:
        errores_h, errores_v, errores_t, rms_vals = [], [], [], []

        for rep in range(n_repeticiones):
            red = generar_estaciones_aleatorias(
                centro_lat, centro_lon, radio_km, n, seed=rep
            )

            modelo = ModeloDirecto(red, vp, vp_vs)
            obs = modelo.calcular_tiempos(fuente_real)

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

        salida["n_estaciones"].append(n)
        salida["errores_h"].append((np.mean(errores_h),     np.std(errores_h)))
        salida["errores_v"].append((np.mean(errores_v),     np.std(errores_v)))
        salida["errores_total"].append((np.mean(errores_t), np.std(errores_t)))
        salida["rms"].append((np.mean(rms_vals),            np.std(rms_vals)))

    return salida
