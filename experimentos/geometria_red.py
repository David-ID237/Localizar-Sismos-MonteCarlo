"""
Generadores de geometrías de red de estaciones.
"""

import numpy as np
from core.red import RedEstaciones
from utils.geometria import local_a_geo


def generar_estaciones_circulo(centro_lat, centro_lon, radio_km, n_estaciones):
    """Genera estaciones distribuidas uniformemente en un círculo."""
    red = RedEstaciones()
    angulos = np.linspace(0, 2 * np.pi, n_estaciones, endpoint=False)

    for i, ang in enumerate(angulos):
        x = radio_km * np.cos(ang)
        y = radio_km * np.sin(ang)
        lat, lon = local_a_geo(centro_lat, centro_lon, x, y)
        red.agregar_estacion(f"C{i:02d}", lat, lon)

    return red


def generar_estaciones_linea(centro_lat, centro_lon, longitud_km,
                              n_estaciones, azimut=0):
    """Genera estaciones distribuidas sobre una línea."""
    red = RedEstaciones()
    posiciones = np.linspace(-longitud_km / 2, longitud_km / 2, n_estaciones)

    az_rad = np.radians(azimut)
    for i, d in enumerate(posiciones):
        x = d * np.sin(az_rad)
        y = d * np.cos(az_rad)
        lat, lon = local_a_geo(centro_lat, centro_lon, x, y)
        red.agregar_estacion(f"L{i:02d}", lat, lon)

    return red


def generar_estaciones_cruz(centro_lat, centro_lon, brazo_km, n_por_brazo):
    """
    Genera estaciones en forma de cruz (brazo horizontal + brazo vertical).
    El centro no se duplica.
    """
    red = RedEstaciones()
    posiciones = np.linspace(-brazo_km, brazo_km, n_por_brazo)

    # Brazo horizontal (eje X)
    for i, x in enumerate(posiciones):
        lat, lon = local_a_geo(centro_lat, centro_lon, x, 0)
        red.agregar_estacion(f"H{i:02d}", lat, lon)

    # Brazo vertical (eje Y), evitar duplicar el centro
    for i, y in enumerate(posiciones):
        if abs(y) < 1e-6:
            continue
        lat, lon = local_a_geo(centro_lat, centro_lon, 0, y)
        red.agregar_estacion(f"V{i:02d}", lat, lon)

    return red


def generar_estaciones_malla(centro_lat, centro_lon, lado_km, n_lado):
    """Genera estaciones distribuidas en malla regular cuadrada."""
    red = RedEstaciones()
    pos = np.linspace(-lado_km / 2, lado_km / 2, n_lado)

    for i, x in enumerate(pos):
        for j, y in enumerate(pos):
            lat, lon = local_a_geo(centro_lat, centro_lon, x, y)
            red.agregar_estacion(f"M{i:02d}{j:02d}", lat, lon)

    return red


def generar_estaciones_aleatorias(centro_lat, centro_lon, radio_km,
                                   n_estaciones, seed=None):
    """
    Genera estaciones en posiciones aleatorias dentro de un disco.
    Usa distribución uniforme en área (no en radio).
    """
    rng = np.random.default_rng(seed)
    red = RedEstaciones()

    for i in range(n_estaciones):
        r = radio_km * np.sqrt(rng.random())
        theta = rng.uniform(0, 2 * np.pi)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        lat, lon = local_a_geo(centro_lat, centro_lon, x, y)
        red.agregar_estacion(f"R{i:02d}", lat, lon)

    return red


def generar_estaciones_con_profundidad(centro_lat, centro_lon, radio_km,
                                        n_superficie, n_profundidad,
                                        prof_encima_km, prof_debajo_km,
                                        z_sismo_km, seed=None):
    """
    Genera estaciones en superficie + estaciones en profundidad
    tanto por encima como por debajo del sismo.

    Args:
        centro_lat, centro_lon : centro geográfico
        radio_km               : radio del círculo superficial
        n_superficie           : estaciones en superficie
        n_profundidad          : estaciones en profundidad (total, mitad arriba / mitad abajo)
        prof_encima_km         : profundidad de las estaciones por encima del sismo
        prof_debajo_km         : profundidad de las estaciones por debajo del sismo
        z_sismo_km             : profundidad del sismo (para referencia)
        seed                   : semilla aleatoria
    """
    rng = np.random.default_rng(seed)
    red = generar_estaciones_circulo(centro_lat, centro_lon, radio_km, n_superficie)

    n_arriba = n_profundidad // 2
    n_abajo  = n_profundidad - n_arriba

    # Estaciones por encima del sismo
    for i in range(n_arriba):
        r = radio_km * 0.5 * np.sqrt(rng.random())
        theta = rng.uniform(0, 2 * np.pi)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        lat, lon = local_a_geo(centro_lat, centro_lon, x, y)
        red.agregar_estacion(f"DA{i:02d}", lat, lon, prof=prof_encima_km)

    # Estaciones por debajo del sismo
    for i in range(n_abajo):
        r = radio_km * 0.5 * np.sqrt(rng.random())
        theta = rng.uniform(0, 2 * np.pi)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        lat, lon = local_a_geo(centro_lat, centro_lon, x, y)
        red.agregar_estacion(f"DB{i:02d}", lat, lon, prof=prof_debajo_km)

    return red
