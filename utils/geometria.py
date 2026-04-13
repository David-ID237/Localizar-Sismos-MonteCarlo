"""
Funciones geométricas y de conversión de coordenadas.
"""

import numpy as np
from geopy.distance import geodesic

R_TIERRA = 6371.0


def distancia_superficial(lat1, lon1, lat2, lon2):
    """Distancia geodésica sobre la superficie terrestre (km)."""
    return geodesic((lat1, lon1), (lat2, lon2)).km


def distancia_hipocentral(lat_est, lon_est, lat_src, lon_src, profundidad):
    """Distancia 3D entre estación superficial y fuente."""
    d_horizontal = distancia_superficial(lat_est, lon_est, lat_src, lon_src)
    return np.sqrt(d_horizontal ** 2 + profundidad ** 2)


def geo_a_local(lat_ref, lon_ref, lat, lon):
    """
    Convierte coordenadas geográficas a sistema local (km).
    x -> Este-Oeste, y -> Norte-Sur
    """
    p_ref = (lat_ref, lon_ref)

    # Norte-Sur
    y = geodesic(p_ref, (lat, lon_ref)).km
    if lat < lat_ref:
        y *= -1

    # Este-Oeste
    x = geodesic(p_ref, (lat_ref, lon)).km
    if lon < lon_ref:
        x *= -1

    return x, y


def local_a_geo(lat_ref, lon_ref, x, y):
    """Convierte coordenadas locales (km) a geográficas."""
    # Norte-Sur
    bearing = 0 if y >= 0 else 180
    punto = geodesic(kilometers=abs(y)).destination((lat_ref, lon_ref), bearing)

    # Este-Oeste
    bearing = 90 if x >= 0 else 270
    punto = geodesic(kilometers=abs(x)).destination(
        (punto.latitude, punto.longitude), bearing
    )

    return punto.latitude, punto.longitude


def distancia_3d(x1, y1, z1, x2, y2, z2):
    """Distancia euclidiana 3D."""
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)
