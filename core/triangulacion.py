"""
Visualización de triangulación (auxiliar geométrica).
"""

import numpy as np
from utils.geometria import geo_a_local, local_a_geo


class Triangulacion:
    """
    Triangulación coherente en sistema local (km).
    Principalmente para visualización geométrica.
    """

    def __init__(self, red):
        self.red = red
        if len(red) == 0:
            raise ValueError("La red no contiene estaciones.")

        self.lat_ref, self.lon_ref = red.obtener_referencia()

    def proyectar_a_local(self, lat, lon):
        """Proyecta coordenadas geográficas a sistema local."""
        return geo_a_local(self.lat_ref, self.lon_ref, lat, lon)

    def convertir_a_geograficas(self, x, y, z):
        """Convierte solución local (km) a (lon, lat, z)."""
        lat, lon = local_a_geo(self.lat_ref, self.lon_ref, x, y)
        return np.array([lon, lat, z])

    def calcular_radios(self, resultados, z_src):
        """Calcula radios horizontales para cada estación."""
        radios = []
        for res in resultados:
            r_3d = res["distancia"]
            r_horizontal = np.sqrt(max(r_3d ** 2 - z_src ** 2, 0))
            radios.append(r_horizontal)
        return radios
