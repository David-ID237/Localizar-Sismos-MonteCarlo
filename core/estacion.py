"""
Clase Estacion para representar una estación sísmica.
"""

import hashlib
import numpy as np


class Estacion:
    """
    Representa una estación sísmica en coordenadas geográficas.
    Se asume z = 0 (superficie) por defecto.
    """

    def __init__(self, nombre, lat, lon, prof=0.0):
        self.nombre = str(nombre)
        self.lat = float(lat)
        self.lon = float(lon)
        self.z = float(prof)
        self.color = self._color_deterministico()

    def _color_deterministico(self):
        """Genera un color único basado en el nombre y posición."""
        clave = f"{self.nombre}_{self.lat}_{self.lon}"
        hash_bytes = hashlib.md5(clave.encode()).digest()
        np.random.seed(int.from_bytes(hash_bytes[:4], "little"))
        return np.random.rand(3,)

    def __repr__(self):
        return f"Estacion({self.nombre}, lat={self.lat}, lon={self.lon})"
