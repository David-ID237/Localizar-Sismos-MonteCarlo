"""
Clase RedEstaciones para manejar conjuntos de estaciones.
"""

import numpy as np
import pandas as pd

from core.estacion import Estacion


class RedEstaciones:
    """Colección de estaciones sísmicas."""

    def __init__(self):
        self.estaciones = []

    def cargar_desde_csv(self, ruta_csv, col_nombre="nombre",
                         col_lat="lat", col_lon="lon"):
        """Carga estaciones desde archivo CSV."""
        df = pd.read_csv(ruta_csv)
        self.estaciones = [
            Estacion(row[col_nombre], row[col_lat], row[col_lon])
            for _, row in df.iterrows()
        ]

    def agregar_estacion(self, nombre, lat, lon, prof=0.0):
        """Agrega una estación manualmente."""
        self.estaciones.append(Estacion(nombre, lat, lon, prof))

    def obtener_arrays_latlon(self):
        """Retorna arrays de latitudes y longitudes."""
        lats = np.array([e.lat for e in self.estaciones])
        lons = np.array([e.lon for e in self.estaciones])
        return lats, lons

    def obtener_referencia(self):
        """Retorna lat/lon de la primera estación como referencia."""
        if not self.estaciones:
            raise ValueError("La red no contiene estaciones.")
        return self.estaciones[0].lat, self.estaciones[0].lon

    def __len__(self):
        return len(self.estaciones)

    def __iter__(self):
        return iter(self.estaciones)
