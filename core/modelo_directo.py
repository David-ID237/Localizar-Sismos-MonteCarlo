"""
Modelo directo para cálculo de tiempos de arribo.
"""

import numpy as np
from utils.geometria import geo_a_local


class ModeloDirecto:
    """
    Modelo directo en medio homogéneo usando sistema local tangente (km).

    Geometría:
        d_i = sqrt((x_s-x_i)^2 + (y_s-y_i)^2 + z_s^2)
        tP = d_i / Vp + t0
        tS = d_i / Vs + t0
    """

    def __init__(self, red, vp, vp_vs, t0=0.0):
        self.red = red
        self.vp = float(vp)
        self.vs = float(vp) / float(vp_vs)
        self.vp_vs = float(vp_vs)
        self.t0 = float(t0)

        self.lat_ref, self.lon_ref = red.obtener_referencia()
        self._precomputar_coordenadas()

    def _precomputar_coordenadas(self):
        """Calcula coordenadas locales de todas las estaciones."""
        self.coords_estaciones = np.array([
            geo_a_local(self.lat_ref, self.lon_ref, est.lat, est.lon)
            for est in self.red.estaciones
        ])

    def calcular_tiempos(self, fuente):
        """
        Calcula tiempos de arribo para una fuente.

        Args:
            fuente: np.array([lon, lat, profundidad])

        Returns:
            Lista de diccionarios con nombre, distancia, tp, ts
        """
        lon_src, lat_src, z_src = fuente
        xs, ys = geo_a_local(self.lat_ref, self.lon_ref, lat_src, lon_src)

        resultados = []
        for est, (xi, yi) in zip(self.red.estaciones, self.coords_estaciones):
            d = np.sqrt((xs - xi) ** 2 + (ys - yi) ** 2 + z_src ** 2)
            resultados.append({
                "nombre": est.nombre,
                "distancia": d,
                "tp": d / self.vp + self.t0,
                "ts": d / self.vs + self.t0,
            })

        return resultados

    def agregar_ruido(self, resultados, sigma_p=0.0, sigma_s=0.0):
        """
        Agrega ruido gaussiano a los tiempos de arribo.

        Args:
            resultados: Lista de resultados del modelo directo
            sigma_p: Desviación estándar del ruido en tp (segundos)
            sigma_s: Desviación estándar del ruido en ts (segundos)
        """
        for r in resultados:
            r["tp"] += np.random.normal(0, sigma_p)
            r["ts"] += np.random.normal(0, sigma_s)
        return resultados
