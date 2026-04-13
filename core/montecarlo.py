"""
Localizador Monte Carlo multi-nivel.
"""

import numpy as np
from tqdm import tqdm
from utils.geometria import geo_a_local, local_a_geo


class MonteCarloLocalizador:
    """
    Localizador sísmico usando búsqueda Monte Carlo jerárquica.
    """

    def __init__(self, red, vp, seed=None):
        self.rng = np.random.default_rng(seed)
        self.red = red
        self.vp = vp
        self.lat_ref, self.lon_ref = red.obtener_referencia()

        # Precomputar coordenadas locales
        self.coords_arr = np.array([
            [*geo_a_local(self.lat_ref, self.lon_ref, est.lat, est.lon), est.z]
            for est in red.estaciones
        ])

        # Historial para diagnóstico
        self.historial_rms = []
        self.historial_modelos = []
        self.historial_t0 = []
        self.historial_error = []

    def _evaluar_punto(self, punto, tp_obs, t0s):
        """Evalúa RMS para un punto dado."""
        diff = self.coords_arr - punto
        distancias = np.sqrt(np.sum(diff ** 2, axis=1))
        tt_calc = distancias / self.vp
        tp_calc = t0s[:, np.newaxis] + tt_calc
        residuos = tp_obs - tp_calc
        rms_vals = np.sqrt(np.mean(residuos ** 2, axis=1))
        idx = np.argmin(rms_vals)
        return rms_vals[idx], t0s[idx]

    def _montecarlo_nivel(self, limites, tp_obs, n_muestras, t0_rango):
        """Ejecuta búsqueda Monte Carlo en un nivel."""
        xmin, xmax, ymin, ymax, zmin, zmax = limites

        xs = self.rng.uniform(xmin, xmax, n_muestras)
        ys = self.rng.uniform(ymin, ymax, n_muestras)
        zs = self.rng.uniform(zmin, zmax, n_muestras)
        t0s = np.linspace(t0_rango[0], t0_rango[1], 40)

        mejor_rms = np.inf
        mejor_sol = None

        for i in tqdm(range(n_muestras), desc="Monte Carlo", leave=False):
            punto = np.array([xs[i], ys[i], zs[i]])
            rms, t0 = self._evaluar_punto(punto, tp_obs, t0s)

            self.historial_modelos.append(punto)
            self.historial_t0.append(t0)
            self.historial_error.append(rms)

            if rms < mejor_rms:
                mejor_rms = rms
                mejor_sol = (xs[i], ys[i], zs[i], t0)

            self.historial_rms.append(mejor_rms)

        return mejor_sol, mejor_rms

    def buscar(self, resultados, n_muestras=100000,
               semilla_pos=None, semilla_t0=None):
        """
        Ejecuta búsqueda Monte Carlo jerárquica.

        Args:
            resultados: Lista de tiempos de arribo observados
            n_muestras: Número de muestras en nivel 1
            semilla_pos: Tupla (x, y) de posición inicial
            semilla_t0: Estimación inicial de t0

        Returns:
            (sol_local, sol_geo, rms)
        """
        tp_obs = np.array([r["tp"] for r in resultados])

        # Nivel 1: Búsqueda amplia orientada por semillas
        if semilla_pos is not None:
            x_s, y_s = semilla_pos
            limites = (x_s - 40, x_s + 40, y_s - 40, y_s + 40, 0, 40)
        else:
            limites = (-80, 20, -20, 40, 0, 40)

        t0_rango = (semilla_t0 - 0.5, semilla_t0 + 0.5) if semilla_t0 else (-1, 1)

        sol, rms = self._montecarlo_nivel(limites, tp_obs, n_muestras, t0_rango)
        x, y, z, t0 = sol

        # Nivel 2: Refinamiento
        limites = (x - 15, x + 15, y - 15, y + 15, max(0, z - 10), z + 10)
        t0_rango = (t0 - 0.2, t0 + 0.2)
        sol, rms = self._montecarlo_nivel(
            limites, tp_obs, int(n_muestras * 0.5), t0_rango
        )
        x, y, z, t0 = sol

        # Nivel 3: Afinamiento
        limites = (x - 5, x + 5, y - 5, y + 5, max(0, z - 3), z + 3)
        t0_rango = (t0 - 0.05, t0 + 0.05)
        sol, rms = self._montecarlo_nivel(
            limites, tp_obs, int(n_muestras * 0.2), t0_rango
        )

        x_est, y_est, z_est, t0_est = sol
        lat_est, lon_est = local_a_geo(self.lat_ref, self.lon_ref, x_est, y_est)

        return (
            (x_est, y_est, z_est, t0_est),
            (lon_est, lat_est, z_est, t0_est),
            rms
        )

    def limpiar_historial(self):
        """Limpia el historial para una nueva búsqueda."""
        self.historial_rms = []
        self.historial_modelos = []
        self.historial_t0 = []
        self.historial_error = []
