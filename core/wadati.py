"""
Diagrama de Wadati para estimación de Vp/Vs y t0.
"""

import numpy as np


class WadatiDiagram:
    """
    Diagrama de Wadati: (tS - tP) vs tP

    En medio homogéneo sin ruido: R² = 1
    Pendiente m = Vp/Vs - 1
    Intercepto con eje X = t0
    """

    def __init__(self, tp, ts):
        self.tp = np.asarray(tp)
        self.ts = np.asarray(ts)
        self.delta_t = self.ts - self.tp

    def ajustar_recta(self):
        """
        Ajuste lineal por mínimos cuadrados.

        Returns:
            (pendiente, intercepto, R²)
        """
        A = np.vstack([self.tp, np.ones(len(self.tp))]).T
        m, b = np.linalg.lstsq(A, self.delta_t, rcond=None)[0]

        y_pred = m * self.tp + b
        ss_res = np.sum((self.delta_t - y_pred) ** 2)
        ss_tot = np.sum((self.delta_t - np.mean(self.delta_t)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0

        return m, b, r2

    def estimar_t0(self):
        """Estima t0 desde el diagrama de Wadati."""
        m, b, _ = self.ajustar_recta()
        return -b / m if m != 0 else 0.0

    def estimar_vp_vs(self):
        """Estima Vp/Vs desde la pendiente."""
        m, _, _ = self.ajustar_recta()
        return m + 1
