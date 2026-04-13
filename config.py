"""
Configuraciones globales del proyecto.
"""

# Constantes físicas
R_TIERRA = 6371.0  # km

# Modelo de velocidad por defecto
VP_DEFAULT = 6.0
VP_VS_DEFAULT = 1.6321

# Monte Carlo
MC_MUESTRAS_DEFAULT = 100000
MC_NIVELES = [
    {"radio_xy": 40, "radio_z": 40, "t0_delta": 0.5, "factor": 1.0},
    {"radio_xy": 15, "radio_z": 10, "t0_delta": 0.2, "factor": 0.5},
    {"radio_xy": 5,  "radio_z": 3,  "t0_delta": 0.05, "factor": 0.2},
]

# Niveles de confianza para elipses
CONFIANZAS = [
    {"pct": 10, "scale": 0.459, "color": "#2ecc71"},
    {"pct": 20, "scale": 0.668, "color": "#f1c40f"},
    {"pct": 30, "scale": 0.845, "color": "#e67e22"},
]
