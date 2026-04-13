"""
Módulo de experimentos para análisis de fuentes de error en localización sísmica.
"""

from .ruido import experimento_ruido
from .geometria_red import (
    generar_estaciones_circulo,
    generar_estaciones_linea,
    generar_estaciones_cruz,
    generar_estaciones_malla,
    generar_estaciones_aleatorias,
    generar_estaciones_con_profundidad,
)
from .num_estaciones import experimento_num_estaciones
from .velocidad import experimento_velocidad
