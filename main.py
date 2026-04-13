"""
Script principal: Localización sísmica con Monte Carlo.
"""

import numpy as np

from core.red import RedEstaciones
from core.modelo_directo import ModeloDirecto
from core.wadati import WadatiDiagram
from core.triangulacion import Triangulacion
from core.montecarlo import MonteCarloLocalizador

from utils.geometria import distancia_superficial, geo_a_local

from visualizacion.graficas_red import graficar_estaciones, graficar_triangulacion
from visualizacion.graficas_modelo import graficar_domocronas, graficar_wadati
from visualizacion.graficas_mc import elipses_error_geo, evolucion_rms, parametros_vs_iteracion, error_vs_parametros

from config import VP_DEFAULT, VP_VS_DEFAULT


def main():
    # ==========================================
    # 1. Cargar estaciones
    # ==========================================
    red = RedEstaciones()
    red.cargar_desde_csv("data/station.csv")
    graficar_estaciones(red)

    # ==========================================
    # 2. Definir fuente real
    # ==========================================
    fuente_real = np.array([-98.310, 16.250, 20.0])  # (lon, lat, z)
    print(f"\nFuente real (lon, lat, z): {fuente_real}")

    # ==========================================
    # 3. Sistema de referencia local
    # ==========================================
    lat_ref, lon_ref = red.obtener_referencia()
    print(f"\nEstación de referencia: {lat_ref}, {lon_ref}")

    x_real, y_real = geo_a_local(lat_ref, lon_ref, fuente_real[1], fuente_real[0])
    print(f"Fuente real en sistema local (km): {x_real:.2f}, {y_real:.2f}, {fuente_real[2]}")

    # ==========================================
    # 4. Modelo directo
    # ==========================================
    modelo = ModeloDirecto(red, VP_DEFAULT, VP_VS_DEFAULT, t0=0.0)
    resultados = modelo.calcular_tiempos(fuente_real)
    graficar_domocronas(modelo, resultados)

    # ==========================================
    # 5. Diagrama de Wadati
    # ==========================================
    tp = np.array([r["tp"] for r in resultados])
    ts = np.array([r["ts"] for r in resultados])

    wadati = WadatiDiagram(tp, ts)
    m, b, r2 = graficar_wadati(wadati)

    print(f"\nWadati - Pendiente: {m:.4f}, R²: {r2:.6f}")
    print(f"Vp/Vs teórico: {VP_VS_DEFAULT}, Pendiente esperada: {VP_VS_DEFAULT - 1:.4f}")

    # ==========================================
    # 6. Triangulación (visualización)
    # ==========================================
    tri = Triangulacion(red)
    graficar_triangulacion(tri, fuente_real, resultados)

    # ==========================================
    # 7. Calcular semillas para Monte Carlo
    # ==========================================
    t0_semilla = wadati.estimar_t0()

    idx_primera = np.argmin(tp)
    est_cercana = red.estaciones[idx_primera]
    x_semilla, y_semilla = geo_a_local(lat_ref, lon_ref,
                                       est_cercana.lat, est_cercana.lon)

    print(f"\n--- SEMILLAS MONTE CARLO ---")
    print(f"T0 semilla (Wadati): {t0_semilla:.3f} s")
    print(f"Posición semilla ({est_cercana.nombre}): {x_semilla:.2f}, {y_semilla:.2f}")

    # ==========================================
    # 8. Localización Monte Carlo
    # ==========================================
    mc = MonteCarloLocalizador(red, VP_DEFAULT)

    sol_local, sol_geo, rms = mc.buscar(
        resultados,
        n_muestras=100000,
        semilla_pos=(x_semilla, y_semilla),
        semilla_t0=t0_semilla
    )

    x_est, y_est, z_est, T0_est = sol_local
    lon_est, lat_est, z_est, T0_est = sol_geo

    print(f"\nSolución Monte Carlo:")
    print(f"  Local: x={x_est:.2f}, y={y_est:.2f}, z={z_est:.2f}, t0={T0_est:.3f}")
    print(f"  Geo: lon={lon_est:.4f}, lat={lat_est:.4f}, z={z_est:.2f}")
    print(f"  RMS: {rms:.4f} s")

    # ==========================================
    # 9. Calcular errores
    # ==========================================
    error_horizontal = distancia_superficial(
        fuente_real[1], fuente_real[0], lat_est, lon_est
    )
    error_vertical = abs(fuente_real[2] - z_est)
    error_total = np.sqrt(error_horizontal**2 + error_vertical**2)

    print(f"\nErrores:")
    print(f"  Horizontal: {error_horizontal:.2f} km")
    print(f"  Vertical: {error_vertical:.2f} km")
    print(f"  Total 3D: {error_total:.2f} km")

    # ==========================================
    # 10. Visualización final
    # ==========================================
    fuente_estimada = np.array([lon_est, lat_est, z_est])

    graficar_estaciones(red, fuentes=[
        {"coord": fuente_real, "label": "Fuente real", "color": "red"},
        {"coord": fuente_estimada, "label": "Monte Carlo", "color": "blue"},
    ])

    evolucion_rms(mc)
    elipses_error_geo(mc, fuente_real)
    parametros_vs_iteracion(mc)
    error_vs_parametros(mc)

if __name__ == "__main__":
    main()
