"""
run_experimentos.py
===================
Orquestador de todos los experimentos de fuentes de error.

Estructura de resultados generada:
    resultados/
    ├── resultados_experimentos.csv      <- tabla global con TODOS los runs
    ├── exp1_ruido/
    │   └── *.png
    ├── exp2_geometria/
    │   ├── fuente_dentro_*/
    │   ├── fuente_fuera/
    │   ├── profundidad/
    │   └── *.png
    ├── exp3_n_estaciones/
    │   └── *.png
    └── exp4_velocidad/
        ├── vp/
        ├── vs/
        ├── ambos/
        └── vp_vs/

Uso:
    python run_experimentos.py                # corre todos
    python run_experimentos.py --exp 1        # solo experimento 1
    python run_experimentos.py --exp 2 3      # experimentos 2 y 3
"""

import os
import csv
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")   # sin GUI, para guardar figuras
import matplotlib.pyplot as plt

from core.red import RedEstaciones
from core.modelo_directo import ModeloDirecto
from core.wadati import WadatiDiagram
from core.triangulacion import Triangulacion
from core.montecarlo import MonteCarloLocalizador
from utils.geometria import distancia_superficial, local_a_geo, geo_a_local

from visualizacion.graficas_red import graficar_estaciones, graficar_triangulacion
from visualizacion.graficas_modelo import graficar_domocronas, graficar_wadati
from visualizacion.graficas_mc import (
    elipses_error_geo, evolucion_rms,
    parametros_vs_iteracion, error_vs_parametros,
)

from experimentos.ruido import experimento_ruido, SIGMAS_DEFAULT
from experimentos.geometria_red import (
    generar_estaciones_circulo,
    generar_estaciones_linea,
    generar_estaciones_cruz,
    generar_estaciones_malla,
    generar_estaciones_aleatorias,
    generar_estaciones_con_profundidad,
)
from experimentos.num_estaciones import experimento_num_estaciones, NUMS_DEFAULT
from experimentos.velocidad import experimento_velocidad, VARIACIONES_DEFAULT

# ──────────────────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL
# ──────────────────────────────────────────────────────────

VP_REAL    = 6.0     # km/s
VP_VS_REAL = 1.73    # Vp/Vs (≈ √3, modelo SEISAN típico)

# Posición de referencia (centro de la red)
LAT0 =  16.30
LON0 = -98.20

# Fuente dentro del arreglo: ±10 km del centro, z = 10 km
FUENTE_DENTRO = np.array([LON0 + 0.05, LAT0 + 0.04, 10.0])

# Fuente fuera del arreglo: ~80 km del centro, z = 15 km
FUENTE_FUERA  = np.array([LON0 + 0.80, LAT0 + 0.60, 15.0])

BASE_DIR = "resultados"
CSV_FILE = os.path.join(BASE_DIR, "resultados_experimentos.csv")

# ──────────────────────────────────────────────────────────
# UTILIDADES
# ──────────────────────────────────────────────────────────

_csv_inicializado = False

def _guardar_csv(fila: dict):
    """Añade una fila al CSV global (crea cabecera si no existe)."""
    global _csv_inicializado
    os.makedirs(BASE_DIR, exist_ok=True)
    existe = os.path.exists(CSV_FILE)

    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fila.keys())
        if not existe and not _csv_inicializado:
            writer.writeheader()
            _csv_inicializado = True
        writer.writerow(fila)


def _carpeta(subcarpeta: str) -> str:
    path = os.path.join(BASE_DIR, subcarpeta)
    os.makedirs(path, exist_ok=True)
    return path


def _guardar_fig(nombre: str, carpeta: str):
    path = os.path.join(carpeta, nombre)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"    [fig] {path}")


def _localizar_y_graficar(red, fuente_real, vp, vp_vs, carpeta, n_mc=50000):
    """
    Replica completa del pipeline de main.py para un experimento.
    Genera y guarda todas las gráficas diagnóstico en `carpeta`.

    Gráficas producidas:
        red.png              — estaciones con fuente real
        domocronas.png       — Tp y Ts vs distancia
        wadati.png           — diagrama de Wadati + ajuste lineal
        triangulacion.png    — círculos de triangulación
        evolucion_rms.png    — convergencia del RMS durante MC
        parametros_mc.png    — X, Y, Z, RMS vs iteración
        error_params.png     — dispersión RMS vs cada parámetro
        elipses.png          — elipses de confianza (layout 2×2)
        resultado_final.png  — red + fuente real + solución MC

    Returns:
        (lon_e, lat_e, z_e, err_h, err_v, err_total, rms)
    """
    # ── 1. Red inicial ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    graficar_estaciones(red, fuentes=[
        {"coord": fuente_real, "label": "Fuente real", "color": "red"}
    ], ax=ax)
    xmin, xmax = ax.get_xlim()
    ancho_x = abs(xmax - xmin)
    if ancho_x < 0.2:
        centro_x = np.mean([e.lon for e in red.estaciones])
        ax.set_xlim(centro_x - 1, centro_x + 1)
    _guardar_fig("red.png", carpeta)

    # ── 2. Modelo directo ───────────────────────────────────
    modelo = ModeloDirecto(red, vp, vp_vs, t0=0.0)
    obs    = modelo.calcular_tiempos(fuente_real)

    fig, ax = plt.subplots(figsize=(8, 6))
    graficar_domocronas(modelo, obs, ax=ax)
    _guardar_fig("domocronas.png", carpeta)

    # ── 3. Wadati ───────────────────────────────────────────
    tp = np.array([r["tp"] for r in obs])
    ts = np.array([r["ts"] for r in obs])

    wadati = WadatiDiagram(tp, ts)
    fig, ax = plt.subplots(figsize=(7, 6))
    m, b, r2 = graficar_wadati(wadati, ax=ax)
    _guardar_fig("wadati.png", carpeta)

    # ── 4. Triangulación ────────────────────────────────────
    tri = Triangulacion(red)
    fig, ax = plt.subplots(figsize=(7, 7))
    graficar_triangulacion(tri, fuente_real, obs, ax=ax)
    _guardar_fig("triangulacion.png", carpeta)

    # ── 5. Semillas para Monte Carlo (igual que main) ───────
    t0_semilla = wadati.estimar_t0()

    lat_ref, lon_ref = red.obtener_referencia()
    idx_primera  = np.argmin(tp)
    est_cercana  = red.estaciones[idx_primera]
    x_s, y_s = geo_a_local(lat_ref, lon_ref, est_cercana.lat, est_cercana.lon)

    # ── 6. Monte Carlo ──────────────────────────────────────
    mc = MonteCarloLocalizador(red, vp)
    sol_local, sol_geo, rms = mc.buscar(
        obs,
        n_muestras=n_mc,
        semilla_pos=(x_s, y_s),
        semilla_t0=t0_semilla,
    )
    lon_e, lat_e, z_e, _ = sol_geo

    # ── 7. Gráficas de diagnóstico MC ───────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    evolucion_rms(mc, ax=ax)
    _guardar_fig("evolucion_rms.png", carpeta)

    fig, axs = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    parametros_vs_iteracion(mc, ax=axs)
    _guardar_fig("parametros_mc.png", carpeta)

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    error_vs_parametros(mc, ax=axs)
    _guardar_fig("error_params.png", carpeta)

    # elipses_error_geo usa plt.show() internamente (crea su propia figura 2×2)
    # — se intercepta guardando antes del show
    import unittest.mock as _mock
    with _mock.patch("matplotlib.pyplot.show", lambda: None):
        elipses_error_geo(mc, fuente_real)
    _guardar_fig("elipses.png", carpeta)

    # ── 8. Resultado final ──────────────────────────────────
    fuente_est = np.array([lon_e, lat_e, z_e])
    fig, ax = plt.subplots(figsize=(8, 6))
    graficar_estaciones(red, fuentes=[
        {"coord": fuente_real,  "label": "Fuente real", "color": "red"},
        {"coord": fuente_est,   "label": "Monte Carlo", "color": "blue"},
    ], ax=ax)
    if 'linea' in carpeta.lower():
        centro_x = red.estaciones[0].lon
        ax.set_xlim(centro_x - 1, centro_x + 1)
    _guardar_fig("resultado_final.png", carpeta)

    # ── 9. Errores y Registro Detallado para Reporte ────────
    err_h = distancia_superficial(fuente_real[1], fuente_real[0], lat_e, lon_e)
    err_v = abs(fuente_real[2] - z_e)

    # Extraer posiciones de estaciones de forma segura
    estaciones_list = []
    for i, e in enumerate(red.estaciones):
        # Intentamos buscar el nombre, si no, usamos el índice
        nombre = getattr(e, 'id', getattr(e, 'name', getattr(e, 'nombre', f"Est_{i}")))
        estaciones_list.append(f"{nombre}({e.lat:.4f},{e.lon:.4f})")

    info_red = " | ".join(estaciones_list)

    registro_detallado = {
        "Carpeta": carpeta,
        "Fuente_Real_Lon": fuente_real[0],
        "Fuente_Real_Lat": fuente_real[1],
        "Fuente_Real_Z": fuente_real[2],
        "Est_Lon": f"{lon_e:.5f}",
        "Est_Lat": f"{lat_e:.5f}",
        "Est_Z": f"{z_e:.2f}",
        "Error_H_km": f"{err_h:.3f}",
        "Error_V_km": f"{err_v:.3f}",
        "RMS": f"{rms:.4f}",
        "Vp": vp,
        "Vp_Vs": vp_vs,
        "Detalle_Red": info_red
    }

    # Guardar en un archivo específico de "Datos Crudos"
    csv_reporte = os.path.join(BASE_DIR, "datos_maestros_reporte.csv")
    existe = os.path.exists(csv_reporte)
    with open(csv_reporte, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=registro_detallado.keys())
        if not existe: writer.writeheader()
        writer.writerow(registro_detallado)

    return lon_e, lat_e, z_e, err_h, err_v, np.sqrt(err_h ** 2 + err_v ** 2), rms
# ──────────────────────────────────────────────────────────
# EXPERIMENTO 1 — RUIDO
# ──────────────────────────────────────────────────────────

def correr_exp1():
    print("\n" + "="*60)
    print("EXP 1: Ruido gaussiano en Tp y Ts")
    print("="*60)

    carpeta = _carpeta("exp1_ruido")

    # Red base: estaciones reales
    red = RedEstaciones()
    red.cargar_desde_csv("data/station.csv")

    sigmas = SIGMAS_DEFAULT          # [0.0, 0.02, 0.05, 0.10, 0.20, 0.50]
    sigmas_s = [s * 1.73 for s in sigmas]   # Ts más ruidoso que Tp (≈ √3)

    res = experimento_ruido(
        red, FUENTE_DENTRO, VP_REAL, VP_VS_REAL,
        sigmas_p=sigmas,
        sigmas_s=sigmas_s,
        n_repeticiones=10,
        n_mc=50000,
    )

    # ── Gráfica error vs sigma ──────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    titulos   = ["Error horizontal [km]", "Error vertical [km]", "Error total 3D [km]"]
    claves    = ["errores_h", "errores_v", "errores_total"]

    for ax, clave, titulo in zip(axes, claves, titulos):
        medias = [m for m, _ in res[clave]]
        stds   = [s for _, s in res[clave]]
        ax.errorbar(res["sigmas"], medias, yerr=stds,
                    marker="o", capsize=4, linewidth=1.5)
        ax.set_xlabel("σ Tp [s]")
        ax.set_ylabel(titulo)
        ax.set_title(titulo)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Exp 1 — Efecto del ruido en la lectura de llegadas")
    fig.tight_layout()
    _guardar_fig("error_vs_ruido.png", carpeta)

    # ── Gráfica RMS vs sigma ────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    medias_rms = [m for m, _ in res["rms"]]
    stds_rms   = [s for _, s in res["rms"]]
    ax.errorbar(res["sigmas"], medias_rms, yerr=stds_rms,
                marker="s", color="C1", capsize=4, linewidth=1.5)
    ax.set_xlabel("σ Tp [s]")
    ax.set_ylabel("RMS residual [s]")
    ax.set_title("Exp 1 — RMS vs nivel de ruido")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _guardar_fig("rms_vs_ruido.png", carpeta)

    # ── CSV ─────────────────────────────────────────────────
    for i, sigma in enumerate(res["sigmas"]):
        _guardar_csv({
            "experimento":  "1_ruido",
            "subtipo":      f"sigma_{sigma:.2f}",
            "sigma_tp":     sigma,
            "sigma_ts":     sigmas_s[i],
            "n_estaciones": len(red.estaciones),
            "fuente_lon":   FUENTE_DENTRO[0],
            "fuente_lat":   FUENTE_DENTRO[1],
            "fuente_z":     FUENTE_DENTRO[2],
            "vp":           VP_REAL,
            "vp_vs":        VP_VS_REAL,
            "error_h_mean": res["errores_h"][i][0],
            "error_h_std":  res["errores_h"][i][1],
            "error_v_mean": res["errores_v"][i][0],
            "error_v_std":  res["errores_v"][i][1],
            "error_t_mean": res["errores_total"][i][0],
            "error_t_std":  res["errores_total"][i][1],
            "rms_mean":     res["rms"][i][0],
            "rms_std":      res["rms"][i][1],
        })

    # ── Gráficas diagnóstico por nivel de sigma ──────────────
    # Se corre el pipeline completo una vez por cada sigma
    # (usando una única realización del ruido para el diagnóstico)
    modelo_base = ModeloDirecto(red, VP_REAL, VP_VS_REAL)
    obs_base    = modelo_base.calcular_tiempos(FUENTE_DENTRO)

    for sigma_p, sigma_s in zip(sigmas, sigmas_s):
        nombre_sigma = f"sigma_{sigma_p:.2f}".replace(".", "_")
        sub = _carpeta(os.path.join("exp1_ruido", nombre_sigma))
        print(f"  → diagnóstico σ={sigma_p:.2f} s")

        obs_ruidoso = modelo_base.agregar_ruido(
            [r.copy() for r in obs_base],
            sigma_p=sigma_p,
            sigma_s=sigma_s,
        )
        _localizar_y_graficar(
            red, FUENTE_DENTRO, VP_REAL, VP_VS_REAL, sub,
            n_mc=50000,
        )

    print(f"  Resultados guardados en: {carpeta}")


# ──────────────────────────────────────────────────────────
# EXPERIMENTO 2 — GEOMETRÍA DE LA RED
# ──────────────────────────────────────────────────────────

def correr_exp2():
    print("\n" + "="*60)
    print("EXP 2: Distribución espacial de estaciones")
    print("="*60)

    carpeta_base = _carpeta("exp2_geometria")
    N      = 10        # estaciones por configuración
    RADIO  = 50.0      # km, radio del arreglo
    BRAZO  = 50.0      # km, brazo de la cruz y línea
    LADO   = 80.0      # km, lado de la malla

    # ── Configuraciones a probar ────────────────────────────
    # Cada entrada: (nombre, generador, fuente, descripción)
    configs = []

    # A) Fuente dentro, estaciones alrededor (círculo)
    red_circulo_d = generar_estaciones_circulo(LAT0, LON0, RADIO, N)
    configs.append(("fuente_dentro_circulo", red_circulo_d, FUENTE_DENTRO,
                    "Fuente dentro — círculo"))

    # B) Fuente fuera, estaciones en círculo
    configs.append(("fuente_fuera_circulo", red_circulo_d, FUENTE_FUERA,
                    "Fuente fuera — círculo"))

    # C) Estaciones aleatorias
    red_random = generar_estaciones_aleatorias(LAT0, LON0, RADIO, N, seed=42)
    configs.append(("fuente_dentro_random", red_random, FUENTE_DENTRO,
                    "Fuente dentro — aleatoria"))

    # D) Malla regular
    red_malla = generar_estaciones_malla(LAT0, LON0, LADO, n_lado=3)  # 3x3 = 9 ≈ 10
    configs.append(("fuente_dentro_malla", red_malla, FUENTE_DENTRO,
                    "Fuente dentro — malla regular"))

    # E) Línea
    red_linea = generar_estaciones_linea(LAT0, LON0, 2 * BRAZO, N)
    configs.append(("fuente_dentro_linea", red_linea, FUENTE_DENTRO,
                    "Fuente dentro — línea"))
    configs.append(("fuente_fuera_linea", red_linea, FUENTE_FUERA,
                    "Fuente fuera — línea"))

    # F) Cruz
    red_cruz = generar_estaciones_cruz(LAT0, LON0, BRAZO, n_por_brazo=5)
    configs.append(("fuente_dentro_cruz", red_cruz, FUENTE_DENTRO,
                    "Fuente dentro — cruz"))
    configs.append(("fuente_fuera_cruz", red_cruz, FUENTE_FUERA,
                    "Fuente fuera — cruz"))

    # G) Estaciones en profundidad (arriba y abajo del sismo)
    red_prof = generar_estaciones_con_profundidad(
        LAT0, LON0,
        radio_km=RADIO,
        n_superficie=6,
        n_profundidad=4,          # 2 arriba + 2 abajo
        prof_encima_km=5.0,       # 5 km de prof (encima del sismo en z=10)
        prof_debajo_km=18.0,      # 18 km de prof (debajo del sismo en z=10 o 15)
        z_sismo_km=FUENTE_DENTRO[2],
        seed=7,
    )
    configs.append(("profundidad", red_prof, FUENTE_DENTRO,
                    "Estaciones en profundidad"))

    # ── Ejecutar ────────────────────────────────────────────
    for nombre, red, fuente, desc in configs:
        sub = _carpeta(os.path.join("exp2_geometria", nombre))
        print(f"  → {desc}")

        lon_e, lat_e, z_e, err_h, err_v, err_t, rms = _localizar_y_graficar(
            red, fuente, VP_REAL, VP_VS_REAL, sub
        )

        _guardar_csv({
            "experimento":  "2_geometria",
            "subtipo":      nombre,
            "sigma_tp":     0.0,
            "sigma_ts":     0.0,
            "n_estaciones": len(red.estaciones),
            "fuente_lon":   fuente[0],
            "fuente_lat":   fuente[1],
            "fuente_z":     fuente[2],
            "vp":           VP_REAL,
            "vp_vs":        VP_VS_REAL,
            "error_h_mean": err_h,
            "error_h_std":  0.0,
            "error_v_mean": err_v,
            "error_v_std":  0.0,
            "error_t_mean": err_t,
            "error_t_std":  0.0,
            "rms_mean":     rms,
            "rms_std":      0.0,
        })

    # ── Gráfica resumen ──────────────────────────────────────
    _grafica_resumen_geometria(carpeta_base)
    print(f"  Resultados guardados en: {carpeta_base}")


def _grafica_resumen_geometria(carpeta):
    """Lee el CSV y grafica comparación de error entre geometrías."""
    import csv as _csv
    if not os.path.exists(CSV_FILE):
        return

    nombres, errores_h, errores_v = [], [], []
    with open(CSV_FILE) as f:
        for fila in _csv.DictReader(f):
            if fila["experimento"] == "2_geometria":
                nombres.append(fila["subtipo"].replace("fuente_", "").replace("_", " "))
                errores_h.append(float(fila["error_h_mean"]))
                errores_v.append(float(fila["error_v_mean"]))

    if not nombres:
        return

    x = np.arange(len(nombres))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 0.2, errores_h, 0.4, label="Error H [km]", color="C0")
    ax.bar(x + 0.2, errores_v, 0.4, label="Error V [km]", color="C1")
    ax.set_xticks(x)
    ax.set_xticklabels(nombres, fontsize=6, rotation=45, ha="right",
                       rotation_mode="anchor", va="top")
    ax.set_ylabel("Error [km]")
    ax.set_title("Exp 2 — Comparación de geometrías de red")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _guardar_fig("resumen_geometrias.png", carpeta)


# ──────────────────────────────────────────────────────────
# EXPERIMENTO 3 — NÚMERO DE ESTACIONES
# ──────────────────────────────────────────────────────────

def correr_exp3():
    print("\n" + "="*60)
    print("EXP 3: Número de estaciones")
    print("="*60)

    carpeta = _carpeta("exp3_n_estaciones")

    res = experimento_num_estaciones(
        FUENTE_DENTRO, LAT0, LON0,
        radio_km=50.0,
        vp=VP_REAL,
        vp_vs=VP_VS_REAL,
        nums_estaciones=NUMS_DEFAULT,   # [3, 10, 100, 1000]
        n_repeticiones=5,
        n_mc=50000,
    )

    # ── Gráfica ─────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, clave, ylabel in zip(
        axes,
        ["errores_total", "rms"],
        ["Error total 3D [km]", "RMS residual [s]"]
    ):
        medias = [m for m, _ in res[clave]]
        stds   = [s for _, s in res[clave]]
        ax.errorbar(res["n_estaciones"], medias, yerr=stds,
                    marker="o", capsize=4, linewidth=1.5)
        ax.set_xscale("log")
        ax.set_xlabel("Número de estaciones")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, which="both", alpha=0.3)

    fig.suptitle("Exp 3 — Efecto del número de estaciones")
    fig.tight_layout()
    _guardar_fig("error_vs_n_estaciones.png", carpeta)

    # ── CSV ─────────────────────────────────────────────────
    for i, n in enumerate(res["n_estaciones"]):
        _guardar_csv({
            "experimento":  "3_n_estaciones",
            "subtipo":      f"n_{n}",
            "sigma_tp":     0.0,
            "sigma_ts":     0.0,
            "n_estaciones": n,
            "fuente_lon":   FUENTE_DENTRO[0],
            "fuente_lat":   FUENTE_DENTRO[1],
            "fuente_z":     FUENTE_DENTRO[2],
            "vp":           VP_REAL,
            "vp_vs":        VP_VS_REAL,
            "error_h_mean": res["errores_h"][i][0],
            "error_h_std":  res["errores_h"][i][1],
            "error_v_mean": res["errores_v"][i][0],
            "error_v_std":  res["errores_v"][i][1],
            "error_t_mean": res["errores_total"][i][0],
            "error_t_std":  res["errores_total"][i][1],
            "rms_mean":     res["rms"][i][0],
            "rms_std":      res["rms"][i][1],
        })

    # ── Gráficas diagnóstico por N ───────────────────────────
    # Una localización representativa (seed=0) por cada N
    for n in NUMS_DEFAULT:
        sub = _carpeta(os.path.join("exp3_n_estaciones", f"n_{n}"))
        print(f"  → diagnóstico N={n} estaciones")
        red_n = generar_estaciones_aleatorias(LAT0, LON0, 50.0, n, seed=0)
        _localizar_y_graficar(red_n, FUENTE_DENTRO, VP_REAL, VP_VS_REAL, sub)

    print(f"  Resultados guardados en: {carpeta}")


# ──────────────────────────────────────────────────────────
# EXPERIMENTO 4 — MODELO DE VELOCIDAD
# ──────────────────────────────────────────────────────────

def correr_exp4():
    print("\n" + "="*60)
    print("EXP 4: Variaciones en el modelo de velocidad")
    print("="*60)

    carpeta_base = _carpeta("exp4_velocidad")

    # Red base: estaciones reales
    red = RedEstaciones()
    red.cargar_desde_csv("data/station.csv")

    tipos = ["vp", "vs", "ambos", "vp_vs"]
    etiquetas = {
        "vp":    "Solo Vp varía",
        "vs":    "Solo Vs varía (vía Vp/Vs)",
        "ambos": "Vp y Vs varían juntos",
        "vp_vs": "Solo razón Vp/Vs varía",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes_flat = axes.flatten()

    for ax, tipo in zip(axes_flat, tipos):
        print(f"  → {etiquetas[tipo]}")
        sub = _carpeta(os.path.join("exp4_velocidad", tipo))

        res = experimento_velocidad(
            red, FUENTE_DENTRO,
            vp_real=VP_REAL,
            vp_vs_real=VP_VS_REAL,
            variaciones=VARIACIONES_DEFAULT,
            tipo=tipo,
            n_mc=50000,
        )

        # Gráfica individual
        fig_i, ax_i = plt.subplots(figsize=(7, 4))
        ax_i.plot(res["variacion"], res["error_total"],
                  marker="o", linewidth=1.5, label="Error total 3D")
        ax_i.plot(res["variacion"], res["error_h"],
                  marker="s", linestyle="--", linewidth=1, label="Error H")
        ax_i.plot(res["variacion"], res["error_v"],
                  marker="^", linestyle=":", linewidth=1, label="Error V")
        ax_i.axvline(1.0, color="gray", linestyle="--", alpha=0.6, label="Valor real")
        ax_i.set_xlabel("Factor de variación")
        ax_i.set_ylabel("Error [km]")
        ax_i.set_title(etiquetas[tipo])
        ax_i.legend(fontsize=8)
        ax_i.grid(True, alpha=0.3)
        fig_i.tight_layout()
        _guardar_fig("error_vs_variacion.png", sub)

        # Añadir al panel resumen
        ax.plot(res["variacion"], res["error_total"],
                marker="o", linewidth=1.5)
        ax.axvline(1.0, color="gray", linestyle="--", alpha=0.6)
        ax.set_title(etiquetas[tipo], fontsize=10)
        ax.set_xlabel("Factor")
        ax.set_ylabel("Error total [km]")
        ax.grid(True, alpha=0.3)

        # CSV
        for i, var in enumerate(res["variacion"]):
            _guardar_csv({
                "experimento":  "4_velocidad",
                "subtipo":      tipo,
                "sigma_tp":     0.0,
                "sigma_ts":     0.0,
                "n_estaciones": len(red.estaciones),
                "fuente_lon":   FUENTE_DENTRO[0],
                "fuente_lat":   FUENTE_DENTRO[1],
                "fuente_z":     FUENTE_DENTRO[2],
                "vp":           res["vp_usado"][i],
                "vp_vs":        res["vp_vs_usado"][i],
                "error_h_mean": res["error_h"][i],
                "error_h_std":  0.0,
                "error_v_mean": res["error_v"][i],
                "error_v_std":  0.0,
                "error_t_mean": res["error_total"][i],
                "error_t_std":  0.0,
                "rms_mean":     res["rms"][i],
                "rms_std":      0.0,
            })

        # Diagnóstico: modelo exacto (factor=1.0) y más desviado (factor máximo)
        for factor, etiq in [(1.0, "modelo_real"), (VARIACIONES_DEFAULT[-1], "modelo_desviado")]:
            sub_diag = _carpeta(os.path.join("exp4_velocidad", tipo, etiq))
            print(f"      diagnóstico {tipo} factor={factor}")
            if tipo == "vp":
                vp_diag, vp_vs_diag = VP_REAL * factor, VP_VS_REAL
            elif tipo == "vs":
                vp_diag, vp_vs_diag = VP_REAL, VP_VS_REAL / factor
            elif tipo == "ambos":
                vp_diag, vp_vs_diag = VP_REAL * factor, VP_VS_REAL
            else:  # vp_vs
                vp_diag, vp_vs_diag = VP_REAL, VP_VS_REAL * factor
            _localizar_y_graficar(red, FUENTE_DENTRO, vp_diag, vp_vs_diag, sub_diag)

    fig.suptitle("Exp 4 — Efecto del modelo de velocidad")
    fig.tight_layout()
    _guardar_fig("resumen_velocidad.png", carpeta_base)
    print(f"  Resultados guardados en: {carpeta_base}")


# ──────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────

EXPERIMENTOS = {
    #1: correr_exp1,
    #2: correr_exp2,
    #3: correr_exp3,
    4: correr_exp4,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ejecuta experimentos de fuentes de error en localización sísmica."
    )
    parser.add_argument(
        "--exp", nargs="*", type=int, default=None,
        help="Números de experimento a correr (1-4). Sin argumento: corre todos.",
    )
    # parse_known_args ignora argumentos desconocidos (ej. los que inyecta
    # PyCharm/PyDev al correr desde el IDE: --mode=client --host=... --port=...)
    args, _ = parser.parse_known_args()

    os.makedirs(BASE_DIR, exist_ok=True)

    seleccion = args.exp if args.exp else [1, 2, 3, 4]

    print(f"\nExperimentos seleccionados: {seleccion}")
    print(f"CSV global: {CSV_FILE}\n")

    for n in seleccion:
        if n in EXPERIMENTOS:
            EXPERIMENTOS[n]()
        else:
            print(f"[WARN] Experimento {n} no existe (válidos: 1-4)")

    print("\n✓ Todos los experimentos completados.")
    print(f"  Resultados en: {os.path.abspath(BASE_DIR)}/")
    print(f"  CSV global:    {os.path.abspath(CSV_FILE)}")

    import pandas as pd
    import seaborn as sns


    def generar_analisis_correlacion():
        if not os.path.exists(CSV_FILE): return

        df = pd.read_csv(CSV_FILE)

        # 1. Tabla de Correlación: ¿Qué variable "empuja" más el error?
        # Filtramos solo columnas numéricas relevantes
        cols = ['n_estaciones', 'sigma_tp', 'error_h_mean', 'error_v_mean', 'rms_mean']
        corr = df[cols].corr()

        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
        plt.title("Correlación: Factores vs Error de Localización")
        _guardar_fig("matriz_correlacion.png", BASE_DIR)

        # 2. Gráfica de Evolución: Error H vs Error V
        # Esto muestra si cuando falla uno, falla el otro (relación lineal)
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='error_h_mean', y='error_v_mean', hue='experimento', alpha=0.7)
        plt.xscale('log');
        plt.yscale('log')
        plt.title("Evolución del Error: Horizontal vs Vertical")
        plt.grid(True, which="both", ls="--", alpha=0.5)
        _guardar_fig("evolucion_errores_comparados.png", BASE_DIR)
        print(f"  Resultados guardados en: {BASE_DIR}")


    generar_analisis_correlacion()