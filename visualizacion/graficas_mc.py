"""
Gráficas de diagnóstico Monte Carlo.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from utils.geometria import local_a_geo
from config import CONFIANZAS


def evolucion_rms(mc, ax=None):
    """Grafica evolución del RMS durante la búsqueda."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
        show = True
    else:
        show = False

    ax.plot(mc.historial_rms, label="Progreso")
    ax.axhline(y=min(mc.historial_rms), color='r', linestyle='--',
               label=f"Min RMS: {min(mc.historial_rms):.4f}")
    ax.set_xlabel("Iteración")
    ax.set_ylabel("RMS (s)")
    ax.set_title("Evolución del error RMS")
    ax.legend()
    ax.grid(True, linestyle=":")

    if show:
        plt.tight_layout()
        plt.show()


def parametros_vs_iteracion(mc, step=100, ax=None):
    """Grafica parámetros explorados vs iteración."""
    if ax is None:
        fig, axs = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
        show = True
    else:
        axs = ax
        show = False

    modelos = np.array(mc.historial_modelos)
    error = np.array(mc.historial_error)

    idx = np.arange(0, len(modelos), step)
    m_sub = modelos[idx]
    e_sub = error[idx]

    best_idx = np.argmin(error)
    best_model = modelos[best_idx]
    best_err = error[best_idx]

    labels = ["X (km)", "Y (km)", "Z (km)", "Error RMS (s)"]
    data = [m_sub[:, 0], m_sub[:, 1], m_sub[:, 2], e_sub]
    best_vals = [best_model[0], best_model[1], best_model[2], best_err]

    for i in range(4):
        axs[i].scatter(idx, data[i], color='gray', alpha=0.5, s=2)
        axs[i].scatter(best_idx, best_vals[i], color='red', marker='*',
                       s=100, zorder=5, label="Solución")
        axs[i].set_ylabel(labels[i])
        axs[i].grid(True, linestyle=":")

    axs[3].set_xlabel("Iteración")
    axs[0].set_title("Parámetros explorados vs Iteración")

    if show:
        plt.tight_layout()
        plt.show()


def error_vs_parametros(mc, n_viz=5000, ax=None):
    """Grafica distribución del error respecto a parámetros."""
    if ax is None:
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        show = True
    else:
        axs = ax
        show = False

    modelos = np.array(mc.historial_modelos)
    error = np.array(mc.historial_error)

    n_viz = min(n_viz, len(error))
    indices = np.random.choice(len(error), n_viz, replace=False)
    best_idx = np.argmin(error)

    names = ["X (km)", "Y (km)", "Profundidad (km)"]

    for i in range(3):
        axs[i].scatter(modelos[indices, i], error[indices], s=2, alpha=0.3)
        axs[i].scatter(modelos[best_idx, i], error[best_idx], color='red',
                       marker='*', s=150, edgecolors='black')
        axs[i].set_xlabel(names[i])
        axs[i].set_ylabel("RMS (s)")
        axs[i].grid(True, linestyle=":")

    plt.suptitle("Distribución del Error respecto a los Parámetros")

    if show:
        plt.tight_layout()
        plt.show()


def elipses_error_geo(mc, fuente_real):
    """
    Genera áreas de confianza elípticas en coordenadas absolutas.
    Layout 2x2.
    """
    modelos = np.array(mc.historial_modelos)
    error = np.array(mc.historial_error)

    p_limit = np.percentile(error, 5)
    buenos = modelos[error < p_limit]

    best_idx = np.argmin(error)
    sol_local = modelos[best_idx]

    lon_real, lat_real, z_real = fuente_real
    lat_sol, lon_sol = local_a_geo(mc.lat_ref, mc.lon_ref,
                                   sol_local[0], sol_local[1])
    z_sol = sol_local[2]

    fig, axs = plt.subplots(2, 2, figsize=(12, 12))
    ax_ll = axs[0, 0]
    ax_zlat = axs[0, 1]
    ax_lonz = axs[1, 0]
    axs[1, 1].axis('off')

    proyecciones = [
        (0, 1, "Longitud", "Latitud", "Mapa Epicentral", ax_ll, "lon-lat"),
        (2, 1, "Profundidad (km)", "Latitud", "Perfil Z-Lat", ax_zlat, "z-lat"),
        (0, 2, "Longitud", "Profundidad (km)", "Perfil Lon-Z", ax_lonz, "lon-z"),
    ]

    for (d1, d2, lab1, lab2, title, ax, tipo) in proyecciones:
        x_local = buenos[:, d1]
        y_local = buenos[:, d2]

        cov = np.cov(x_local, y_local)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        theta = np.arctan2(*vecs[:, 0][::-1])

        for conf in reversed(CONFIANZAS):
            t = np.linspace(0, 2 * np.pi, 100)
            width = np.sqrt(vals[0]) * conf["scale"] * 4.9
            height = np.sqrt(vals[1]) * conf["scale"] * 4.9

            ex = (width * np.cos(t) * np.cos(theta) -
                  height * np.sin(t) * np.sin(theta) + sol_local[d1])
            ey = (width * np.cos(t) * np.sin(theta) +
                  height * np.sin(t) * np.cos(theta) + sol_local[d2])

            geo_x, geo_y = [], []
            for px, py in zip(ex, ey):
                if tipo == "lon-lat":
                    lt, ln = local_a_geo(mc.lat_ref, mc.lon_ref, px, py)
                    geo_x.append(ln)
                    geo_y.append(lt)
                elif tipo == "z-lat":
                    lt, ln = local_a_geo(mc.lat_ref, mc.lon_ref, sol_local[0], py)
                    geo_x.append(px)
                    geo_y.append(lt)
                elif tipo == "lon-z":
                    lt, ln = local_a_geo(mc.lat_ref, mc.lon_ref, px, sol_local[1])
                    geo_x.append(ln)
                    geo_y.append(py)

            poly = Polygon(np.column_stack([geo_x, geo_y]),
                          facecolor=conf["color"], alpha=0.3,
                          label=f'Confianza {conf["pct"]}%')
            ax.add_patch(poly)
            ax.plot(geo_x, geo_y, color=conf["color"], lw=1.5, ls='--')

        # Puntos de solución
        _graficar_puntos_solucion(ax, tipo, lon_sol, lat_sol, z_sol,
                                  lon_real, lat_real, z_real)

        ax.set_xlabel(lab1)
        ax.set_ylabel(lab2)
        ax.set_title(title)
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.ticklabel_format(useOffset=False, style='plain')

    handles, labels = ax_ll.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.95, 0.95))
    plt.tight_layout()
    plt.show()


def _graficar_puntos_solucion(ax, tipo, lon_sol, lat_sol, z_sol,
                               lon_real, lat_real, z_real):
    """Helper para graficar puntos de solución estimada y real."""
    if tipo == "lon-lat":
        ax.scatter(lon_sol, lat_sol, color='red', marker='*', s=250,
                   edgecolors='white', zorder=12, label="Estimado")
        ax.scatter(lon_real, lat_real, color='black', marker='*', s=200,
                   edgecolors='white', zorder=11, label="Real")
        ax.set_xlim(lon_sol - 0.1, lon_sol + 0.1)
        ax.set_ylim(lat_sol - 0.1, lat_sol + 0.1)

    elif tipo == "z-lat":
        ax.scatter(z_sol, lat_sol, color='red', marker='*', s=250,
                   edgecolors='white', zorder=12)
        ax.scatter(z_real, lat_real, color='black', marker='*', s=200,
                   edgecolors='white', zorder=11)
        ax.set_xlim(z_sol - 10, z_sol + 10)
        ax.set_ylim(lat_sol - 0.1, lat_sol + 0.1)

    elif tipo == "lon-z":
        ax.scatter(lon_sol, z_sol, color='red', marker='*', s=250,
                   edgecolors='white', zorder=12)
        ax.scatter(lon_real, z_real, color='black', marker='*', s=200,
                   edgecolors='white', zorder=11)
        ax.set_xlim(lon_sol - 0.1, lon_sol + 0.1)
        ax.set_ylim(z_sol - 10, z_sol + 10)
        ax.invert_yaxis()
