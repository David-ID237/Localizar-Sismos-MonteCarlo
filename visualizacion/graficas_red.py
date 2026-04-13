"""
Gráficas relacionadas con la red de estaciones.
"""

import matplotlib.pyplot as plt


def graficar_estaciones(red, fuentes=None, ax=None):
    """
    Grafica estaciones y opcionalmente fuentes.

    Args:
        red: RedEstaciones
        fuentes: Lista de dicts {"coord": [lon,lat,z], "label": str, "color": str}
        ax: Axes de matplotlib (opcional)
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
        show = True
    else:
        show = False

    # Estaciones
    for est in red.estaciones:
        ax.scatter(est.lon, est.lat, color=est.color, edgecolor="black",
                   s=120, marker="^", zorder=3)
        ax.text(est.lon, est.lat, est.nombre, fontsize=9)

    # Fuentes
    if fuentes:
        for f in fuentes:
            lon, lat, z = f["coord"]
            ax.scatter(lon, lat, marker="*", s=300,
                       color=f.get("color", "black"),
                       zorder=4, label=f.get("label", "Fuente"))

    ax.set_xlabel("Longitud (°)")
    ax.set_ylabel("Latitud (°)")
    ax.set_title("Red de estaciones")
    ax.grid(True, linestyle=":")
    ax.set_aspect("equal", adjustable="box")

    if fuentes:
        ax.legend()

    if show:
        plt.tight_layout()
        plt.show()


def graficar_triangulacion(triangulacion, fuente_geo, resultados, ax=None):
    """Visualización geométrica de triangulación."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
        show = True
    else:
        show = False

    lon_src, lat_src, z_src = fuente_geo
    x_src, y_src = triangulacion.proyectar_a_local(lat_src, lon_src)

    for est, res in zip(triangulacion.red.estaciones, resultados):
        x_est, y_est = triangulacion.proyectar_a_local(est.lat, est.lon)
        r_horizontal = triangulacion.calcular_radios([res], z_src)[0]

        circle = plt.Circle((x_est, y_est), r_horizontal, fill=False,
                            linestyle="--", color=est.color)
        ax.add_patch(circle)
        ax.scatter(x_est, y_est, marker="^", color=est.color,
                   edgecolor="black", s=120)
        ax.text(x_est, y_est, est.nombre, fontsize=9)

    ax.scatter(x_src, y_src, marker="*", s=300, color="black", label="Epicentro")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_title("Triangulación")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":")
    ax.legend()

    if show:
        plt.tight_layout()
        plt.show()
