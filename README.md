# Localización Sísmica mediante Monte Carlo

Framework modular en Python para la localización hipocentral de eventos sísmicos utilizando un modelo directo homogéneo, triangulación geométrica y exploración estocástica tipo Monte Carlo.

El proyecto está diseñado como un entorno de experimentación para analizar la influencia de distintos factores en la precisión de la localización, incluyendo ruido en tiempos de llegada, geometría de la red, número de estaciones y modelo de velocidades..

---

## 📌 Características principales

- Implementación de **modelo directo homogéneo** para tiempos de viaje.
- Localización mediante **Monte Carlo**.
- Uso de **triangulación geométrica** como diagnóstico visual.
- Integración de **diagrama de Wadati** para estimación de $V_p/V_s$.
- Pipeline experimental reproducible.
- Generación automática de métricas:
  - Error horizontal
  - Error vertical
  - RMS residual

---

## 📂 Estructura del proyecto
LocSismos/
│
├── config.py
├── main.py
├── README.md
│
├── core/ # Núcleo del modelo físico y numérico
│ ├── modelo_directo.py
│ ├── montecarlo.py
│ ├── triangulacion.py
│ ├── wadati.py
│ ├── red.py
│ └── estacion.py
│
├── experimentos/ # Definición de experimentos
│ ├── ruido.py
│ ├── geometria_red.py
│ ├── num_estaciones.py
│ ├── velocidad.py
│ └── run_experimentos.py
│
├── visualizacion/ # Generación de gráficas
│ ├── graficas_mc.py
│ ├── graficas_modelo.py
│ └── graficas_red.py
│
├── utils/
│ └── geometria.py
│
├── data/
│ └── station.csv
│
└── resultados/ # Salidas de los experimentos
├── exp1_ruido/
├── exp2_geometria/
├── exp3_n_estaciones/
├── exp4_velocidad/
├── matriz_correlacion.png
├── evolucion_errores_comparados.png
└── resultados_experimentos.csv
