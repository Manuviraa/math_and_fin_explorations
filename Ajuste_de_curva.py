import pandas as pd
import matplotlib.pyplot as plt
from fitter import Fitter
import numpy as np
import os

# Importar archivo
df = pd.read_csv(f'data\Toma de tiempos.csv')

# 1. Dividir las columnas en sus dos grupos
columnas_tiempo = [
    "Tiempo por 3 cajas", "Revision", "Lavado", "Secado",
    "Sacar lavado", "Sacar mesa", "Armado de paquete", "Carga por caja"
] # Tiempo en HH::MM:SS.MS

columnas_conteo = ["Cajas de mesa", "Cajas lavadas"] # n de cajas

for col in columnas_tiempo:
    df[col] = pd.to_timedelta(df[col]).dt.total_seconds()
for col in columnas_conteo:
    df[col] = pd.to_numeric(df[col])

# 2. Declarar las dist que son más comunes
distribuciones = ["norm", "lognorm", "gamma", "weibull_min", "expon", "triang", "uniform"]

resumen = [] # Crear una lista donde se guardara la info del loop

for col in columnas_tiempo + columnas_conteo:
    datos = df[col].dropna().values
    n = len(datos)

    # Las bassras del histograma se deciden por medio de Sturges
    bins = int(np.ceil(1 + np.log2(n)))

    f = Fitter(datos, distributions=distribuciones, bins=bins, timeout=30)
    f.fit()

    # Se elije la mejor dist por su error cuadrático
    mejor_dist = f.get_best(method="sumsquare_error")
    nombre = list(mejor_dist.keys())[0]
    parametros = mejor_dist[nombre]

    # Se elijen las 3 mejores dists con K-S
    tabla = f.summary(Nbest=3, plot=False)
    ks_p = tabla.loc[nombre, "ks_pvalue"]

    # Imprtimir los datos de las dists
    print(f"Columna: {col}  (n = {n}, barras = {bins})")
    print(f"Mejor distribución: {nombre}")
    print(f"Parámetros: {parametros}")
    print(f"KS p-valor: {ks_p:.4f}  ({'no se rechaza' if ks_p > 0.05 else 'se rechaza'} al 5%)")
    print(tabla[["sumsquare_error", "aic", "ks_pvalue"]].round(4).to_string(), "\n")

    resumen.append({"Columna": col, "n": n, "Distribución": nombre,
                    "Parámetros": parametros, "KS p-valor": round(ks_p, 4)})

    # Gráfica: histograma + 3 mejores curvas Construir la figura con el histograma y las 3 mejores curvas
    plt.figure(figsize=(8, 5))
    f.summary(Nbest=3, plot=True)
    plt.title(f"Ajuste de distribución: {col}\n(Mejor: {nombre})")
    plt.xlabel("Segundos" if col in columnas_tiempo else "Cajas por día")
    plt.ylabel("Densidad")
    plt.grid(True, linestyle="--", alpha=0.5)
    archivo = col.replace(" ", "_") + ".png"
    plt.savefig(os.path.join("graficas_curvas", archivo), dpi=300, bbox_inches="tight")
    plt.close("all")