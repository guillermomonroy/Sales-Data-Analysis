
# ============================================================
# PROYECTO: PREDICCION DE VENTAS - SUPERSTORE
# Machine Learning con Python
# Modelo: Regresion Lineal + Estacionalidad
# ============================================================

# 1. IMPORTAR LIBRERIAS

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

sns.set_theme(style="whitegrid")

# ============================================================
# 2. CONFIGURAR RUTAS
# ============================================================

ruta = r"C:\Users\DELL\PycharmProjects\PythonProject8"

archivo = os.path.join(
    ruta,
    "RESULTADOS_VENTAS",
    "ventas_limpias.csv"
)

carpeta_resultados = os.path.join(
    ruta,
    "RESULTADOS_PREDICCION"
)

os.makedirs(carpeta_resultados, exist_ok=True)

print("=" * 60)
print("       MODELO PREDICTIVO DE VENTAS - SUPERSTORE")
print("=" * 60)

# ============================================================
# 3. CARGAR DATOS
# ============================================================

print("\n1. CARGANDO DATOS...")

df = pd.read_csv(archivo, encoding="utf-8-sig")

df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce"
)

df["Sales"] = pd.to_numeric(
    df["Sales"],
    errors="coerce"
)

df = df.dropna(
    subset=["Order Date", "Sales"]
)

print("Datos cargados correctamente.")
print("Registros:", len(df))

# ============================================================
# 4. AGRUPAR VENTAS POR MES
# ============================================================

print("\n2. AGRUPANDO VENTAS MENSUALES...")

ventas_mensuales = (
    df.groupby(
        df["Order Date"].dt.to_period("M")
    )["Sales"]
    .sum()
    .sort_index()
)

# Crear calendario mensual completo
fechas = pd.date_range(
    start=ventas_mensuales.index.min().to_timestamp(),
    end=ventas_mensuales.index.max().to_timestamp(),
    freq="MS"
)

ventas_mensuales.index = (
    ventas_mensuales.index.to_timestamp()
)

ventas_mensuales = ventas_mensuales.reindex(
    fechas,
    fill_value=0
)

serie = ventas_mensuales.reset_index()

serie.columns = ["Fecha", "Ventas"]

print(serie.head())
print("\nTotal de meses:", len(serie))

# ============================================================
# 5. VALIDAR CANTIDAD DE DATOS
# ============================================================

if len(serie) < 24:
    raise ValueError(
        "Se necesitan al menos 24 meses de datos "
        "para realizar esta evaluacion."
    )

# ============================================================
# 6. CREAR VARIABLES PARA MACHINE LEARNING
# ============================================================

print("\n3. CREANDO VARIABLES DEL MODELO...")

def crear_variables(datos):

    variables = pd.DataFrame()

    variables["Tendencia"] = np.arange(
        len(datos)
    )

    variables["Mes"] = datos["Fecha"].dt.month

    variables = pd.get_dummies(
        variables,
        columns=["Mes"],
        drop_first=True,
        dtype=int
    )

    return variables


X = crear_variables(serie)

y = serie["Ventas"]

# ============================================================
# 7. DIVIDIR DATOS EN ENTRENAMIENTO Y PRUEBA
# ============================================================

print("\n4. DIVIDIENDO DATOS...")

# Reservamos los ultimos 12 meses para evaluar
meses_prueba = 12

X_train = X.iloc[:-meses_prueba]
X_test = X.iloc[-meses_prueba:]

y_train = y.iloc[:-meses_prueba]
y_test = y.iloc[-meses_prueba:]

print("Meses para entrenamiento:", len(X_train))
print("Meses para evaluacion:", len(X_test))

# ============================================================
# 8. ENTRENAR MODELO
# ============================================================

print("\n5. ENTRENANDO MODELO...")

modelo = LinearRegression()

modelo.fit(
    X_train,
    y_train
)

print("Modelo entrenado correctamente.")

# ============================================================
# 9. REALIZAR PREDICCIONES DE PRUEBA
# ============================================================

print("\n6. REALIZANDO PREDICCIONES DE PRUEBA...")

predicciones_test = modelo.predict(X_test)

# Las ventas no pueden ser negativas
predicciones_test = np.maximum(
    predicciones_test,
    0
)

# ============================================================
# 10. EVALUAR MODELO
# ============================================================

print("\n7. EVALUACION DEL MODELO")

mae = mean_absolute_error(
    y_test,
    predicciones_test
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predicciones_test
    )
)

# Error porcentual absoluto medio
mask = y_test.to_numpy() != 0

if mask.any():
    mape = np.mean(
        np.abs(
            (
                y_test.to_numpy()[mask]
                - predicciones_test[mask]
            )
            / y_test.to_numpy()[mask]
        )
    ) * 100
else:
    mape = np.nan

# Comparacion: repetir las ventas del mismo mes
# del año anterior
prediccion_referencia = y.iloc[-24:-12].to_numpy()

mae_referencia = mean_absolute_error(
    y_test,
    prediccion_referencia
)

print(f"MAE del modelo: ${mae:,.2f}")
print(f"RMSE del modelo: ${rmse:,.2f}")
print(f"MAPE del modelo: {mape:.2f}%")
print(
    f"MAE de referencia estacional: "
    f"${mae_referencia:,.2f}"
)

if mae < mae_referencia:
    print(
        "\nEl modelo mejora la referencia "
        "en el periodo evaluado."
    )
else:
    print(
        "\nLa referencia estacional obtuvo "
        "menor error que el modelo."
    )

# Guardar metricas
metricas = pd.DataFrame({
    "Indicador": [
        "MAE",
        "RMSE",
        "MAPE",
        "MAE Referencia"
    ],
    "Valor": [
        mae,
        rmse,
        mape,
        mae_referencia
    ]
})

metricas.to_csv(
    os.path.join(
        carpeta_resultados,
        "metricas_modelo.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 11. GUARDAR VALIDACION DEL MODELO
# ============================================================

validacion = pd.DataFrame({
    "Fecha": serie["Fecha"].iloc[-meses_prueba:].values,
    "Ventas_Reales": y_test.values,
    "Ventas_Predichas": predicciones_test
})

validacion.to_csv(
    os.path.join(
        carpeta_resultados,
        "validacion_modelo.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 12. ENTRENAR MODELO FINAL CON TODOS LOS DATOS
# ============================================================

print("\n8. ENTRENANDO MODELO FINAL...")

modelo_final = LinearRegression()

modelo_final.fit(
    X,
    y
)

# ============================================================
# 13. PREDECIR LOS PROXIMOS SEIS MESES
# ============================================================

print("\n9. PREDICIENDO LOS PROXIMOS SEIS MESES...")

ultima_fecha = serie["Fecha"].max()

fechas_futuras = pd.date_range(
    start=ultima_fecha + pd.offsets.MonthBegin(1),
    periods=6,
    freq="MS"
)

futuro = pd.DataFrame({
    "Fecha": fechas_futuras
})

# Crear variables futuras
X_futuro = pd.DataFrame()

X_futuro["Tendencia"] = np.arange(
    len(serie),
    len(serie) + len(futuro)
)

X_futuro["Mes"] = futuro["Fecha"].dt.month

X_futuro = pd.get_dummies(
    X_futuro,
    columns=["Mes"],
    drop_first=True,
    dtype=int
)

# Alinear columnas con el entrenamiento
X_futuro = X_futuro.reindex(
    columns=X.columns,
    fill_value=0
)

predicciones_futuras = modelo_final.predict(
    X_futuro
)

predicciones_futuras = np.maximum(
    predicciones_futuras,
    0
)

# Crear tabla de resultados
pronostico = pd.DataFrame({
    "Fecha": fechas_futuras,
    "Ventas_Predichas": predicciones_futuras,
    "Tipo": "Prediccion"
})

pronostico["Periodo"] = (
    pronostico["Fecha"].dt.strftime("%Y-%m")
)

print("\nRESULTADOS DE PREDICCION:")
print(pronostico)

# Exportar predicciones
pronostico.to_csv(
    os.path.join(
        carpeta_resultados,
        "prediccion_ventas_6_meses.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 14. CREAR ARCHIVO PARA POWER BI
# ============================================================

historico = pd.DataFrame({
    "Fecha": serie["Fecha"],
    "Ventas_Reales": serie["Ventas"],
    "Ventas_Predichas": np.nan,
    "Tipo": "Historico"
})

futuro_powerbi = pd.DataFrame({
    "Fecha": fechas_futuras,
    "Ventas_Reales": np.nan,
    "Ventas_Predichas": predicciones_futuras,
    "Tipo": "Prediccion"
})

historico["Periodo"] = (
    historico["Fecha"].dt.strftime("%Y-%m")
)

futuro_powerbi["Periodo"] = (
    futuro_powerbi["Fecha"].dt.strftime("%Y-%m")
)

datos_powerbi = pd.concat(
    [historico, futuro_powerbi],
    ignore_index=True
)

datos_powerbi.to_csv(
    os.path.join(
        carpeta_resultados,
        "historico_y_prediccion.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 15. GRAFICA DE VENTAS HISTORICAS Y PREDICCION
# ============================================================

print("\n10. GENERANDO GRAFICAS...")

plt.figure(figsize=(14, 7))

plt.plot(
    serie["Fecha"],
    serie["Ventas"],
    label="Ventas historicas",
    color="royalblue",
    marker="o"
)

plt.plot(
    fechas_futuras,
    predicciones_futuras,
    label="Ventas predichas",
    color="darkorange",
    marker="o",
    linestyle="--"
)

plt.axvline(
    ultima_fecha,
    color="gray",
    linestyle=":",
    label="Inicio de prediccion"
)

plt.title(
    "VENTAS HISTORICAS Y PREDICCION "
    "DE LOS PROXIMOS SEIS MESES"
)

plt.xlabel("Fecha")
plt.ylabel("Ventas ($)")

plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    os.path.join(
        carpeta_resultados,
        "grafica_prediccion.png"
    ),
    dpi=300
)

plt.show()

# ============================================================
# 16. GRAFICA DE VALIDACION
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    validacion["Fecha"],
    validacion["Ventas_Reales"],
    marker="o",
    label="Ventas reales"
)

plt.plot(
    validacion["Fecha"],
    validacion["Ventas_Predichas"],
    marker="o",
    linestyle="--",
    label="Ventas predichas"
)

plt.title("VALIDACION DEL MODELO")
plt.xlabel("Fecha")
plt.ylabel("Ventas ($)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    os.path.join(
        carpeta_resultados,
        "grafica_validacion.png"
    ),
    dpi=300
)

plt.show()

# ============================================================
# 17. RESUMEN FINAL
# ============================================================

print("\n" + "=" * 60)
print("           RESUMEN DEL MODELO PREDICTIVO")
print("=" * 60)

print(f"MAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"MAPE: {mape:.2f}%")
print(f"MAE referencia: ${mae_referencia:,.2f}")

print("\nPREDICCIONES FUTURAS:")

for _, fila in pronostico.iterrows():
    print(
        f"{fila['Periodo']}: "
        f"${fila['Ventas_Predichas']:,.2f}"
    )

print("\nArchivos generados en:")
print(carpeta_resultados)

print("\nPROCESO FINALIZADO CORRECTAMENTE.")
print("=" * 60)
