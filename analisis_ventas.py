
# ============================================================
# PROYECTO: ANALISIS DE VENTAS - SUPERSTORE
# Herramientas: Python, Pandas, NumPy, Matplotlib y Seaborn
# ============================================================

# 1. IMPORTAR LIBRERIAS
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 2. CONFIGURACION DE CARPETAS
# ============================================================

ruta = r"C:\Users\DELL\PycharmProjects\PythonProject8"

archivo = os.path.join(ruta, "Sample - Superstore.csv")

carpeta_resultados = os.path.join(ruta, "RESULTADOS_VENTAS")

os.makedirs(carpeta_resultados, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("       PROYECTO DE ANALISIS DE VENTAS - SUPERSTORE")
print("=" * 60)

# ============================================================
# 3. CARGAR BASE DE DATOS
# ============================================================

print("\n1. CARGANDO BASE DE DATOS...")

df = pd.read_csv(archivo, encoding="latin1")

print("Archivo cargado correctamente.")
print("Filas y columnas:", df.shape)

# ============================================================
# 4. EXPLORACION INICIAL
# ============================================================

print("\n2. EXPLORACION INICIAL")

print("\nPrimeros registros:")
print(df.head())

print("\nInformacion de la base:")
df.info()

print("\nEstadisticas descriptivas:")
print(df.describe())

print("\nColumnas:")
print(df.columns.tolist())

# ============================================================
# 5. LIMPIEZA DE DATOS
# ============================================================

print("\n3. LIMPIEZA DE DATOS")

# Eliminar espacios en nombres de columnas
df.columns = df.columns.str.strip()

# Eliminar registros duplicados
duplicados = df.duplicated().sum()
print("Duplicados encontrados:", duplicados)

df = df.drop_duplicates()

# Revisar valores nulos
print("\nValores nulos:")
print(df.isnull().sum())

# Eliminar filas sin informacion esencial
columnas_clave = [
    "Order ID", "Order Date", "Product Name",
    "Sales", "Quantity", "Profit"
]

df = df.dropna(subset=columnas_clave).copy()

# Convertir fechas
df["Order Date"] = pd.to_datetime(
    df["Order Date"], errors="coerce"
)

df["Ship Date"] = pd.to_datetime(
    df["Ship Date"], errors="coerce"
)

# Convertir columnas numericas
columnas_numericas = [
    "Sales", "Quantity", "Discount", "Profit"
]

for columna in columnas_numericas:
    df[columna] = pd.to_numeric(
        df[columna], errors="coerce"
    )

df = df.dropna(subset=columnas_numericas).copy()

# ============================================================
# 6. TRANSFORMACION DE DATOS
# ============================================================

print("\n4. TRANSFORMACION DE DATOS")

# Crear columnas de fecha
df["Año"] = df["Order Date"].dt.year
df["Mes"] = df["Order Date"].dt.month
df["Nombre Mes"] = df["Order Date"].dt.month_name()
df["Trimestre"] = df["Order Date"].dt.quarter

# Crear columna de margen de ganancia por registro
df["Margen"] = np.where(
    df["Sales"] != 0,
    df["Profit"] / df["Sales"],
    0
)

# Crear periodo mensual para analisis
df["Periodo"] = df["Order Date"].dt.to_period("M").astype(str)

print("Transformaciones completadas.")

# ============================================================
# 7. INDICADORES GENERALES (KPIs)
# ============================================================

print("\n5. INDICADORES GENERALES")

ventas_totales = df["Sales"].sum()
ganancias_totales = df["Profit"].sum()
unidades_vendidas = df["Quantity"].sum()
total_pedidos = df["Order ID"].nunique()
total_clientes = df["Customer ID"].nunique()

margen_ganancia = (
    ganancias_totales / ventas_totales
    if ventas_totales != 0 else 0
)

ticket_promedio = (
    ventas_totales / total_pedidos
    if total_pedidos != 0 else 0
)

print(f"Ventas totales: ${ventas_totales:,.2f}")
print(f"Ganancias totales: ${ganancias_totales:,.2f}")
print(f"Unidades vendidas: {unidades_vendidas:,}")
print(f"Total de pedidos: {total_pedidos:,}")
print(f"Total de clientes: {total_clientes:,}")
print(f"Margen de ganancia: {margen_ganancia:.2%}")
print(f"Venta promedio por pedido: ${ticket_promedio:,.2f}")

# Guardar KPIs
kpis = pd.DataFrame({
    "Indicador": [
        "Ventas Totales",
        "Ganancias Totales",
        "Unidades Vendidas",
        "Total Pedidos",
        "Total Clientes",
        "Margen de Ganancia",
        "Venta Promedio"
    ],
    "Valor": [
        ventas_totales,
        ganancias_totales,
        unidades_vendidas,
        total_pedidos,
        total_clientes,
        margen_ganancia,
        ticket_promedio
    ]
})

kpis.to_csv(
    os.path.join(carpeta_resultados, "KPIs.csv"),
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 8. ANALISIS DE VENTAS POR REGION
# ============================================================

print("\n6. VENTAS POR REGION")

ventas_region = df.groupby("Region").agg(
    Ventas=("Sales", "sum"),
    Ganancias=("Profit", "sum"),
    Pedidos=("Order ID", "nunique")
).sort_values("Ventas", ascending=False)

print(ventas_region)

ventas_region.to_csv(
    os.path.join(carpeta_resultados, "ventas_region.csv"),
    encoding="utf-8-sig"
)

# ============================================================
# 9. ANALISIS POR CATEGORIA
# ============================================================

print("\n7. VENTAS POR CATEGORIA")

ventas_categoria = df.groupby("Category").agg(
    Ventas=("Sales", "sum"),
    Ganancias=("Profit", "sum"),
    Unidades=("Quantity", "sum")
).sort_values("Ventas", ascending=False)

print(ventas_categoria)

ventas_categoria.to_csv(
    os.path.join(carpeta_resultados, "ventas_categoria.csv"),
    encoding="utf-8-sig"
)

# ============================================================
# 10. ANALISIS POR SUBCATEGORIA
# ============================================================

print("\n8. ANALISIS POR SUBCATEGORIA")

ventas_subcategoria = df.groupby("Sub-Category").agg(
    Ventas=("Sales", "sum"),
    Ganancias=("Profit", "sum"),
    Unidades=("Quantity", "sum")
).sort_values("Ventas", ascending=False)

print(ventas_subcategoria)

ventas_subcategoria.to_csv(
    os.path.join(carpeta_resultados, "ventas_subcategoria.csv"),
    encoding="utf-8-sig"
)

# ============================================================
# 11. TOP 10 PRODUCTOS MAS VENDIDOS
# ============================================================

print("\n9. TOP 10 PRODUCTOS")

top_productos = (
    df.groupby("Product Name")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print(top_productos)

top_productos.to_csv(
    os.path.join(carpeta_resultados, "top_productos.csv"),
    encoding="utf-8-sig"
)

# ============================================================
# 12. ANALISIS DE CLIENTES
# ============================================================

print("\n10. ANALISIS DE CLIENTES")

ventas_clientes = df.groupby(
    ["Customer ID", "Customer Name"]
).agg(
    Ventas=("Sales", "sum"),
    Ganancias=("Profit", "sum"),
    Pedidos=("Order ID", "nunique")
).sort_values("Ventas", ascending=False)

print("\nTop 10 clientes:")
print(ventas_clientes.head(10))

ventas_clientes.to_csv(
    os.path.join(carpeta_resultados, "ventas_clientes.csv"),
    encoding="utf-8-sig"
)

# ============================================================
# 13. ANALISIS MENSUAL
# ============================================================

print("\n11. ANALISIS MENSUAL")

ventas_mensuales = df.groupby("Periodo").agg(
    Ventas=("Sales", "sum"),
    Ganancias=("Profit", "sum"),
    Pedidos=("Order ID", "nunique")
).reset_index()

print(ventas_mensuales)

ventas_mensuales.to_csv(
    os.path.join(carpeta_resultados, "ventas_mensuales.csv"),
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 14. ANALISIS ANUAL
# ============================================================

print("\n12. ANALISIS ANUAL")

ventas_anuales = df.groupby("Año").agg(
    Ventas=("Sales", "sum"),
    Ganancias=("Profit", "sum"),
    Unidades=("Quantity", "sum")
)

print(ventas_anuales)

ventas_anuales.to_csv(
    os.path.join(carpeta_resultados, "ventas_anuales.csv"),
    encoding="utf-8-sig"
)

# ============================================================
# 15. ANALISIS DE DESCUENTOS
# ============================================================

print("\n13. ANALISIS DE DESCUENTOS")

analisis_descuentos = df.groupby("Discount").agg(
    Ventas=("Sales", "sum"),
    Ganancias=("Profit", "sum"),
    Pedidos=("Order ID", "nunique")
).reset_index()

print(analisis_descuentos)

analisis_descuentos.to_csv(
    os.path.join(carpeta_resultados, "analisis_descuentos.csv"),
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 16. GRAFICA 1: VENTAS POR REGION
# ============================================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=ventas_region.reset_index(),
    x="Region",
    y="Ventas",
    hue="Region",
    palette="Blues_d",
    legend=False
)

plt.title("Ventas totales por region")
plt.xlabel("Region")
plt.ylabel("Ventas ($)")
plt.tight_layout()

plt.savefig(
    os.path.join(carpeta_resultados, "01_ventas_region.png")
)
plt.show()

# ============================================================
# 17. GRAFICA 2: VENTAS POR CATEGORIA
# ============================================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=ventas_categoria.reset_index(),
    x="Category",
    y="Ventas",
    hue="Category",
    palette="viridis",
    legend=False
)

plt.title("Ventas por categoria")
plt.xlabel("Categoria")
plt.ylabel("Ventas ($)")
plt.tight_layout()

plt.savefig(
    os.path.join(carpeta_resultados, "02_ventas_categoria.png")
)
plt.show()

# ============================================================
# 18. GRAFICA 3: EVOLUCION MENSUAL DE VENTAS
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    ventas_mensuales["Periodo"],
    ventas_mensuales["Ventas"],
    marker="o",
    color="royalblue"
)

plt.title("Evolucion mensual de ventas")
plt.xlabel("Periodo")
plt.ylabel("Ventas ($)")
plt.xticks(rotation=60)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(carpeta_resultados, "03_ventas_mensuales.png")
)
plt.show()

# ============================================================
# 19. GRAFICA 4: TOP 10 PRODUCTOS
# ============================================================

plt.figure(figsize=(12, 7))

top_productos.sort_values().plot(
    kind="barh",
    color="teal"
)

plt.title("Top 10 productos con mayores ventas")
plt.xlabel("Ventas ($)")
plt.ylabel("Producto")
plt.tight_layout()

plt.savefig(
    os.path.join(carpeta_resultados, "04_top_productos.png")
)
plt.show()

# ============================================================
# 20. GRAFICA 5: VENTAS VS GANANCIAS
# ============================================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Sales",
    y="Profit",
    hue="Category",
    alpha=0.6
)

plt.title("Relacion entre ventas y ganancias")
plt.xlabel("Ventas ($)")
plt.ylabel("Ganancias ($)")
plt.tight_layout()

plt.savefig(
    os.path.join(carpeta_resultados, "05_ventas_ganancias.png")
)
plt.show()

# ============================================================
# 21. GRAFICA 6: MATRIZ DE CORRELACION
# ============================================================

plt.figure(figsize=(9, 6))

correlacion = df[
    ["Sales", "Quantity", "Discount", "Profit"]
].corr()

sns.heatmap(
    correlacion,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Matriz de correlacion")
plt.tight_layout()

plt.savefig(
    os.path.join(carpeta_resultados, "06_correlacion.png")
)
plt.show()

# ============================================================
# 22. EXPORTAR BASE LIMPIA PARA POWER BI
# ============================================================

df.to_csv(
    os.path.join(carpeta_resultados, "ventas_limpias.csv"),
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 23. RESUMEN FINAL
# ============================================================

print("\n" + "=" * 60)
print("             RESUMEN FINAL DEL PROYECTO")
print("=" * 60)

print(f"Ventas totales: ${ventas_totales:,.2f}")
print(f"Ganancias totales: ${ganancias_totales:,.2f}")
print(f"Total de pedidos: {total_pedidos:,}")
print(f"Total de clientes: {total_clientes:,}")
print(f"Margen de ganancia: {margen_ganancia:.2%}")

print("\nRegion con mayores ventas:")
print(ventas_region["Ventas"].idxmax())

print("\nCategoria con mayores ventas:")
print(ventas_categoria["Ventas"].idxmax())

print("\nProducto con mayores ventas:")
print(top_productos.index[0])

print("\nTodos los analisis han finalizado.")
print("Los resultados estan guardados en:")
print(carpeta_resultados)

print("=" * 60)
