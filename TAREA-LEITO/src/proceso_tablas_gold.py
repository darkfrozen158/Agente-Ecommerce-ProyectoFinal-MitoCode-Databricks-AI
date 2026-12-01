# Databricks notebook source
# Databricks notebook source
# MAGIC %md
# MAGIC # Proyecto E-COMMERCE · Capa GOLD
# MAGIC Lee las tablas `silver_*` y construye las tablas gold que consumen las **10 funciones de Unity Catalog** del agente.
# MAGIC
# MAGIC | Bloque | Tablas | Consumido por |
# MAGIC |---|---|---|
# MAGIC | **A. Núcleo** | `gold_clientes`, `gold_productos`, `gold_pedidos`, `gold_detalle_pedidos`, `gold_reviews` | Funciones SQL: `mis_pedidos`, `detalle_pedido`, `buscar_productos`, `mi_resumen_compras`, `reputacion_producto` |
# MAGIC | **B. Insumos Python** | `gold_clientes_resumen`, `gold_productos_inventario` | Funciones Python: `clasificar_cliente`, `evaluar_reposicion_stock` (y, sobre el núcleo, `calcular_precio_final`, `desglosar_igv`, `estimar_fecha_entrega`) |
# MAGIC | **C. Analítico** | `gold_ventas_mensual`, `gold_ventas_categoria` | Dashboards / Genie |
# MAGIC
# MAGIC **Requisito:** haber ejecutado el notebook de SILVER. Las funciones UC se crean **después** de este notebook (necesitan las tablas gold).

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "proyecto_ecommerce")
dbutils.widgets.text("dias_ventana", "90")       # ventana de ventas para evaluar_reposicion_stock
dbutils.widgets.text("lead_time_dias", "15")     # días de reposición del proveedor (supuesto por defecto)

CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
DIAS_VENTANA = int(dbutils.widgets.get("dias_ventana"))
LEAD_TIME_DIAS = int(dbutils.widgets.get("lead_time_dias"))
FQ = f"{CATALOG}.{SCHEMA}"


def tabla(nombre):
    return spark.table(f"{FQ}.{nombre}")


def guardar(df, nombre):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.{nombre}")
    print(f"{nombre}: {tabla(nombre).count()} filas")


# COMMAND ----------
# MAGIC %md ## Contrato con las funciones UC
# MAGIC Columnas y tipos que las funciones esperan. Al final del notebook se verifica que cada tabla gold lo cumpla;
# MAGIC los `DECIMAL`/`INT` coinciden con los `RETURNS TABLE` de las funciones SQL.

# COMMAND ----------

CONTRATO = {
    "gold_clientes": {"cliente_id": "int", "nombre": "string", "email": "string", "ciudad": "string",
                      "fecha_registro": "date", "segmento": "string"},
    "gold_productos": {"producto_id": "int", "nombre": "string", "categoria": "string",
                       "precio": "decimal(10,2)", "stock": "int"},
    "gold_pedidos": {"pedido_id": "int", "cliente_id": "int", "fecha_pedido": "date", "mes": "string",
                     "estado": "string", "total": "decimal(12,2)"},
    "gold_detalle_pedidos": {"pedido_id": "int", "producto_id": "int", "cantidad": "int",
                             "precio_unitario": "decimal(10,2)", "subtotal": "decimal(12,2)"},
    "gold_reviews": {"pedido_id": "int", "producto_id": "int", "cliente_id": "int", "puntaje": "int",
                     "comentario": "string"},
    # Insumos de las funciones Python (tipos = parámetros INT / DOUBLE de las funciones)
    "gold_clientes_resumen": {"num_pedidos": "int", "total_gastado": "decimal(14,2)", "nivel_calculado": "string"},
    "gold_productos_inventario": {"stock": "int", "unidades_vendidas": "int", "dias_periodo": "int",
                                  "lead_time_dias": "int"},
}

# COMMAND ----------
# MAGIC %md ## A. Gold núcleo (consumido por las funciones SQL)

# COMMAND ----------

from pyspark.sql import functions as F

guardar(tabla("silver_clientes")
        .select("cliente_id", "nombre", "email", "ciudad", "fecha_registro", "segmento"),
        "gold_clientes")

guardar(tabla("silver_productos")
        .select("producto_id", "nombre", "categoria",
                F.col("precio").cast("decimal(10,2)").alias("precio"), "stock"),
        "gold_productos")

guardar(tabla("silver_pedidos")
        .select("pedido_id", "cliente_id", "fecha_pedido",
                F.date_format("fecha_pedido", "yyyy-MM").alias("mes"),          # formato yyyy-MM
                "estado", F.col("total").cast("decimal(12,2)").alias("total")),
        "gold_pedidos")

guardar(tabla("silver_detalle_pedidos")
        .select("pedido_id", "producto_id", "cantidad",
                F.col("precio_unitario").cast("decimal(10,2)").alias("precio_unitario"),
                (F.col("cantidad") * F.col("precio_unitario")).cast("decimal(12,2)").alias("subtotal")),
        "gold_detalle_pedidos")

guardar(tabla("silver_reviews")
        .select("pedido_id", "producto_id", "cliente_id", "puntaje", "comentario"),
        "gold_reviews")

# COMMAND ----------
# MAGIC %md ## B. Insumos de las funciones Python
# MAGIC Las reglas están **duplicadas a propósito** con las funciones UC para que la tabla y el agente den el mismo resultado.
# MAGIC Si cambias un umbral, cámbialo en ambos lados.

# COMMAND ----------

clientes = tabla("gold_clientes")
productos = tabla("gold_productos")
pedidos = tabla("gold_pedidos")
detalle = tabla("gold_detalle_pedidos")
reviews = tabla("gold_reviews")

pedidos_validos = pedidos.filter("estado <> 'cancelado'")        # igual que mi_resumen_compras
FECHA_REF = pedidos.agg(F.max("fecha_pedido")).first()[0]         # última fecha de la data, no current_date()
print("Fecha de referencia:", FECHA_REF)

# COMMAND ----------

# --- gold_clientes_resumen: mismas reglas que la función clasificar_cliente
VIP_PEDIDOS, VIP_GASTO = 8, 20000.0
REC_PEDIDOS, REC_GASTO = 4, 8000.0

resumen = (pedidos_validos.groupBy("cliente_id")
           .agg(F.count("pedido_id").cast("int").alias("num_pedidos"),
                F.sum("total").cast("decimal(14,2)").alias("total_gastado"),
                F.max("fecha_pedido").alias("ultima_compra")))

guardar(clientes.select("cliente_id", "nombre", "email", "ciudad", F.col("segmento").alias("segmento_original"))
        .join(resumen, "cliente_id", "left")
        .withColumn("num_pedidos", F.coalesce("num_pedidos", F.lit(0)))
        .withColumn("total_gastado", F.coalesce("total_gastado", F.lit(0).cast("decimal(14,2)")))
        .withColumn("ticket_promedio",
                    F.when(F.col("num_pedidos") > 0, F.round(F.col("total_gastado") / F.col("num_pedidos"), 2)))
        .withColumn("dias_desde_ultima_compra", F.datediff(F.lit(FECHA_REF), "ultima_compra"))
        .withColumn("nivel_calculado",
                    F.when((F.col("num_pedidos") >= VIP_PEDIDOS) | (F.col("total_gastado") >= VIP_GASTO), "VIP")
                     .when((F.col("num_pedidos") >= REC_PEDIDOS) | (F.col("total_gastado") >= REC_GASTO), "Recurrente")
                     .otherwise("Nuevo")),
        "gold_clientes_resumen")

# COMMAND ----------

# --- gold_productos_inventario: parámetros listos para evaluar_reposicion_stock(stock, vendidas, dias, lead_time)
ventas_ventana = (detalle
                  .join(pedidos_validos.filter(F.col("fecha_pedido") > F.date_sub(F.lit(FECHA_REF), DIAS_VENTANA))
                        .select("pedido_id"), "pedido_id")
                  .groupBy("producto_id").agg(F.sum("cantidad").cast("int").alias("unidades_vendidas")))

rating_producto = reviews.groupBy("producto_id").agg(F.round(F.avg("puntaje"), 2).alias("puntaje_promedio"),
                                                     F.count("*").cast("int").alias("num_reviews"))

guardar(productos.join(ventas_ventana, "producto_id", "left").join(rating_producto, "producto_id", "left")
        .withColumn("unidades_vendidas", F.coalesce("unidades_vendidas", F.lit(0)))
        .select("producto_id", F.col("nombre").alias("producto"), "categoria", "precio", "stock",
                "unidades_vendidas",
                F.lit(DIAS_VENTANA).alias("dias_periodo"),
                F.lit(LEAD_TIME_DIAS).alias("lead_time_dias"),
                "puntaje_promedio", "num_reviews"),
        "gold_productos_inventario")

# COMMAND ----------
# MAGIC %md ## C. Gold analítico (ventas)

# COMMAND ----------

unidades_pedido = detalle.groupBy("pedido_id").agg(F.sum("cantidad").alias("unidades"))

guardar(pedidos_validos.join(unidades_pedido, "pedido_id", "left")
        .groupBy("mes")
        .agg(F.count("pedido_id").alias("pedidos"),
             F.countDistinct("cliente_id").alias("clientes_unicos"),
             F.sum("unidades").alias("unidades"),
             F.sum("total").cast("decimal(14,2)").alias("ingresos"),
             F.round(F.avg("total"), 2).alias("ticket_promedio"))
        .orderBy("mes"),
        "gold_ventas_mensual")

ventas_cat = (detalle.join(pedidos_validos.select("pedido_id"), "pedido_id")
              .join(productos.select("producto_id", "categoria"), "producto_id")
              .groupBy("categoria")
              .agg(F.countDistinct("pedido_id").alias("pedidos"),
                   F.sum("cantidad").alias("unidades"),
                   F.sum("subtotal").cast("decimal(14,2)").alias("ingresos")))
rating_cat = (reviews.join(productos.select("producto_id", "categoria"), "producto_id")
              .groupBy("categoria")
              .agg(F.round(F.avg("puntaje"), 2).alias("puntaje_promedio"), F.count("*").alias("num_reviews")))

guardar(ventas_cat.join(rating_cat, "categoria", "left").orderBy(F.desc("ingresos")), "gold_ventas_categoria")

# COMMAND ----------
# MAGIC %md ## Validaciones
# MAGIC 1. **Contrato** con las funciones UC (columnas y tipos). 2. Llaves únicas. 3. Integridad referencial. 4. Coherencia con reglas de negocio.
# MAGIC Si falla algo crítico el notebook termina con error (útil como Job).

# COMMAND ----------

errores = []


def verificar(ok, mensaje, critico=True):
    print("✅" if ok else ("❌" if critico else "⚠️"), mensaje)
    if not ok and critico:
        errores.append(mensaje)


# 1. Contrato de columnas y tipos
for t, columnas in CONTRATO.items():
    reales = {f.name: f.dataType.simpleString() for f in tabla(t).schema}
    faltan = [c for c in columnas if c not in reales]
    distintos = [f"{c}: {reales[c]} ≠ {tipo}" for c, tipo in columnas.items() if c in reales and reales[c] != tipo]
    verificar(not faltan and not distintos, f"{t}: contrato UC {'OK' if not (faltan or distintos) else (faltan, distintos)}")

# 2. Llaves únicas y tablas con datos
for t, llave in [("gold_clientes", ["cliente_id"]), ("gold_clientes", ["email"]), ("gold_productos", ["producto_id"]),
                 ("gold_pedidos", ["pedido_id"]), ("gold_detalle_pedidos", ["pedido_id", "producto_id"]),
                 ("gold_reviews", ["pedido_id", "producto_id"]), ("gold_clientes_resumen", ["cliente_id"]),
                 ("gold_productos_inventario", ["producto_id"])]:
    df = tabla(t)
    verificar(df.count() > 0 and df.count() == df.dropDuplicates(llave).count(), f"{t}: con datos y llave única {llave}")

# 3. Integridad referencial
verificar(pedidos.join(clientes, "cliente_id", "left_anti").count() == 0, "pedidos → clientes sin huérfanos")
verificar(detalle.join(pedidos, "pedido_id", "left_anti").count() == 0, "detalle → pedidos sin huérfanos")
verificar(detalle.join(productos, "producto_id", "left_anti").count() == 0, "detalle → productos sin huérfanos")
verificar(reviews.join(pedidos, "pedido_id", "left_anti").count() == 0, "reviews → pedidos sin huérfanos")

# 4. Reglas de negocio
descuadre = (pedidos.join(detalle.groupBy("pedido_id").agg(F.sum("subtotal").alias("suma_detalle")), "pedido_id", "left")
             .filter(F.abs(F.col("total") - F.coalesce("suma_detalle", F.lit(0))) > 0.05).count())
verificar(descuadre == 0, f"total del pedido = suma del detalle (descuadrados: {descuadre})", critico=False)

dominios = {r[0] for r in tabla("gold_clientes").select("ciudad").distinct().collect()}
verificar(dominios <= {"Lima", "Trujillo", "Chiclayo", "Piura", "Arequipa", "Cusco"},
          f"ciudades cubiertas por estimar_fecha_entrega (otras usan 6 días): {sorted(dominios)}", critico=False)

verificar(tabla("gold_clientes_resumen").agg(F.sum("total_gastado")).first()[0]
          == pedidos_validos.agg(F.sum("total").cast("decimal(14,2)")).first()[0],
          "suma de gasto por cliente = ingresos de pedidos válidos")

if errores:
    raise Exception(f"Validaciones críticas fallidas: {errores}")
print("\nCapa gold validada: lista para crear/usar las funciones UC.")

# COMMAND ----------
# MAGIC %md ## Prueba de integración con las funciones UC
# MAGIC Cada bloque corre solo si la función ya existe en `{catalog}.{schema}`; si no, avisa y continúa.

# COMMAND ----------


def probar(titulo, sql):
    try:
        print(f"▶ {titulo}")
        display(spark.sql(sql))
    except Exception as e:
        print(f"   (no disponible: {str(e).splitlines()[0][:160]})")


cliente = tabla("gold_clientes_resumen").orderBy(F.desc("num_pedidos")).select("email", "segmento_original").first()
email = cliente["email"]
pedido_id = tabla("gold_pedidos").join(tabla("gold_clientes"), "cliente_id").filter(f"email = '{email}'").select("pedido_id").first()[0]
producto_id = tabla("gold_productos").select("producto_id").first()[0]
