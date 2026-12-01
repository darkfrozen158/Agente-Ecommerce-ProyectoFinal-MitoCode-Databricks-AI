# Databricks notebook source
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "proyecto_ecommerce")
CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()

# COMMAND ----------

def tabla(nombre):
    return spark.table(f"{CATALOG}.{SCHEMA}.{nombre}")


def guardar(df, nombre):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{CATALOG}.{SCHEMA}.{nombre}")
    print(f"{nombre}: {tabla(nombre).count()} filas")

# COMMAND ----------

from pyspark.sql import functions as F

FORMATO_FECHA = "yyyy-MM-dd"          # así vienen las fechas en los CSV (por ejemplo 2024-03-10)
ESTADOS_VALIDOS = ["pendiente", "enviado", "entregado", "cancelado"]


def a_int(c):
    return F.expr(f"try_cast(trim({c}) as int)")


def a_double(c):
    return F.expr(f"try_cast(trim({c}) as double)")


def a_fecha(c):
    return F.expr(f"try_to_timestamp(trim({c}), '{FORMATO_FECHA}')").cast("date")



# COMMAND ----------

guardar(tabla("bronze_clientes")
        .select(a_int("cliente_id").alias("cliente_id"), F.trim("nombre").alias("nombre"),
                F.lower(F.trim("email")).alias("email"), F.trim("ciudad").alias("ciudad"),
                a_fecha("fecha_registro").alias("fecha_registro"), F.trim("segmento").alias("segmento"))
        .filter("cliente_id IS NOT NULL AND email IS NOT NULL")
        .dropDuplicates(["cliente_id"]),
        "silver_clientes")

guardar(tabla("bronze_productos")
        .select(a_int("producto_id").alias("producto_id"), F.trim("nombre").alias("nombre"),
                F.trim("categoria").alias("categoria"), a_double("precio").alias("precio"),
                a_int("stock").alias("stock"))
        .filter("producto_id IS NOT NULL AND precio > 0 AND stock >= 0")
        .dropDuplicates(["producto_id"]),
        "silver_productos")

clientes_ok = tabla("silver_clientes").select("cliente_id")
productos_ok = tabla("silver_productos").select("producto_id")

guardar(tabla("bronze_pedidos")
        .select(a_int("pedido_id").alias("pedido_id"), a_int("cliente_id").alias("cliente_id"),
                a_fecha("fecha_pedido").alias("fecha_pedido"), F.lower(F.trim("estado")).alias("estado"),
                a_double("total").alias("total"))
        .filter("pedido_id IS NOT NULL AND fecha_pedido IS NOT NULL AND total >= 0")
        .filter(F.col("estado").isin(ESTADOS_VALIDOS))
        .dropDuplicates(["pedido_id"])
        .join(clientes_ok, "cliente_id", "left_semi"),
        "silver_pedidos")

pedidos_ok = tabla("silver_pedidos").select("pedido_id")

guardar(tabla("bronze_detalle_pedidos")
        .select(a_int("pedido_id").alias("pedido_id"), a_int("producto_id").alias("producto_id"),
                a_int("cantidad").alias("cantidad"), a_double("precio_unitario").alias("precio_unitario"))
        .filter("pedido_id IS NOT NULL AND producto_id IS NOT NULL AND cantidad > 0 AND precio_unitario >= 0")
        .dropDuplicates(["pedido_id", "producto_id"])
        .join(pedidos_ok, "pedido_id", "left_semi")
        .join(productos_ok, "producto_id", "left_semi"),
        "silver_detalle_pedidos")

guardar(tabla("bronze_reviews")
        .select(a_int("pedido_id").alias("pedido_id"), a_int("producto_id").alias("producto_id"),
                a_int("cliente_id").alias("cliente_id"), a_int("puntaje").alias("puntaje"),
                F.trim("comentario").alias("comentario"))
        .filter(F.col("puntaje").between(1, 5))
        .dropDuplicates(["pedido_id", "producto_id"])
        .join(pedidos_ok, "pedido_id", "left_semi")
        .join(productos_ok, "producto_id", "left_semi"),
        "silver_reviews")


filas = []
for p in ["clientes", "productos", "pedidos", "detalle_pedidos", "reviews"]:
    n_bronze, n_silver = tabla(f"bronze_{p}").count(), tabla(f"silver_{p}").count()
    filas.append((p, n_bronze, n_silver, n_bronze - n_silver,
                  round(100.0 * (n_bronze - n_silver) / max(n_bronze, 1), 2)))

display(spark.createDataFrame(filas, "tabla string, filas_bronze int, filas_silver int, descartadas int, pct_descartado double"))


# COMMAND ----------

errores = []


def verificar(ok, mensaje):
    print("✅" if ok else "❌", mensaje)
    if not ok:
        errores.append(mensaje)


for t, llave in [("silver_clientes", ["cliente_id"]), ("silver_clientes", ["email"]), ("silver_productos", ["producto_id"]),
                 ("silver_pedidos", ["pedido_id"]), ("silver_detalle_pedidos", ["pedido_id", "producto_id"]),
                 ("silver_reviews", ["pedido_id", "producto_id"])]:
    df = tabla(t)
    verificar(df.count() > 0 and df.count() == df.dropDuplicates(llave).count(), f"{t}: no vacía y llave única {llave}")

verificar(tabla("silver_pedidos").join(tabla("silver_clientes"), "cliente_id", "left_anti").count() == 0,
          "pedidos → clientes sin huérfanos")
verificar(tabla("silver_detalle_pedidos").join(tabla("silver_pedidos"), "pedido_id", "left_anti").count() == 0,
          "detalle → pedidos sin huérfanos")
verificar(tabla("silver_detalle_pedidos").join(tabla("silver_productos"), "producto_id", "left_anti").count() == 0,
          "detalle → productos sin huérfanos")
verificar(tabla("silver_reviews").join(tabla("silver_pedidos"), "pedido_id", "left_anti").count() == 0,
          "reviews → pedidos sin huérfanos")

if errores:
    raise Exception(f"Validaciones fallidas: {errores}")
print("\nCapa silver validada correctamente.")