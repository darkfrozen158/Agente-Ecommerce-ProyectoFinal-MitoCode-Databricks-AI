# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
dbutils.widgets.text("catalog", "", "Catalog (vacío = automático)")
dbutils.widgets.text("schema", "proyecto_ecommerce")
dbutils.widgets.text("dias_ventana", "90")       # ventana de ventas para evaluar_reposicion_stock
dbutils.widgets.text("lead_time_dias", "15")     # días de reposición del proveedor (supuesto por defecto)

# --- Portabilidad: la carpeta del proyecto se detecta sola (sin rutas de usuario fijas) y se importan los helpers.
import os
import sys

_ruta_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
RAIZ = os.path.dirname(_ruta_nb)                          # carpeta del proyecto
RAIZ = RAIZ[len("/Workspace"):] if RAIZ.startswith("/Workspace") else RAIZ      # formato que piden los Jobs: /Users/...
sys.path.insert(0, "/Workspace" + RAIZ)
from proyecto_entorno import (crear_o_actualizar_job, correr_job, guardar_config, lakebase_disponible, preparar_esquema,
                              resolver_catalogo, resolver_embedding, resolver_llm, resolver_warehouse)
CATALOG = resolver_catalogo(spark, dbutils.widgets.get("catalog"))
SCHEMA = dbutils.widgets.get("schema").strip()
DIAS_VENTANA = int(dbutils.widgets.get("dias_ventana"))
LEAD_TIME_DIAS = int(dbutils.widgets.get("lead_time_dias"))
FQ = f"{CATALOG}.{SCHEMA}"


# COMMAND ----------

FUNCIONES = {

    # 1) Lista de pedidos del cliente, con filtro opcional por estado
    "mis_pedidos": """
CREATE OR REPLACE FUNCTION {fq}.mis_pedidos(
  email_usuario STRING COMMENT 'Email del cliente',
  estado_filtro STRING DEFAULT NULL COMMENT 'Opcional: pendiente, enviado, entregado o cancelado. NULL = todos')
RETURNS TABLE (pedido_id INT, fecha_pedido DATE, estado STRING, total DECIMAL(12,2), items BIGINT)
COMMENT 'Pedidos del cliente, del más reciente al más antiguo (máx. 20), con filtro opcional por estado. Usar para: mis pedidos, qué compré, dónde está mi pedido, mis pedidos pendientes/cancelados.'
RETURN SELECT p.pedido_id, p.fecha_pedido, p.estado, p.total, count(d.producto_id) AS items
       FROM {fq}.gold_pedidos p
       JOIN {fq}.gold_clientes c ON c.cliente_id = p.cliente_id
       LEFT JOIN {fq}.gold_detalle_pedidos d ON d.pedido_id = p.pedido_id
       WHERE c.email = lower(trim(email_usuario))
         AND (estado_filtro IS NULL OR p.estado = lower(trim(estado_filtro)))
       GROUP BY p.pedido_id, p.fecha_pedido, p.estado, p.total
       ORDER BY p.fecha_pedido DESC, p.pedido_id DESC
       LIMIT 20""",

    # 2) Detalle de un pedido (valida que el pedido pertenezca al cliente)
    "detalle_pedido": """
CREATE OR REPLACE FUNCTION {fq}.detalle_pedido(
  email_usuario STRING COMMENT 'Email del cliente',
  id_pedido INT COMMENT 'Número del pedido a consultar')
RETURNS TABLE (pedido_id INT, estado STRING, fecha_pedido DATE, producto_id INT, producto STRING, categoria STRING,
               cantidad INT, precio_unitario DECIMAL(10,2), subtotal DECIMAL(12,2))
COMMENT 'Productos, cantidades y precios de un pedido del cliente. Solo devuelve el pedido si pertenece al email indicado. Incluye producto_id (necesario para registrar devoluciones). Usar para: qué incluía mi pedido 123, detalle de mi compra.'
RETURN SELECT p.pedido_id, p.estado, p.fecha_pedido, pr.producto_id, pr.nombre AS producto, pr.categoria,
              d.cantidad, d.precio_unitario, d.subtotal
       FROM {fq}.gold_pedidos p
       JOIN {fq}.gold_clientes c ON c.cliente_id = p.cliente_id
       JOIN {fq}.gold_detalle_pedidos d ON d.pedido_id = p.pedido_id
       JOIN {fq}.gold_productos pr ON pr.producto_id = d.producto_id
       WHERE c.email = lower(trim(email_usuario)) AND p.pedido_id = id_pedido
       ORDER BY d.subtotal DESC""",

    # 3) Búsqueda de catálogo con rating promedio
    "buscar_productos": """
CREATE OR REPLACE FUNCTION {fq}.buscar_productos(
  categoria_filtro STRING DEFAULT NULL COMMENT 'Opcional: Ropa, Electrónica, Juguetes, Libros, Hogar o Deportes (acepta sin tilde)',
  precio_max DOUBLE DEFAULT NULL COMMENT 'Opcional: precio máximo en soles',
  solo_con_stock BOOLEAN DEFAULT TRUE COMMENT 'TRUE = solo productos con stock disponible')
RETURNS TABLE (producto_id INT, producto STRING, categoria STRING, precio DECIMAL(10,2),
               stock INT, puntaje_promedio DOUBLE, num_reviews BIGINT)
COMMENT 'Busca productos del catálogo por categoría, precio máximo y disponibilidad, con su puntaje promedio. Devuelve máx. 15, ordenados por puntaje. Usar para: recomiéndame algo de Hogar, productos baratos de Electrónica, qué hay disponible.'
RETURN SELECT p.producto_id, p.nombre AS producto, p.categoria, p.precio, p.stock,
              round(avg(r.puntaje), 2) AS puntaje_promedio, count(r.puntaje) AS num_reviews
       FROM {fq}.gold_productos p
       LEFT JOIN {fq}.gold_reviews r ON r.producto_id = p.producto_id
       WHERE (categoria_filtro IS NULL
              OR translate(lower(p.categoria), 'áéíóú', 'aeiou') = translate(lower(trim(categoria_filtro)), 'áéíóú', 'aeiou'))
         AND (precio_max IS NULL OR p.precio <= precio_max)
         AND (NOT coalesce(solo_con_stock, TRUE) OR p.stock > 0)
       GROUP BY p.producto_id, p.nombre, p.categoria, p.precio, p.stock
       ORDER BY puntaje_promedio DESC NULLS LAST, num_reviews DESC
       LIMIT 15""",

    # 4) Resumen de compras del cliente (perfil + gasto)
    "mi_resumen_compras": """
CREATE OR REPLACE FUNCTION {fq}.mi_resumen_compras(
  email_usuario STRING COMMENT 'Email del cliente')
RETURNS TABLE (nombre STRING, ciudad STRING, segmento STRING, pedidos_validos BIGINT,
               total_gastado DECIMAL(14,2), ticket_promedio DOUBLE,
               ultima_compra DATE, categoria_favorita STRING)
COMMENT 'Resumen del cliente: segmento, nº de pedidos (excluye cancelados), total gastado, ticket promedio, última compra y categoría favorita. Usar para: cuánto he gastado, soy cliente VIP, qué suelo comprar.'
RETURN WITH cli AS (
         SELECT cliente_id, nombre, ciudad, segmento FROM {fq}.gold_clientes
         WHERE email = lower(trim(email_usuario))),
       ped AS (
         SELECT p.pedido_id, p.cliente_id, p.fecha_pedido, p.total
         FROM {fq}.gold_pedidos p JOIN cli ON cli.cliente_id = p.cliente_id
         WHERE p.estado <> 'cancelado'),
       fav AS (
         SELECT pr.categoria
         FROM ped JOIN {fq}.gold_detalle_pedidos d ON d.pedido_id = ped.pedido_id
                  JOIN {fq}.gold_productos pr ON pr.producto_id = d.producto_id
         GROUP BY pr.categoria ORDER BY sum(d.subtotal) DESC LIMIT 1)
       SELECT c.nombre, c.ciudad, c.segmento,
              count(ped.pedido_id) AS pedidos_validos,
              CAST(coalesce(sum(ped.total), 0) AS DECIMAL(14,2)) AS total_gastado,
              round(avg(ped.total), 2) AS ticket_promedio,
              max(ped.fecha_pedido) AS ultima_compra,
              (SELECT categoria FROM fav) AS categoria_favorita
       FROM cli c LEFT JOIN ped ON ped.cliente_id = c.cliente_id
       GROUP BY c.nombre, c.ciudad, c.segmento""",

    # 5) Reputación de un producto a partir de reviews
    "reputacion_producto": """
CREATE OR REPLACE FUNCTION {fq}.reputacion_producto(
  id_producto INT COMMENT 'ID del producto')
RETURNS TABLE (producto_id INT, producto STRING, categoria STRING, precio DECIMAL(10,2),
               num_reviews BIGINT, puntaje_promedio DOUBLE, pct_positivas DOUBLE, pct_negativas DOUBLE)
COMMENT 'Reputación de un producto según reviews: nº de reseñas, puntaje promedio, % positivas (4-5 estrellas) y % negativas (1-2). Usar para: qué tan bueno es el producto 25, vale la pena comprarlo, opiniones de otros clientes.'
RETURN SELECT p.producto_id, p.nombre AS producto, p.categoria, p.precio,
              count(r.puntaje) AS num_reviews,
              round(avg(r.puntaje), 2) AS puntaje_promedio,
              round(100 * avg(CASE WHEN r.puntaje >= 4 THEN 1.0 ELSE 0.0 END), 1) AS pct_positivas,
              round(100 * avg(CASE WHEN r.puntaje <= 2 THEN 1.0 ELSE 0.0 END), 1) AS pct_negativas
       FROM {fq}.gold_productos p
       LEFT JOIN {fq}.gold_reviews r ON r.producto_id = p.producto_id
       WHERE p.producto_id = id_producto
       GROUP BY p.producto_id, p.nombre, p.categoria, p.precio""",
}

# COMMAND ----------

# MAGIC %md ## 3. Despliegue

# COMMAND ----------

for name, sql in FUNCIONES.items():
    spark.sql(sql.format(fq=FQ))
    print(f"✅ función {name}")

# COMMAND ----------

# MAGIC %md ## 4. Pruebas rápidas

# COMMAND ----------

email = spark.sql(f"SELECT email FROM {FQ}.gold_clientes WHERE cliente_id = 1").first()[0]

display(spark.sql(f"SELECT * FROM {FQ}.mis_pedidos('{email}')"))
display(spark.sql(f"SELECT * FROM {FQ}.mis_pedidos('{email}', 'entregado')"))
display(spark.sql(f"SELECT * FROM {FQ}.detalle_pedido('{email}', 2)"))
display(spark.sql(f"SELECT * FROM {FQ}.buscar_productos('electronica', 1500, TRUE)"))
display(spark.sql(f"SELECT * FROM {FQ}.mi_resumen_compras('{email}')"))
display(spark.sql(f"SELECT * FROM {FQ}.reputacion_producto(59)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Uso como tools en el agente
# MAGIC ```python
# MAGIC from databricks_langchain import UCFunctionToolkit
# MAGIC toolkit = UCFunctionToolkit(function_names=[f"{FQ}.{n}" for n in FUNCIONES])
# MAGIC tools = toolkit.tools
# MAGIC ```