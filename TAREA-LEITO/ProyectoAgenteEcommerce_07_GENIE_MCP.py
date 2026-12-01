# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# mcp fijado en 1.x: con mcp 2.x, databricks-mcp abre la conexión sin timeout propio (5 s) y Genie tarda más.
%pip install -q databricks-sdk==0.157.0 databricks-mcp==0.9.2 mcp==1.30.0
dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC # Proyecto E-COMMERCE · Genie Space
# MAGIC Crea (o actualiza) un **Genie space** sobre las tablas gold del e-commerce para preguntas **analíticas** en lenguaje natural.
# MAGIC
# MAGIC | Herramienta del agente | Para qué |
# MAGIC |---|---|
# MAGIC | **Funciones UC** (SQL y Python) | Acciones puntuales y personales: mis pedidos, precio con descuento, fecha de entrega… |
# MAGIC | **Genie** (este notebook) | Análisis agregados: ingresos por mes, ranking de categorías, productos con poco stock… |
# MAGIC
# MAGIC **Requisitos:** haber ejecutado el notebook GOLD, y que quien use el space tenga `SELECT` sobre las tablas gold y `CAN USE` sobre el SQL warehouse.

# COMMAND ----------

# MAGIC %pip install -U databricks-sdk --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catalog (vacío = automático)")
dbutils.widgets.text("schema", "proyecto_ecommerce")
dbutils.widgets.text("warehouse_id", "")      # opcional: vacío = el primer SQL warehouse serverless (o el primero disponible)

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
FQ = f"{CATALOG}.{SCHEMA}"

# COMMAND ----------

import json

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
TITULO = "Analítica E-COMMERCE"

warehouse_id = resolver_warehouse(w, dbutils.widgets.get("warehouse_id"))   # serverless si hay; si no, uno disponible o lo crea
T = lambda nombre: f"{FQ}.{nombre}"


def ids(prefijo, n):
    """IDs de 32 caracteres hex, ordenados: el API exige que cada lista venga ordenada por id."""
    return [f"{prefijo}{i:031d}" for i in range(1, n + 1)]


# COMMAND ----------

# MAGIC %md ## 1. Definición del space
# MAGIC Preguntas sugeridas, SQL de ejemplo (enseñan a Genie las reglas del negocio), relaciones entre tablas e instrucciones.

# COMMAND ----------

preguntas = ["¿Cuáles fueron los ingresos por mes en 2026?",
             "¿Qué categoría genera más ingresos?",
             "¿Cuál es el ticket promedio por ciudad?",
             "¿Qué productos tienen mejor puntaje con al menos 5 reseñas?",
             "¿Cuántos clientes hay por nivel (VIP, Recurrente, Nuevo)?",
             "¿Qué productos tienen menos de 45 días de cobertura de stock?"]

ejemplos = [
    ("Ingresos y pedidos por mes (sin cancelados)",
     f"SELECT mes, COUNT(*) AS pedidos, SUM(total) AS ingresos FROM {T('gold_pedidos')} "
     "WHERE estado <> 'cancelado' GROUP BY mes ORDER BY mes"),
    ("Categorías con más ingresos",
     f"SELECT categoria, ingresos, unidades, pedidos, puntaje_promedio FROM {T('gold_ventas_categoria')} "
     "ORDER BY ingresos DESC"),
    ("Ticket promedio por ciudad",
     f"SELECT c.ciudad, COUNT(*) AS pedidos, ROUND(AVG(p.total), 2) AS ticket_promedio FROM {T('gold_pedidos')} p "
     f"JOIN {T('gold_clientes')} c ON p.cliente_id = c.cliente_id WHERE p.estado <> 'cancelado' "
     "GROUP BY c.ciudad ORDER BY ticket_promedio DESC"),
    ("Productos mejor valorados con mínimo de reseñas",
     f"SELECT p.nombre AS producto, p.categoria, COUNT(*) AS num_reviews, ROUND(AVG(r.puntaje), 2) AS puntaje_promedio "
     f"FROM {T('gold_reviews')} r JOIN {T('gold_productos')} p ON r.producto_id = p.producto_id "
     "GROUP BY p.nombre, p.categoria HAVING COUNT(*) >= 5 ORDER BY puntaje_promedio DESC, num_reviews DESC LIMIT 10"),
    ("Clientes por nivel de compra",
     f"SELECT nivel_calculado, COUNT(*) AS clientes, ROUND(AVG(total_gastado), 2) AS gasto_promedio "
     f"FROM {T('gold_clientes_resumen')} GROUP BY nivel_calculado ORDER BY clientes DESC"),
    ("Productos con poca cobertura de stock",
     f"SELECT producto, categoria, stock, unidades_vendidas, "
     f"ROUND(stock / (unidades_vendidas / dias_periodo), 0) AS cobertura_dias FROM {T('gold_productos_inventario')} "
     "WHERE unidades_vendidas > 0 AND stock / (unidades_vendidas / dias_periodo) < 45 ORDER BY cobertura_dias"),
    ("Pedidos e ingresos por estado",
     f"SELECT estado, COUNT(*) AS pedidos, SUM(total) AS monto_total FROM {T('gold_pedidos')} "
     "GROUP BY estado ORDER BY pedidos DESC"),
]

# (tabla, tabla destino, columna de unión, tipo de relación)
RELACIONES = [
    ("gold_pedidos", "gold_clientes", "cliente_id", "MANY_TO_ONE"),
    ("gold_detalle_pedidos", "gold_pedidos", "pedido_id", "MANY_TO_ONE"),
    ("gold_detalle_pedidos", "gold_productos", "producto_id", "MANY_TO_ONE"),
    ("gold_reviews", "gold_pedidos", "pedido_id", "MANY_TO_ONE"),
    ("gold_reviews", "gold_productos", "producto_id", "MANY_TO_ONE"),
    ("gold_clientes_resumen", "gold_clientes", "cliente_id", "ONE_TO_ONE"),
    ("gold_productos_inventario", "gold_productos", "producto_id", "ONE_TO_ONE"),
]
uniones = [{"left": {"identifier": T(origen), "alias": origen}, "right": {"identifier": T(destino), "alias": destino},
            "sql": [f"`{origen}`.`{col}` = `{destino}`.`{col}`", f"--rt=FROM_RELATIONSHIP_TYPE_{tipo}--"]}
           for origen, destino, col, tipo in RELACIONES]

# Datos personales fuera del alcance de Genie (equivalente a excluir el DNI en RRHH)
PII = [{"column_name": "email", "exclude": True}, {"column_name": "nombre", "exclude": True}]

espacio = {
    "version": 2,
    "config": {"sample_questions": [{"id": i, "question": [q]} for i, q in zip(ids("1", len(preguntas)), preguntas)]},
    "data_sources": {"tables": sorted(
        [{"identifier": T("gold_clientes"), "column_configs": PII},
         {"identifier": T("gold_clientes_resumen"), "column_configs": PII}] +
        [{"identifier": T(t)} for t in ("gold_detalle_pedidos", "gold_pedidos", "gold_productos", "gold_productos_inventario",
                                        "gold_reviews", "gold_ventas_categoria", "gold_ventas_mensual")],
        key=lambda t: t["identifier"])},
    "instructions": {
        "text_instructions": [{"id": ids("3", 1)[0], "content": [
            "Responde preguntas analíticas sobre las ventas, clientes y productos de la tienda online: totales, promedios, rankings y tendencias.\n",
            "Los montos están en soles (S/). Los meses están en formato yyyy-MM y los datos van de 2025-01 a 2026-10.\n",
            "Los estados de pedido son: pendiente, enviado, entregado y cancelado. Para ingresos, ventas y ticket promedio EXCLUYE los pedidos cancelados (estado <> 'cancelado').\n",
            "Las reseñas (gold_reviews) tienen puntaje de 1 a 5: positivas son 4 o 5, negativas son 1 o 2. Al rankear productos por puntaje exige un mínimo de reseñas (por ejemplo 5).\n",
            "Para el nivel de compra de un cliente (VIP, Recurrente, Nuevo) usa gold_clientes_resumen.nivel_calculado; la columna segmento_original no refleja el comportamiento real de compra.\n",
            "Para stock, ritmo de venta y cobertura usa gold_productos_inventario: cobertura en días = stock / (unidades_vendidas / dias_periodo).\n",
            "No listes datos personales de un cliente puntual (nombre, email): agrupa por ciudad, nivel, categoría o mes.\n",
            "Responde en español."]}],
        "example_question_sqls": [{"id": i, "question": [q], "sql": [s]} for i, (q, s) in zip(ids("2", len(ejemplos)), ejemplos)],
        "join_specs": [dict(u, id=i) for i, u in zip(ids("4", len(uniones)), uniones)],
    },
}

# COMMAND ----------

# MAGIC %md ## 2. Crear o actualizar el space
# MAGIC Si ya existe un space con el mismo título se actualiza (el ID se mantiene); si no, se crea.

# COMMAND ----------

existente = next((s for s in (w.genie.list_spaces().spaces or []) if s.title == TITULO), None)
if existente:
    GENIE_SPACE_ID = existente.space_id
    w.genie.update_space(space_id=GENIE_SPACE_ID, serialized_space=json.dumps(espacio), warehouse_id=warehouse_id)
    print("Genie space actualizado:", GENIE_SPACE_ID)
else:
    GENIE_SPACE_ID = w.genie.create_space(warehouse_id=warehouse_id, serialized_space=json.dumps(espacio), title=TITULO,
                                          description="Preguntas analíticas sobre las tablas gold del e-commerce.").space_id
    print("Genie space creado:", GENIE_SPACE_ID)
print(f"{w.config.host}/genie/rooms/{GENIE_SPACE_ID}")

# COMMAND ----------

# MAGIC %md ## 3. Prueba rápida
# MAGIC Hace una pregunta al space por API y muestra la respuesta y el SQL que generó Genie.

# COMMAND ----------

PREGUNTA_PRUEBA = "¿Qué categoría genera más ingresos?"

try:
    mensaje = w.genie.start_conversation_and_wait(space_id=GENIE_SPACE_ID, content=PREGUNTA_PRUEBA)
    for adjunto in (mensaje.attachments or []):
        if adjunto.text:
            print("Respuesta:", adjunto.text.content)
        if adjunto.query:
            print("SQL generado:\n", adjunto.query.query)
except Exception as e:
    print("No se pudo consultar Genie:", str(e)[:300])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Conectar Genie al agente
# MAGIC El agente usa **Genie para analítica** y las **funciones UC para acciones puntuales**. Con `databricks-langchain`:
# MAGIC ```python
# MAGIC from databricks_langchain import UCFunctionToolkit
# MAGIC from databricks_langchain.genie import GenieAgent
# MAGIC
# MAGIC genie_tool = GenieAgent(genie_space_id=GENIE_SPACE_ID, genie_agent_name="analitica_ecommerce",
# MAGIC                         description="Responde preguntas analíticas: ingresos, ventas por categoría o ciudad, reseñas, "
# MAGIC                                     "niveles de clientes e inventario. No usar para datos de un cliente puntual.")
# MAGIC FUNCS = ["mis_pedidos", "detalle_pedido", "buscar_productos", "mi_resumen_compras", "reputacion_producto",
# MAGIC          "calcular_precio_final", "desglosar_igv", "estimar_fecha_entrega", "clasificar_cliente", "evaluar_reposicion_stock"]
# MAGIC uc_tools = UCFunctionToolkit(function_names=[f"{FQ}.{n}" for n in FUNCS]).tools
# MAGIC ```
# MAGIC En el prompt del agente conviene indicar: *"Para datos del cliente (pedidos, resumen, reseñas de un producto) usa las funciones; para totales, rankings o tendencias usa Genie."*

# COMMAND ----------

import json
import time

from databricks_mcp import DatabricksMCPClient


def preguntar_genie(cliente: DatabricksMCPClient, space_id: str, pregunta: str, espera_max: int = 120) -> dict:
    # El servidor MCP de Genie expone dos tools: una lanza la pregunta y la otra consulta si ya terminó.
    r = json.loads(cliente.call_tool(f"query_space_{space_id}", {"query": pregunta}).content[0].text)
    inicio = time.time()
    while r.get("status") not in ("COMPLETED", "FAILED", "CANCELLED") and time.time() - inicio < espera_max:
        time.sleep(3)
        r = json.loads(cliente.call_tool(f"poll_response_{space_id}",
                                         {"conversation_id": r["conversationId"], "message_id": r["messageId"]}).content[0].text)
    contenido = r.get("content", {})
    consultas = contenido.get("queryAttachments") or [{}]
    respuesta_sql = consultas[0].get("statement_response") or {}
    tabla = json.loads(respuesta_sql) if isinstance(respuesta_sql, str) else respuesta_sql
    columnas = [c["name"] for c in tabla.get("manifest", {}).get("schema", {}).get("columns", [])]
    filas = [[v.get("string_value") for v in fila.get("values", [])] for fila in tabla.get("result", {}).get("data_array", [])]
    return {"estado": r.get("status"), "respuesta": " ".join(contenido.get("textAttachments") or []),
            "sql": consultas[0].get("query", ""), "columnas": columnas, "filas": filas}

# COMMAND ----------

from concurrent.futures import ThreadPoolExecutor


def en_hilo(funcion, *args):
    # El cliente MCP síncrono usa asyncio.run(), que no se puede llamar desde el event loop del notebook.
    # En un hilo aparte no hay event loop: es el mismo camino que usará el agente en el endpoint.
    with ThreadPoolExecutor(max_workers=1) as hilo:
        return hilo.submit(funcion, *args).result()


genie_mcp = DatabricksMCPClient(server_url=f"{w.config.host}/api/2.0/mcp/genie/{GENIE_SPACE_ID}", workspace_client=w)
for t in en_hilo(genie_mcp.list_tools):
    print(f"🔧 {t.name}\n   {(t.description or '').splitlines()[0]}")
print("\nRecursos que habrá que declarar al registrar el agente:")
for r in en_hilo(genie_mcp.get_databricks_resources):
    print("  ", r.to_dict())

# COMMAND ----------

resultado = en_hilo(preguntar_genie, genie_mcp, GENIE_SPACE_ID, "¿Cuáles fueron los ingresos por mes en 2026?")
print("Estado   :", resultado["estado"])
print("Respuesta:", resultado["respuesta"])
print("\nSQL que escribió Genie:\n", resultado["sql"])
display(spark.createDataFrame(resultado["filas"], resultado["columnas"]) if resultado["filas"] else "sin filas")

# COMMAND ----------

# Guardamos el id para los notebooks siguientes (el agente lo recibe en su configuración).
spark.sql(f"CREATE TABLE IF NOT EXISTS {FQ}.config_proyecto_ecommerce (clave STRING, valor STRING)")
spark.sql(f"DELETE FROM {FQ}.config_proyecto_ecommerce WHERE clave IN ('genie_space_id', 'warehouse_id')")
spark.sql(f"INSERT INTO {FQ}.config_proyecto_ecommerce VALUES ('genie_space_id', '{GENIE_SPACE_ID}'), ('warehouse_id', '{warehouse_id}')")
display(spark.table(f"{FQ}.config_proyecto_ecommerce"))

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from workspace.proyecto_ecommerce.config_proyecto_ecommerce

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from workspace.proyecto_ecommerce.gold_productos_inventario