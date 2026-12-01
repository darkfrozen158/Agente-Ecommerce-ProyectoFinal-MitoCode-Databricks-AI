# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(135deg,#3B82D4,#163254);padding:32px 34px;border-radius:16px;color:white;font-family:system-ui,sans-serif;">
# MAGIC   <h1 style="margin:0;color:#fff;font-size:2em;">Sesión 8 · Reto — Setup de datos</h1>
# MAGIC   <h2 style="margin:10px 0 0 0;color:#fff;font-weight:500;font-size:1.25em;">Asistente de atención al cliente de YWAP Store</h2>
# MAGIC   <p style="font-size:16px;margin:16px 0 0 0;color:#BDD4F0;">Faker &middot; Tú como cliente &middot; 5 tablas bronze</p>
# MAGIC   <p style="font-size:14px;margin:10px 0 0 0;color:#BDD4F0;"><b>Instructor:</b> Yersy Aliaga &middot; MitoCode</p>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <h2 style="color:#163254;border-bottom:3px solid #3EB1E5;padding-bottom:6px;">🛒 El punto de partida</h2>
# MAGIC
# MAGIC <p style="color:#1A1A2E;">Lo único que te damos armado: cinco tablas <code>bronze_*</code> de una tienda en línea, con <b>tu usuario como cliente 1</b>. Todo lo demás lo construyes tú, siguiendo el proyecto de referencia de RRHH.</p>
# MAGIC
# MAGIC <table style="width:100%;border-collapse:collapse;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;">
# MAGIC <tr style="background:#3B82D4;color:white;"><th style="padding:10px 12px;text-align:left;">Tabla</th><th style="padding:10px 12px;text-align:left;">Contenido</th></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>bronze_clientes</code></td><td style="padding:8px 12px;text-align:left;vertical-align:top;">1500 clientes: nombre, email, ciudad, fecha de registro y segmento (Nuevo, Recurrente, VIP)</td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>bronze_productos</code></td><td style="padding:8px 12px;text-align:left;vertical-align:top;">100 productos: nombre, categoría, precio y stock</td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>bronze_pedidos</code></td><td style="padding:8px 12px;text-align:left;vertical-align:top;">~9000 pedidos: cliente, fecha, estado y total</td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>bronze_detalle_pedidos</code></td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Cada línea de cada pedido: producto, cantidad y precio unitario</td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>bronze_reviews</code></td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Reseñas de pedidos entregados: puntaje de 1 a 5 y comentario</td></tr>
# MAGIC </table>
# MAGIC
# MAGIC <details style="border:1px solid #C9DDF2;border-radius:8px;background:#FFFFFF;margin:12px 0;">
# MAGIC <summary style="cursor:pointer;padding:10px 14px;background:#F2F8FE;border-radius:8px;color:#163254;font-weight:600;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;">🧑 Tus datos fijos <span style="font-weight:400;color:#6B7280;font-size:13px;">(clic para ver)</span></summary>
# MAGIC <div style="padding:12px 18px;color:#1A1A2E;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;line-height:1.5;"><ul style="color:#1A1A2E;line-height:1.55;">
# MAGIC <li style="margin:4px 0;">Pedido 1 del 20 de octubre de 2026: <b>enviado</b>, todavía no llega.</li>
# MAGIC <li style="margin:4px 0;">Pedido 2 del 2 de septiembre de 2026: <b>entregado</b>.</li>
# MAGIC <li style="margin:4px 0;">Segmento VIP, en Lima.</li>
# MAGIC </ul></div>
# MAGIC </details>

# COMMAND ----------

# MAGIC %pip install -q faker==40.44.0
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("CATALOG", "", "Catalog (vacío = automático)")
dbutils.widgets.text("SCHEMA", "proyecto_ecommerce", "Schema")
dbutils.widgets.text("NOMBRE", "", "Tu nombre (vacío = desde tu email)")
# --- Portabilidad: la carpeta del proyecto se detecta sola (sin rutas de usuario fijas) y se importan los helpers.
import os
import sys

_ruta_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
RAIZ = os.path.dirname(_ruta_nb)                          # carpeta del proyecto
RAIZ = RAIZ[len("/Workspace"):] if RAIZ.startswith("/Workspace") else RAIZ      # formato que piden los Jobs: /Users/...
sys.path.insert(0, "/Workspace" + RAIZ)
from proyecto_entorno import (crear_o_actualizar_job, correr_job, guardar_config, lakebase_disponible, preparar_esquema,
                              resolver_catalogo, resolver_embedding, resolver_llm, resolver_warehouse)
CATALOG = resolver_catalogo(spark, dbutils.widgets.get("CATALOG"))
SCHEMA = dbutils.widgets.get("SCHEMA").strip()
FQ = f"{CATALOG}.{SCHEMA}"
MI_EMAIL = spark.sql("SELECT current_user()").first()[0]
NOMBRE = dbutils.widgets.get("NOMBRE").strip() or " ".join(
    parte.capitalize() for parte in MI_EMAIL.split("@")[0].replace("_", ".").split(".") if parte)
preparar_esquema(spark, CATALOG, SCHEMA)        # esquema + volume de los PDFs
print(f"Schema    : {FQ}")
print(f"Tú (id=1) : {NOMBRE} · {MI_EMAIL}")

# COMMAND ----------

import random
from datetime import date, timedelta

import pandas as pd
from faker import Faker

random.seed(7)
Faker.seed(7)
fake = Faker("es_ES")

N_CLIENTES, N_PRODUCTOS = 1500, 100
INICIO, FIN = date(2025, 1, 1), date(2026, 12, 31)
CATEGORIAS = {"Electrónica": (80, 3500), "Hogar": (20, 800), "Ropa": (15, 350), "Deportes": (25, 600),
              "Libros": (10, 120), "Juguetes": (15, 300)}


def fecha_entre(a, b):
    return a + timedelta(days=random.randint(0, (b - a).days))


# El cliente 1 eres tú: así tu agente sabrá quién pregunta cuando abras tu App.
clientes = [{"cliente_id": 1, "nombre": NOMBRE, "email": MI_EMAIL, "ciudad": "Lima",
             "fecha_registro": "2024-03-10", "segmento": "VIP"}]
for cliente_id in range(2, N_CLIENTES + 1):
    clientes.append({"cliente_id": cliente_id, "nombre": fake.name(), "email": fake.unique.email(),
                     "ciudad": random.choice(["Lima", "Arequipa", "Trujillo", "Cusco", "Piura", "Chiclayo"]),
                     "fecha_registro": fecha_entre(date(2022, 1, 1), date(2026, 6, 1)).isoformat(),
                     "segmento": random.choices(["Nuevo", "Recurrente", "VIP"], weights=[0.5, 0.35, 0.15])[0]})

productos = []
for producto_id in range(1, N_PRODUCTOS + 1):
    categoria = random.choice(list(CATEGORIAS))
    minimo, maximo = CATEGORIAS[categoria]
    productos.append({"producto_id": producto_id, "nombre": f"{categoria} {fake.word().capitalize()} {producto_id}",
                      "categoria": categoria, "precio": round(random.uniform(minimo, maximo), 2),
                      "stock": random.randint(0, 200)})
precio = {p["producto_id"]: p["precio"] for p in productos}

# Tus pedidos son fijos, para que tus casos de evaluación sean verificables.
pedidos = [{"pedido_id": 1, "cliente_id": 1, "fecha_pedido": "2026-10-20", "estado": "enviado"},
           {"pedido_id": 2, "cliente_id": 1, "fecha_pedido": "2026-09-02", "estado": "entregado"}]
for pedido_id in range(3, N_CLIENTES * 6):
    pedidos.append({"pedido_id": pedido_id, "cliente_id": random.randint(2, N_CLIENTES),
                    "fecha_pedido": fecha_entre(INICIO, FIN).isoformat(),
                    "estado": random.choices(["pendiente", "enviado", "entregado", "cancelado"],
                                             weights=[0.10, 0.15, 0.65, 0.10])[0]})

detalle, reviews = [], []
for p in pedidos:
    for producto_id in random.sample(range(1, N_PRODUCTOS + 1), random.randint(1, 4)):
        detalle.append({"pedido_id": p["pedido_id"], "producto_id": producto_id, "cantidad": random.randint(1, 3),
                        "precio_unitario": precio[producto_id]})
        if p["estado"] == "entregado" and random.random() < 0.4:
            puntaje = random.choices([1, 2, 3, 4, 5], weights=[0.05, 0.08, 0.17, 0.35, 0.35])[0]
            reviews.append({"pedido_id": p["pedido_id"], "producto_id": producto_id, "cliente_id": p["cliente_id"],
                            "puntaje": puntaje, "comentario": fake.sentence(nb_words=10)})

total = {}
for d in detalle:
    total[d["pedido_id"]] = total.get(d["pedido_id"], 0) + d["cantidad"] * d["precio_unitario"]
for p in pedidos:
    p["total"] = round(total[p["pedido_id"]], 2)

bronze = {"bronze_clientes": clientes, "bronze_productos": productos, "bronze_pedidos": pedidos,
          "bronze_detalle_pedidos": detalle, "bronze_reviews": reviews}
for nombre, filas in bronze.items():
    spark.createDataFrame(pd.DataFrame(filas)).write.mode("overwrite").option("overwriteSchema", "true") \
        .saveAsTable(f"{FQ}.{nombre}")
    print(f"✅ {nombre:<24} {len(filas):>6} filas")

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <div style="background:#F2F8FE;border-radius:10px;padding:18px 22px;border-top:5px solid #3EB1E5;margin:18px 0;">
# MAGIC <strong style="color:#163254;font-size:1.05em;">➡️ Siguiente paso</strong>
# MAGIC <ul style="margin:10px 0 0 0;color:#1A1A2E;">
# MAGIC <li>Lee <code>Sesion_08_Reto_01_Guia_y_Rubrica</code>: qué construir, qué entregar y cómo se califica.</li>
# MAGIC <li>Los PDFs de tu RAG están en la carpeta <code>pdfs_fuente/</code> del reto.</li>
# MAGIC </ul>
# MAGIC </div>