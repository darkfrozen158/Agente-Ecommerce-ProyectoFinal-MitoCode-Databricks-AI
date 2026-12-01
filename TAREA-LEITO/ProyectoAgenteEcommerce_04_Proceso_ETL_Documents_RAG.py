# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %pip install -q databricks-vectorsearch==0.81 databricks-sdk==0.157.0 "mlflow[databricks]==3.17.2"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("CATALOG", "", "Catalog (vacío = automático)")
dbutils.widgets.text("SCHEMA", "proyecto_ecommerce", "Schema")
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
FQ = f"{CATALOG}.{SCHEMA}"                                   # prefijo de tablas, funciones y modelo

VOLUMEN_DOCS = f"/Volumes/{CATALOG}/{SCHEMA}/volumen_data/documents/"      # PDFs fuente del RAG
VS_ENDPOINT = "proyecto_ecommerce_vs"                              # endpoint de Vector Search
VS_INDEX = f"{FQ}.chunks_ecommerce_idx"                            # índice sobre los chunks
LAKEBASE_PROJECT = "proyecto-ecommerce"                            # proyecto de Lakebase Autoscaling
LAKEBASE_BRANCH = "production"
UC_MODEL = f"{FQ}.agente_ecommerce"                                # el agente en Unity Catalog
ENDPOINT = "agente_ecommerce_endpoint"                             # endpoint de Model Serving
APP_NAME = "ywap-ecommerce"                                        # Databricks App
EXPERIMENT = f"/Shared/{SCHEMA}"                              # experimento de MLflow del proyecto

# Los PDFs están en español: un modelo de embeddings multilingüe recupera mejor que uno solo en inglés.
dbutils.widgets.text("EMBEDDING", "", "Modelo de embeddings (vacío = automático)")
EMBEDDING = resolver_embedding(dbutils.widgets.get("EMBEDDING"))

print("Volume    :", VOLUMEN_DOCS)
print("Índice    :", VS_INDEX, "en", VS_ENDPOINT)
print("Embeddings:", EMBEDDING)

# COMMAND ----------

# DBTITLE 1,Subir PDFs al volumen
import shutil
from pathlib import Path

preparar_esquema(spark, CATALOG, SCHEMA)          # crea esquema, volume y carpeta si faltan
pdfs = sorted(Path(f"/Workspace{RAIZ}/pdfs_fuente").glob("*.pdf"))
assert pdfs, "No encontré PDFs en pdfs_fuente/: sube la carpeta completa del proyecto."
for pdf in pdfs:
    shutil.copy2(pdf, f"{VOLUMEN_DOCS}/{pdf.name}")
    print("📄", pdf.name)
display(dbutils.fs.ls(VOLUMEN_DOCS))

# COMMAND ----------

# DBTITLE 1,Crear job de ingesta con trigger de archivos
import os

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

w = WorkspaceClient()
carpeta = RAIZ
JOB_NAME = "proyecto_ecommerce_ingesta_documentos"
parametros = {"catalog": CATALOG, "schema": SCHEMA}
etapas = ["1_parseo_documentos", "2_metadata", "3_chunks"]

config = dict(
    name=JOB_NAME,
    tasks=[jobs.Task(task_key=etapa,
                     depends_on=[jobs.TaskDependency(task_key=etapas[i - 1])] if i else None,
                     notebook_task=jobs.NotebookTask(notebook_path=f"{carpeta}/src/{etapa}", base_parameters=parametros))
           for i, etapa in enumerate(etapas)],
    # Corre solo cuando llega un archivo al volumen. Espera 60 s de calma por si subes varios PDFs seguidos.
    trigger=jobs.TriggerSettings(
        pause_status=jobs.PauseStatus.UNPAUSED,
        file_arrival=jobs.FileArrivalTriggerConfiguration(url=VOLUMEN_DOCS, wait_after_last_change_seconds=60,
                                                          min_time_between_triggers_seconds=60),
    ),
    max_concurrent_runs=1,
    tags={"proyecto": "ecommerce_ywap"},
)

job_id = crear_o_actualizar_job(w, config)      # serverless; si no hay, un job cluster elegido para tu nube
print(f"{w.config.host}/jobs/{job_id}")

# COMMAND ----------

# DBTITLE 1,Correr job y verificar tablas
corrida = correr_job(w, job_id, config)
print("Resultado:", corrida.state.result_state.value)
display(spark.table(f"{FQ}.documentos_ecommerce").drop("contenido"))
display(spark.sql(f"SELECT file_id, COUNT(*) AS chunks FROM {FQ}.chunks_ecommerce GROUP BY file_id"))

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient(disable_notice=True)

if VS_ENDPOINT not in [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]:
    vsc.create_endpoint_and_wait(name=VS_ENDPOINT, endpoint_type="STANDARD")
print("Endpoint listo:", VS_ENDPOINT)

if VS_INDEX not in [i["name"] for i in vsc.list_indexes(VS_ENDPOINT).get("vector_indexes", [])]:
    vsc.create_delta_sync_index_and_wait(
        endpoint_name=VS_ENDPOINT, index_name=VS_INDEX, source_table_name=f"{FQ}.chunks_ecommerce",
        pipeline_type="TRIGGERED", primary_key="chunk_id",
        embedding_source_column="chunk_to_embed", embedding_model_endpoint_name=EMBEDDING)
    print("Índice creado:", VS_INDEX)
else:
    vsc.get_index(VS_ENDPOINT, VS_INDEX).sync()
    print("El índice ya existía: sincronización lanzada con los chunks actuales")

# COMMAND ----------

import mlflow
from mlflow.entities import SpanType

indice = vsc.get_index(VS_ENDPOINT, VS_INDEX)


@mlflow.trace(name="buscar_politicas", span_type=SpanType.RETRIEVER)
def buscar_politicas(consulta: str, k: int = 4) -> list[dict]:
    # Devuelve documentos con page_content + metadata: el formato que leen los jueces de retrieval de MLflow.
    resultado = indice.similarity_search(query_text=consulta, num_results=k, query_type="HYBRID",
                                         columns=["chunk_id", "file_id", "tipo_documento", "chunk_to_retrieve"])
    columnas = [c["name"] for c in resultado["manifest"]["columns"]]
    filas = [dict(zip(columnas, fila)) for fila in resultado["result"]["data_array"]]
    return [{"page_content": f["chunk_to_retrieve"],
             "metadata": {"doc_uri": f["file_id"], "chunk_id": f["chunk_id"], "tipo": f["tipo_documento"]}}
            for f in filas]


for doc in buscar_politicas("¿Con Cual es el alcance de las politicas de los pedidos?"):
    print(f"📄 {doc['metadata']['doc_uri']}\n   {doc['page_content'][:220]}…\n")