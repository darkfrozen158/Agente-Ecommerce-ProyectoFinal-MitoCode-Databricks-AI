# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///


# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catalog (vacío = automático)")
dbutils.widgets.text("schema", "proyecto_ecommerce")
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
VOLUMEN = f"/Volumes/{CATALOG}/{SCHEMA}/volumen_data/documents"

# COMMAND ----------

import os

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

w = WorkspaceClient()
carpeta = RAIZ   # carpeta del proyecto: las etapas silver/gold están en src/
JOB_NAME = "proyecto_ecommerce_medallion"
BRONZE = ['bronze_clientes', 'bronze_detalle_pedidos', 'bronze_pedidos', 'bronze_productos', 'bronze_reviews']
parametros = {"catalog": CATALOG, "schema": SCHEMA}

config = dict(
    name=JOB_NAME,
    tasks=[
        jobs.Task(task_key="silver",
                  notebook_task=jobs.NotebookTask(notebook_path=f"{carpeta}/src/proceso_tablas_silver", base_parameters=parametros)),
        jobs.Task(task_key="gold", depends_on=[jobs.TaskDependency(task_key="silver")],
                  notebook_task=jobs.NotebookTask(notebook_path=f"{carpeta}/src/proceso_tablas_gold", base_parameters=parametros)),
    ],
    # Corre solo cuando cambia cualquiera de las tablas bronze (y como mucho una vez por minuto).
    trigger=jobs.TriggerSettings(
        pause_status=jobs.PauseStatus.UNPAUSED,
        table_update=jobs.TableUpdateTriggerConfiguration(
            table_names=[f"{FQ}.{t}" for t in BRONZE], condition=jobs.Condition.ANY_UPDATED,
            min_time_between_triggers_seconds=60),
    ),
    max_concurrent_runs=1,
    tags={"proyecto": "ecommerce_ywap"},
)

job_id = crear_o_actualizar_job(w, config)      # serverless; si no hay, un job cluster elegido para tu nube
print(f"{w.config.host}/jobs/{job_id}")

# COMMAND ----------

corrida = correr_job(w, job_id, config)
print("Resultado:", corrida.state.result_state.value)
print(f"{w.config.host}/jobs/{job_id}/runs/{corrida.run_id}")