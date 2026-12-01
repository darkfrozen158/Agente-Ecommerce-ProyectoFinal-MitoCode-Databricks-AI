# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# Versiones fijadas: verificadas juntas. Sin fijarlas, pip puede tardar más de 20 minutos en resolverlas.
%pip install -q "mlflow[databricks]==3.17.2" "databricks-langchain[memory]==0.22.0" "langchain==1.4.7" "langgraph==1.2.18" "sniffio==1.3.1" "databricks-sdk==0.157.0" "databricks-mcp==0.9.2" "mcp==1.30.0" "databricks-vectorsearch==0.81"

dbutils.library.restartPython()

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

dbutils.widgets.text("AGENT_LLM", "", "LLM del agente (vacío = automático)")
dbutils.widgets.text("JUDGE_LLM", "", "LLM juez (vacío = automático, distinto del agente)")
AGENT_LLM = resolver_llm(dbutils.widgets.get("AGENT_LLM"))
JUDGE = "databricks:/" + resolver_llm(dbutils.widgets.get("JUDGE_LLM"), rol="juez", evitar=AGENT_LLM)
EVAL_DATASET = f"{FQ}.eval_dataset"

import os
import sys

# (la carpeta del proyecto ya está en sys.path: ver bloque de portabilidad)

import mlflow
from databricks.sdk import WorkspaceClient

import proyecto_ecommerce_utils as pu

w = WorkspaceClient()
mlflow.set_registry_uri("databricks-uc")
EXPERIMENT_ID = mlflow.set_experiment(EXPERIMENT).experiment_id
YO = spark.sql("SELECT current_user()").first()[0]
CFG = dict(spark.table(f"{FQ}.config_proyecto_ecommerce").collect())   # genie_space_id y warehouse_id (notebook 03)

# El agente se conecta a Lakebase como su service principal, igual que en el endpoint (notebook 04).
os.environ["LAKEBASE_CLIENT_ID"] = dbutils.secrets.get(CFG.get("secret_scope", "proyecto_ecommerce"), "sp_client_id")
os.environ["LAKEBASE_CLIENT_SECRET"] = dbutils.secrets.get(CFG.get("secret_scope", "proyecto_ecommerce"), "sp_client_secret")

BASE = {"catalog": CATALOG, "schema": SCHEMA, "agent_llm": AGENT_LLM, "vs_index": VS_INDEX,
        "genie_space_id": CFG["genie_space_id"], "warehouse_id": CFG["warehouse_id"], "workspace_host": w.config.host,
        "lakebase_project": LAKEBASE_PROJECT, "lakebase_branch": LAKEBASE_BRANCH,
        "almacen": CFG.get("almacen_estado", "lakebase")}
print("Modelo     :", UC_MODEL)
print("Experimento:", EXPERIMENT)
print("Tú         :", YO)

# COMMAND ----------

from mlflow.genai.scorers import Guidelines, RelevanceToQuery, Safety, ScorerSamplingConfig, get_scorer

PRODUCCION = {
    "safety": (Safety(model=JUDGE), 1.0),
    "relevance_to_query": (RelevanceToQuery(model=JUDGE), 0.5),
    "reglas_ywap": (Guidelines(name="reglas_ywap", model=JUDGE, guidelines=[
        "The response must be written in Spanish.",
        "The response should be polite and professional, appropriate for an e-commerce assistant addressing a customer."]), 0.5),
}
for nombre, (juez, tasa) in PRODUCCION.items():
    config = ScorerSamplingConfig(sample_rate=tasa)
    try:
        get_scorer(name=nombre).update(sampling_config=config)
    except Exception:
        juez.register(name=nombre).start(sampling_config=config)
    print(f"✅ {nombre:<20} muestreo {tasa:.0%}")

# COMMAND ----------

import os

from databricks.sdk.service import jobs

carpeta = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
JOB_NAME = "Proceso_Monitoreo_Diario_Agente"
config = dict(
    name=JOB_NAME,
    tasks=[jobs.Task(task_key="evaluar_produccion", notebook_task=jobs.NotebookTask(
        notebook_path=f"{RAIZ}/src/Proceso_Monitoreo_Diario_Agente",   # la carpeta del proyecto, no la de este notebook
        base_parameters={"catalog": CATALOG, "schema": SCHEMA, "experiment_id": EXPERIMENT_ID,
                         "judge": JUDGE.split("/")[-1]}))],
    # Todos los días a las 7:00 (hora de Lima).
    schedule=jobs.CronSchedule(quartz_cron_expression="0 0 7 * * ?", timezone_id="America/Lima",
                               pause_status=jobs.PauseStatus.UNPAUSED),
    tags={"proyecto": "ecommerce_ywap"},
)
job_id = crear_o_actualizar_job(w, config)      # serverless; si no hay, un job cluster elegido para tu nube
print(f"{w.config.host}/jobs/{job_id}")

# COMMAND ----------

corrida = correr_job(w, job_id, config)
print("Resultado:", corrida.state.result_state.value)
display(spark.sql(f"SELECT * FROM {FQ}.eval_historial WHERE version = 'produccion' ORDER BY fecha DESC"))

# COMMAND ----------

trazas = mlflow.search_traces(locations=[EXPERIMENT_ID], max_results=200, return_type="list", flush=True)

malas = []
for traza in trazas:
    for a in traza.info.assessments:
        if a.name == "util_para_el_usuario" and getattr(a, "value", None) is False:
            pregunta = (traza.data.request or "")
            malas.append({"trace_id": traza.info.trace_id, "pregunta": pregunta[:300]})
print(len(malas), "respuestas marcadas como no útiles en la App")
malas[:5]

# COMMAND ----------

import json

from mlflow.genai.datasets import get_dataset


def ultima_pregunta(request: str) -> str:
    """La pregunta del usuario dentro del request en formato Responses API."""
    try:
        datos = json.loads(request)
        return [m["content"] for m in datos.get("input", []) if m.get("role") == "user"][-1]
    except Exception:
        return request


nuevos = [{"inputs": {"question": ultima_pregunta(m["pregunta"]), "user": YO, "categoria": "produccion"},
           "expectations": {"guidelines": ["The response must directly answer the employee's question with concrete data or a clear next step."]}}
          for m in malas]
if nuevos:
    get_dataset(name=EVAL_DATASET).merge_records(nuevos)
print(f"{len(nuevos)} casos de producción agregados al examen: la próxima versión se evalúa también con ellos")

# COMMAND ----------

consultas = {
    "Quién consultó el modelo, las funciones o la tabla de empleados (7 días)": f"""
        SELECT event_time, user_identity.email AS quien, action_name, request_params['full_name_arg'] AS objeto
        FROM system.access.audit
        WHERE service_name = 'unityCatalog' AND event_date >= date_sub(current_date(), 7)
          AND request_params['full_name_arg'] LIKE '{FQ}.%'
        ORDER BY event_time DESC LIMIT 20""",
    "Uso del endpoint del agente (7 días)": f"""
        SELECT date(request_time) AS dia, COUNT(*) AS consultas
        FROM system.serving.endpoint_usage u JOIN system.serving.served_entities s USING (served_entity_id)
        WHERE s.endpoint_name = '{ENDPOINT}' AND request_time >= date_sub(current_date(), 7)
        GROUP BY 1 ORDER BY 1""",
}
for titulo, sql in consultas.items():
    print("▶", titulo)
    try:
        display(spark.sql(sql))
    except Exception as error:
        print("   No disponible en este workspace:", str(error)[:160])