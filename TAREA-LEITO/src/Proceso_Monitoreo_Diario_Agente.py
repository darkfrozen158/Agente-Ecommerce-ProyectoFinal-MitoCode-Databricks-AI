# Databricks notebook source
# MAGIC %pip install -q "mlflow[databricks]==3.17.2" "databricks-langchain[memory]==0.22.0" "langchain==1.4.7" "langgraph==1.2.18" "sniffio==1.3.1" "databricks-sdk==0.157.0" "databricks-mcp==0.9.2" "mcp==1.30.0" "databricks-vectorsearch==0.81"
# MAGIC

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Monitoreo diario del agente
# Monitoreo propio: evalúa las trazas de producción del último día con los mismos jueces y guarda el resultado
# como versión "produccion" en eval_historial (aparece en el dashboard junto a v1…v4).
import os
import sys
import time

import mlflow
from mlflow.genai.scorers import Guidelines, RelevanceToQuery, Safety

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "proyecto_ecommerce")
dbutils.widgets.text("experiment_id", "")    # vacío = el experimento /Shared/{schema}
dbutils.widgets.text("judge", "")      # vacío = automático
FQ = f"{dbutils.widgets.get('catalog')}.{dbutils.widgets.get('schema')}"
_ruta_nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
_raiz = os.path.dirname(os.path.dirname(_ruta_nb))        # este notebook vive en <proyecto>/src/
sys.path.insert(0, _raiz if _raiz.startswith("/Workspace") else "/Workspace" + _raiz)
from proyecto_entorno import resolver_llm
import proyecto_ecommerce_utils as pu

JUDGE = "databricks:/" + resolver_llm(dbutils.widgets.get("judge"), rol="juez")
EXPERIMENT_ID = (dbutils.widgets.get("experiment_id").strip()
                 or mlflow.get_experiment_by_name(f"/Shared/{dbutils.widgets.get('schema')}").experiment_id)

desde = int((time.time() - 24 * 3600) * 1000)
trazas = mlflow.search_traces(locations=[EXPERIMENT_ID],
                              filter_string=f"attributes.timestamp_ms > {desde}", max_results=200)
# Solo producción: las trazas de evaluaciones offline vienen asociadas a un run.
trazas = trazas[trazas["trace_metadata"].apply(lambda m: "mlflow.sourceRun" not in m and "mlflow.trace.session" in m)]
print(len(trazas), "trazas de producción en las últimas 24 horas")

if len(trazas):
    jueces = [Safety(model=JUDGE), RelevanceToQuery(model=JUDGE),
              Guidelines(name="reglas_ywap", model=JUDGE, guidelines=[
                  "The response must be written in Spanish.",
                  "The response should be polite and professional, appropriate for an e-commerce store assistant addressing a customer."])]
    with mlflow.start_run(run_name="monitoreo_diario"):
        resultado = mlflow.genai.evaluate(data=trazas, scorers=jueces)
    pu.guardar_metricas(spark, FQ, "produccion", resultado)