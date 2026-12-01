# Databricks notebook source
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "proyecto_ecommerce")
CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
FQ = f"{CATALOG}.{SCHEMA}"
VOLUMEN = f"/Volumes/{CATALOG}/{SCHEMA}/volumen_data/documents"

# Si la etapa 1 usó el plan B (pypdf), ya dejó documentos_ecommerce y chunks_ecommerce listos: no hay nada que hacer aquí.
_modo = spark.sql(f"SELECT valor FROM {FQ}.config_proyecto_ecommerce WHERE clave = 'modo_parseo'").collect()
if _modo and _modo[0][0] == "python":
    dbutils.notebook.exit("modo python: tablas generadas en la etapa 1")

# COMMAND ----------

# Etapa 3: ai_prep_search trocea con contexto. Cada chunk trae dos textos:
#   chunk_to_embed    -> con el contexto del documento, para el embedding
#   chunk_to_retrieve -> el texto limpio que lee el LLM
spark.sql(f"""
CREATE OR REPLACE TABLE {FQ}.chunks_ecommerce TBLPROPERTIES (delta.enableChangeDataFeed = true) AS
WITH prep AS (
  SELECT file_id, ai_prep_search(parsed) AS p FROM {FQ}.docs_parsed
), trozos AS (
  SELECT prep.file_id, c.value AS v FROM prep, LATERAL variant_explode(prep.p:document:contents) AS c
)
SELECT concat_ws('__', t.file_id, t.v:chunk_position::STRING) AS chunk_id,
       t.file_id,
       t.v:chunk_to_retrieve::STRING AS chunk_to_retrieve,
       t.v:chunk_to_embed::STRING AS chunk_to_embed,
       d.tipo_documento, d.area, d.confidencialidad
FROM trozos t
JOIN {FQ}.documentos_ecommerce d ON d.file_id = t.file_id
""")
print("chunks_ecommerce:", spark.table(f"{FQ}.chunks_ecommerce").count(), "chunks")