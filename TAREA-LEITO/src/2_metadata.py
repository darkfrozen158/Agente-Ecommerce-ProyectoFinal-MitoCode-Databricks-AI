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

# Etapa 2: texto plano por documento + ai_extract para la metadata (tipo, área, confidencialidad).
# Va ANTES de trocear: la metadata se calcula con el documento completo y se hereda en cada chunk.
spark.sql(f"""
CREATE OR REPLACE TABLE {FQ}.documentos_ecommerce AS
WITH texto AS (
  SELECT file_id,
         concat_ws('\\n\\n', transform(parsed:document:elements::ARRAY<VARIANT>, e -> e:content::STRING)) AS contenido
  FROM {FQ}.docs_parsed
), meta AS (
  SELECT file_id, contenido,
         ai_extract(contenido, '{{
           "tipo_documento": {{"type": "string", "description": "Tipo: politica, manual, reglamento, procedimiento u otro"}},
           "area": {{"type": "string", "description": "Área a la que aplica principalmente: Logística, Postventa, Ventas, Legal u otra"}},
           "confidencialidad": {{"type": "string", "description": "publico, interno o confidencial; si no se indica, interno"}}
         }}', map('version', '2.1')) AS m
  FROM texto
)
SELECT file_id, contenido,
       m:response.tipo_documento.value::STRING AS tipo_documento,
       m:response.area.value::STRING AS area,
       m:response.confidencialidad.value::STRING AS confidencialidad
FROM meta
""")
display(spark.table(f"{FQ}.documentos_ecommerce").drop("contenido"))