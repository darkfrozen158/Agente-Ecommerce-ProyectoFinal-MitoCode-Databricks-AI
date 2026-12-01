# Databricks notebook source
# MAGIC %pip install -q pypdf==5.9.0
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "proyecto_ecommerce")
# auto = ai_parse_document y, si esta región no lo tiene, pypdf; ai_functions / python fuerzan un modo.
dbutils.widgets.dropdown("modo_parseo", "auto", ["auto", "ai_functions", "python"])
CATALOG = dbutils.widgets.get("catalog").strip()
SCHEMA = dbutils.widgets.get("schema").strip()
FQ = f"{CATALOG}.{SCHEMA}"
VOLUMEN = f"/Volumes/{CATALOG}/{SCHEMA}/volumen_data/documents"
MODO = dbutils.widgets.get("modo_parseo")

spark.sql(f"CREATE TABLE IF NOT EXISTS {FQ}.config_proyecto_ecommerce (clave STRING, valor STRING)")


def registrar_modo(modo: str, detalle: str = "") -> None:
    spark.sql(f"DELETE FROM {FQ}.config_proyecto_ecommerce WHERE clave IN ('modo_parseo', 'modo_parseo_detalle')")
    detalle = detalle.replace("'", " ")[:300]
    spark.sql(f"INSERT INTO {FQ}.config_proyecto_ecommerce VALUES ('modo_parseo', '{modo}'), ('modo_parseo_detalle', '{detalle}')")


# COMMAND ----------

# Etapa 1 (modo ai_functions): ai_parse_document convierte cada PDF en un documento estructurado (VARIANT).
# Las AI Functions NO están en todas las regiones de todas las nubes: por eso hay un plan B (siguiente celda).
def parsear_con_ai_functions() -> None:
    (spark.read.format("binaryFile").load(VOLUMEN).filter("path LIKE '%.pdf'")
     .selectExpr("path", "regexp_extract(path, '([^/]+)\\\\.pdf$', 1) AS file_id",
                 "ai_parse_document(content, map('version', '2.0')) AS parsed")
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{FQ}.docs_parsed"))
    print("docs_parsed:", spark.table(f"{FQ}.docs_parsed").count(), "documentos")
    registrar_modo("ai_functions")


# COMMAND ----------

# Plan B (modo python): pypdf + troceo por párrafos. Genera las MISMAS tablas finales (documentos_ecommerce y
# chunks_ecommerce, con las mismas columnas), así que el índice de Vector Search y el agente no notan la diferencia.
def parsear_con_python(motivo: str = "forzado") -> None:
    import glob
    import os
    import re

    import pandas as pd
    from pypdf import PdfReader

    TAM, SOLAPE = 1200, 200
    TIPOS = [("politica", "politica"), ("faq", "preguntas_frecuentes"), ("guia", "guia"), ("manual", "manual")]

    def trocear(texto: str) -> list[str]:
        parrafos = [p.strip() for p in re.split(r"\n\s*\n", texto) if p.strip()]
        trozos, actual = [], ""
        for p in parrafos:
            if actual and len(actual) + len(p) > TAM:
                trozos.append(actual)
                actual = actual[-SOLAPE:] + "\n\n" + p
            else:
                actual = (actual + "\n\n" + p) if actual else p
        if actual:
            trozos.append(actual)
        return trozos

    docs, chunks = [], []
    for ruta in sorted(glob.glob(f"{VOLUMEN}/*.pdf")):
        file_id = os.path.splitext(os.path.basename(ruta))[0]
        texto = "\n\n".join((pagina.extract_text() or "") for pagina in PdfReader(ruta).pages)
        tipo = next((t for clave, t in TIPOS if clave in file_id.lower()), "otro")
        docs.append({"file_id": file_id, "contenido": texto, "tipo_documento": tipo, "area": "Atención al cliente",
                     "confidencialidad": "publico"})
        for i, trozo in enumerate(trocear(texto)):
            chunks.append({"chunk_id": f"{file_id}__{i}", "file_id": file_id, "chunk_to_retrieve": trozo,
                           "chunk_to_embed": f"Documento: {file_id}\n{trozo}", "tipo_documento": tipo,
                           "area": "Atención al cliente", "confidencialidad": "publico"})
    assert docs, f"No hay PDFs en {VOLUMEN}"
    for nombre, filas in (("documentos_ecommerce", docs), ("chunks_ecommerce", chunks)):
        spark.createDataFrame(pd.DataFrame(filas)).write.mode("overwrite").option("overwriteSchema", "true") \
            .saveAsTable(f"{FQ}.{nombre}")
    spark.sql(f"ALTER TABLE {FQ}.chunks_ecommerce SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    print(f"modo python: {len(docs)} documentos, {len(chunks)} chunks")
    registrar_modo("python", motivo)


# COMMAND ----------

if MODO == "python":
    parsear_con_python("forzado por el widget")
elif MODO == "ai_functions":
    parsear_con_ai_functions()
else:
    try:
        parsear_con_ai_functions()
    except Exception as error:
        print("⚠️ ai_parse_document no está disponible en este workspace/región; se usa pypdf.\n   Motivo:", str(error)[:300])
        parsear_con_python("fallback automático: " + str(error))
