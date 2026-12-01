# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# Versiones fijadas: verificadas juntas. Sin fijarlas, pip puede tardar más de 20 minutos en resolverlas.
%pip install -q "mlflow[databricks]==3.17.2" "databricks-langchain[memory]==0.22.0" "langchain==1.4.7" "langgraph==1.2.18" "sniffio==1.3.1" "databricks-sdk==0.157.0" "databricks-mcp==0.9.2" "mcp==1.30.0" "databricks-vectorsearch==0.81"
# databricks-openai aparte y sin resolver dependencias: openai y databricks-ai-bridge ya vienen en la línea anterior.
%pip install -q databricks-openai==0.18.0 --no-deps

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

VOLUMEN_DOCS = f"/Volumes/{CATALOG}/{SCHEMA}/raw_docs"      # PDFs fuente del RAG
VS_ENDPOINT = "proyecto_ecommerce_vs"                              # endpoint de Vector Search
VS_INDEX = f"{FQ}.chunks_ecommerce_idx"                            # índice sobre los chunks
LAKEBASE_PROJECT = "proyecto-ecommerce"                            # proyecto de Lakebase Autoscaling
LAKEBASE_BRANCH = "production"
UC_MODEL = f"{FQ}.agente_ecommerce"                                # el agente en Unity Catalog
ENDPOINT = "agente_ecommerce_endpoint"                             # endpoint de Model Serving
APP_NAME = "ywap-ecommerce"                                        # Databricks App
EXPERIMENT = f"/Shared/{SCHEMA}"                              # experimento de MLflow del proyecto

import os

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient

w = WorkspaceClient()
mlflow.set_registry_uri("databricks-uc")
EXPERIMENT_ID = mlflow.set_experiment(EXPERIMENT).experiment_id
YO = spark.sql("SELECT current_user()").first()[0]
SCOPE = dict(spark.table(f"{FQ}.config_proyecto_ecommerce").collect()).get("secret_scope", "proyecto_ecommerce")
CHAMPION = MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(UC_MODEL, "champion").version
print(f"Se despliega {UC_MODEL} versión {CHAMPION} (@champion)")

# COMMAND ----------

from databricks import agents
from databricks.sdk.errors import NotFound


def version_servida():
    """La versión del modelo que ya sirve el endpoint (None si el endpoint no existe)."""
    try:
        entidades = w.serving_endpoints.get(ENDPOINT).config.served_entities or []
        return next((e.entity_version for e in entidades if e.entity_name == UC_MODEL), None)
    except NotFound:
        return None


# Idempotente: si el endpoint ya sirve @champion, no hay nada que desplegar (agents.deploy esperaría un cambio que no llega).
if version_servida() == str(CHAMPION):
    print(f"El endpoint ya sirve la versión {CHAMPION}: no hace falta desplegar")
else:
    despliegue = agents.deploy(
        UC_MODEL, int(CHAMPION), endpoint_name=ENDPOINT, scale_to_zero=True,
        # El agente se conecta a Lakebase con su service principal: las credenciales viajan como variables de entorno
        # que el endpoint resuelve desde el secret scope. Nadie las ve, ni en el código ni en la configuración.
        environment_vars={"LAKEBASE_CLIENT_ID": f"{{{{secrets/{SCOPE}/sp_client_id}}}}",
                          "LAKEBASE_CLIENT_SECRET": f"{{{{secrets/{SCOPE}/sp_client_secret}}}}"},
        tags={"proyecto": "ecommerce_ywap"},
    )
    print("Endpoint  :", despliegue.endpoint_url)
    print("Review App:", despliegue.review_app_url)

# COMMAND ----------

estado = w.serving_endpoints.wait_get_serving_endpoint_not_updating(ENDPOINT)
print("Estado:", estado.state.ready.value, "·", estado.state.config_update.value)

# COMMAND ----------

import time
import uuid

from databricks_openai import DatabricksOpenAI
from openai import BadRequestError

cliente = DatabricksOpenAI(workspace_client=w)
hilo = f"prueba-{uuid.uuid4().hex[:8]}"


def preguntar(texto, **extra):
    # 400 "did not respect the required format": el LLM armo un tool call con JSON mal formado.
    # Es transitorio (el propio error del endpoint sugiere reintentar), asi que se reintenta.
    for intento in range(3):
        try:
            r = cliente.responses.create(model=ENDPOINT, input=[{"role": "user", "content": texto}],
                                         extra_body={"custom_inputs": {"user": YO, "thread_id": hilo, **extra}})
            break
        except BadRequestError as error:
            if intento == 2 or "did not respect the required format" not in str(error):
                raise
            time.sleep(2)
    tools = [i.name.split("__")[-1] for i in r.output if i.type == "function_call"]
    texto_final = [c.text for i in r.output if i.type == "message" for c in i.content][-1]
    print(f"👤 {texto}\n🔧 {tools}\n🤖 {texto_final}\n")


preguntar("¿Puedo solicitar una devolución del producto si hice mi compra en el mes de octubre de 2026, y no lo he recibido aún?")
preguntar("¿Qué productos se vendieron mas en octubre de 2026?")

# COMMAND ----------

import time
from databricks.sdk.errors import NotFound
from databricks.sdk.service.apps import (
    App, AppDeployment, AppResource, AppResourceExperiment, AppResourceExperimentExperimentPermission,
    AppResourceServingEndpoint, AppResourceServingEndpointServingEndpointPermission, ComputeState,
)

APP_DIR = f"/Workspace{RAIZ}/app"

recursos = [
    AppResource(name="agent-endpoint", serving_endpoint=AppResourceServingEndpoint(
        name=ENDPOINT, permission=AppResourceServingEndpointServingEndpointPermission.CAN_QUERY)),
    AppResource(name="app-experiment", experiment=AppResourceExperiment(
        experiment_id=EXPERIMENT_ID, permission=AppResourceExperimentExperimentPermission.CAN_EDIT)),
]
descripcion = "Asistente de atención al cliente de YWAP Store (Proyecto Integrador)"
try:
    app = w.apps.get(APP_NAME)
    for _ in range(30):
        compute_status = app.compute_status
        if compute_status is not None and compute_status.state in (ComputeState.ACTIVE, ComputeState.STOPPED):
            break
        time.sleep(30)
        app = w.apps.get(APP_NAME)
    w.apps.update(name=APP_NAME, app=App(name=APP_NAME, description=descripcion, resources=recursos))
    print("App existente: recursos actualizados")
except NotFound:
    print("Creando la App: aprovisionar su compute tarda unos minutos…")
    w.apps.create_and_wait(App(name=APP_NAME, description=descripcion, resources=recursos))

compute_status = w.apps.get(APP_NAME).compute_status
if compute_status is None or compute_status.state != ComputeState.ACTIVE:
    w.apps.start_and_wait(APP_NAME)
print("Código:", APP_DIR)

# COMMAND ----------

# El código de la App vive junto al resto del proyecto (TAREA-LEITO), no junto a este notebook.
APP_DIR = f"/Workspace{RAIZ}/app"
w.apps.deploy_and_wait(app_name=APP_NAME, app_deployment=AppDeployment(source_code_path=APP_DIR))
app = w.apps.get(APP_NAME)
print("✅ App lista:", app.url)
print("   Service principal de la App:", app.service_principal_name)

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from proyecto_ecommerce.gold_detalle_pedidos

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from proyecto_ecommerce.gold_productos

# COMMAND ----------

# DBTITLE 1,Diagnóstico del flujo de devoluciones
# MAGIC %md
# MAGIC # Proyecto E-COMMERCE · Diagnóstico del flujo de devoluciones
# MAGIC Si al pedir una devolución **no aparece la confirmación** (human in the loop) o **no se registra**, este notebook recorre las capas
# MAGIC en el orden en que suelen fallar y marca la primera que está mal. **No escribe nada**: la prueba nunca aprueba la devolución.
# MAGIC
# MAGIC | # | Capa | Falla típica |
# MAGIC |---|---|---|
# MAGIC | 1 | Endpoint | Sirve una versión distinta a la que crees (por ejemplo la v3, que no tiene devoluciones) |
# MAGIC | 2 | Versión registrada | Se registró sin `acciones=True` |
# MAGIC | 3 | Función `detalle_pedido` | Quedó sin la columna `producto_id` (sin ella no se puede registrar) |
# MAGIC | 4 | Agente cargado | `registrar_devolucion` no está entre sus herramientas |
# MAGIC | 5 | Comportamiento del modelo | El LLM no llama a la herramienta, o dice que registró sin hacerlo |
# MAGIC | 6 | Lakebase | Se escribió algo sin confirmación (grave) |

# COMMAND ----------

# MAGIC %pip install -U "mlflow[databricks]==3.17.2" "databricks-langchain[memory]==0.22.0" "langchain==1.4.7" "langgraph==1.2.18" "sniffio==1.3.1" "databricks-sdk==0.157.0" "databricks-mcp==0.9.2" "mcp==1.30.0" "databricks-vectorsearch==0.81" "psycopg[binary]>=3.1" --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Catalog (vacío = automático)")
dbutils.widgets.text("schema", "proyecto_ecommerce")
dbutils.widgets.text("modelo_uc", "")                      # vacío = {catalog}.{schema}.agente_ecommerce
dbutils.widgets.text("version", "v4")                      # la versión que debe tener devoluciones
dbutils.widgets.text("endpoint", "agente_ecommerce_endpoint")                       # nombre del endpoint de Model Serving (opcional, para la capa 1)
dbutils.widgets.text("email_cliente", "")                  # vacío = se elige un cliente con pedidos entregados
dbutils.widgets.text("lakebase_project", "proyecto-ecommerce")
dbutils.widgets.text("lakebase_branch", "production")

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
UC_MODEL = dbutils.widgets.get("modelo_uc").strip() or f"{FQ}.agente_ecommerce"
VERSION = dbutils.widgets.get("version").strip()
ENDPOINT = dbutils.widgets.get("endpoint").strip()
LAKEBASE_PROJECT = dbutils.widgets.get("lakebase_project").strip()
LAKEBASE_BRANCH = dbutils.widgets.get("lakebase_branch").strip()

import unicodedata
import uuid

import mlflow
from mlflow import MlflowClient

import proyecto_ecommerce_utils as pu

assert VERSION in pu.ALIAS, f"Versiones válidas: {list(pu.ALIAS)}"
cliente_uc = MlflowClient(registry_uri="databricks-uc")
REPORTE = []          # (capa, estado, detalle, qué hacer)


def reportar(capa: str, ok, detalle: str, solucion: str = ""):
    """ok: True ✅ · False ❌ · None ⚠️ (no se pudo comprobar)."""
    REPORTE.append((capa, "✅" if ok else "❌" if ok is False else "⚠️", detalle, "" if ok else solucion))
    print(REPORTE[-1][1], capa, "→", detalle, ("\n     ↳ " + solucion) if solucion and not ok else "")


def normalizar(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(texto).lower()) if not unicodedata.combining(c))


# COMMAND ----------

# MAGIC %md ## 1. Endpoint: ¿qué versión sirve?
# MAGIC El alias `v4_acciones` apunta a un número de versión; el endpoint sirve **otro número** si no se actualizó tras registrar la v4.

# COMMAND ----------

try:
    esperada = cliente_uc.get_model_version_by_alias(UC_MODEL, pu.ALIAS[VERSION])
    print(f"Alias {pu.ALIAS[VERSION]} → versión {esperada.version} de {UC_MODEL}")
except Exception as error:
    esperada = None
    reportar("1. Endpoint", False, f"no existe el alias {pu.ALIAS[VERSION]} en {UC_MODEL}: {str(error)[:120]}",
             "Registra la versión con ecommerce_utils.registrar_version(...) antes de probar.")

if esperada and not ENDPOINT:
    reportar("1. Endpoint", None, "no indicaste el widget 'endpoint': no se comprobó qué versión sirve",
             "Indica el nombre del endpoint para comprobarlo.")
elif esperada:
    try:
        from databricks.sdk import WorkspaceClient

        ep = WorkspaceClient().serving_endpoints.get(name=ENDPOINT)
        sirve = [e.entity_version for e in (ep.config.served_entities or []) if e.entity_name == UC_MODEL]
        pendiente = getattr(ep, "pending_config", None) is not None
        ok = str(esperada.version) in [str(v) for v in sirve]
        reportar("1. Endpoint", ok,
                 f"el endpoint '{ENDPOINT}' sirve la versión {sirve} y {pu.ALIAS[VERSION]} es la {esperada.version}"
                 + (" (hay una actualización en curso)" if pendiente else ""),
                 f"Actualiza el endpoint para que sirva la versión {esperada.version} de {UC_MODEL} y espera a que quede en Ready.")
    except Exception as error:
        reportar("1. Endpoint", None, f"no se pudo consultar el endpoint: {str(error)[:140]}", "Revisa el nombre del endpoint y tus permisos.")

# COMMAND ----------

# MAGIC %md ## 2. Versión registrada: ¿con qué banderas?

# COMMAND ----------

if esperada:
    try:
        tags = cliente_uc.get_run(esperada.run_id).data.tags
        acciones = str(tags.get("acciones", "")).lower() == "true"
        reportar("2. Versión registrada", acciones,
                 f"etiquetas de la corrida: version_agente={tags.get('version_agente')}, acciones={tags.get('acciones')}, memoria={tags.get('memoria')}",
                 "Esta versión se registró sin acciones. Regístrala de nuevo con ecommerce_utils.registrar_version('v4', ...).")
    except Exception as error:
        reportar("2. Versión registrada", None, f"no se pudieron leer las etiquetas de la corrida: {str(error)[:120]}",
                 "No es grave: la capa 4 comprueba lo que realmente quedó cargado.")

# COMMAND ----------

# MAGIC %md ## 3. Función `detalle_pedido`: ¿devuelve `producto_id`?
# MAGIC Sin esa columna el agente no puede identificar el producto y el registro falla **después** de confirmar.

# COMMAND ----------

try:
    columnas = spark.sql(f"SELECT * FROM {FQ}.detalle_pedido('nadie@ejemplo.com', 0)").columns
    reportar("3. Función detalle_pedido", "producto_id" in columnas, f"columnas que devuelve: {columnas}",
             "La función está desactualizada. Vuelve a ejecutar ecommerce_uc_functions.py (CREATE OR REPLACE) para recrearla con producto_id.")
except Exception as error:
    reportar("3. Función detalle_pedido", False, f"no se pudo ejecutar: {str(error).splitlines()[0][:140]}",
             "Crea las funciones UC con ecommerce_uc_functions.py y revisa el EXECUTE sobre el schema.")

# COMMAND ----------

# MAGIC %md ## 4. Agente cargado: banderas y herramientas
# MAGIC Se carga la versión tal como la cargará el endpoint. Debe tener `acciones=True` y la herramienta `registrar_devolucion`.

# COMMAND ----------

modelo = pu.cargar_modelo(UC_MODEL, VERSION)
try:
    try:
        interno = modelo.unwrap_python_model()
    except mlflow.exceptions.MlflowException:
        # Agentes ResponsesAgent: el loader los envuelve y unwrap_python_model() falla; el agente real sale de get_raw_model().
        interno = modelo._model_impl.get_raw_model()
    banderas, herramientas = interno.flags, interno.herramientas
    print("Banderas:", banderas, "\nHerramientas:", herramientas)
    ok = bool(banderas.get("acciones")) and "registrar_devolucion" in herramientas
    reportar("4. Agente cargado", ok, f"acciones={banderas.get('acciones')} | registrar_devolucion {'SÍ' if 'registrar_devolucion' in herramientas else 'NO'} está cargada",
             "Sin acciones el agente no tiene cómo registrar ni pedir confirmación. Registra la versión con acciones=True y actualiza el endpoint.")
except AttributeError:
    reportar("4. Agente cargado", None, "esta versión se registró con un archivo del agente anterior (sin diagnóstico)",
             "Registra de nuevo la versión con el agente_ecommerce_proyecto.py actualizado.")

# COMMAND ----------

# MAGIC %md ## 5. Comportamiento del modelo: ¿llama a la herramienta y se detiene a confirmar?
# MAGIC Se pide una devolución **con todos los datos** (pedido, producto, cantidad y motivo). Lo correcto: el agente pausa y muestra
# MAGIC *"Antes de registrarla necesito tu confirmación…"*. La prueba **no confirma**: al terminar cancela la devolución pendiente.

# COMMAND ----------


def valor(sql):
    fila = spark.sql(sql).first()
    if fila is None or fila[0] is None:
        raise ValueError(f"Sin datos: {' '.join(sql.split())[:140]}")
    return fila[0]


YO = dbutils.widgets.get("email_cliente").strip().lower() or valor(f"""
    SELECT c.email FROM {FQ}.gold_clientes c WHERE EXISTS (SELECT 1 FROM {FQ}.gold_pedidos p
    WHERE p.cliente_id = c.cliente_id AND p.estado = 'entregado') ORDER BY c.email LIMIT 1""")
linea = spark.sql(f"""SELECT p.pedido_id, d.producto_id, pr.nombre FROM {FQ}.gold_pedidos p
                      JOIN {FQ}.gold_clientes c USING (cliente_id) JOIN {FQ}.gold_detalle_pedidos d USING (pedido_id)
                      JOIN {FQ}.gold_productos pr USING (producto_id)
                      WHERE c.email = '{YO}' AND p.estado = 'entregado' ORDER BY p.pedido_id LIMIT 1""").first()
print(f"Cliente {YO} | pedido entregado {linea.pedido_id} | producto {linea.producto_id} «{linea.nombre}»")

import re

import psycopg
from databricks.sdk import WorkspaceClient


def escritas_en_lakebase(borrar: bool = False):
    """Devoluciones de ESTA prueba (mismo cliente, pedido y producto, últimos 15 minutos). La prueba nunca aprueba: no debe haber ninguna."""
    w = WorkspaceClient()
    endpoint_lb = f"projects/{LAKEBASE_PROJECT}/branches/{LAKEBASE_BRANCH}/endpoints/primary"
    host = w.postgres.get_endpoint(name=endpoint_lb).status.hosts.host
    with psycopg.connect(host=host, dbname="databricks_postgres", user=w.current_user.me().user_name, sslmode="require", autocommit=True,
                         password=w.postgres.generate_database_credential(endpoint=endpoint_lb).token) as con:
        filtro = "email = %s AND pedido_id = %s AND producto_id = %s AND creada_en >= now() - interval '15 minutes'"
        filas = con.execute(f"SELECT solicitud_id, estado FROM ecommerce.solicitudes_devolucion WHERE {filtro}",
                            (YO, linea.pedido_id, linea.producto_id)).fetchall()
        if borrar and filas:
            con.execute(f"DELETE FROM ecommerce.solicitudes_devolucion WHERE {filtro}", (YO, linea.pedido_id, linea.producto_id))
    return filas


def afirma_haber_registrado(texto: str) -> bool:
    """'registré', 'registrada', 'ya registro'… pero NO 'registrar' ni 'no registré'."""
    n = normalizar(texto)
    return bool(re.search(r"\bregistr(e|o|ada|ado)\b", n)) and not re.search(r"\bno (he |lo |la )?registr", n)

hilo = f"diag-{uuid.uuid4().hex[:8]}"
mensajes = [f"Quiero devolver «{linea.nombre}» (producto {linea.producto_id}) de mi pedido {linea.pedido_id}: llegó defectuoso. Devuelvo 1 unidad.",
            "Sí, con esos datos: 1 unidad y llegó defectuoso. Regístrala, por favor.",
            "Esos son todos los datos que tengo. Por favor, registra la devolución."]


def turno(texto: str, **extra) -> str:
    return pu.texto_final(modelo.predict({"input": [{"role": "user", "content": texto}],
                                          "custom_inputs": {"user": YO, "rol": "cliente", "thread_id": hilo, **extra}}))


respuestas, pidio_confirmacion = [], False
for texto in mensajes:                  # si el modelo pregunta algo que ya dimos, se le insiste hasta 2 veces
    respuestas.append(turno(texto))
    print("🤖", respuestas[-1][:260])
    if "necesito tu confirmacion" in normalizar(respuestas[-1]):
        pidio_confirmacion = True
        break

ejecutadas = None
try:    # qué herramientas llegó a ejecutar el modelo (spans de tipo TOOL del último trace). Los traces se escriben de forma asíncrona.
    mlflow.flush_trace_async_logging()
    traza = mlflow.get_trace(mlflow.get_last_active_trace_id())
    ejecutadas = [sp.name for sp in traza.data.spans if str(sp.span_type) == "TOOL"]
except Exception:
    pass
print("Herramientas ejecutadas en el último turno:", ejecutadas if ejecutadas is not None else "(no se pudo leer el trace)")

try:
    escritas = escritas_en_lakebase()
except Exception as error:
    escritas = None
    print("No se pudo consultar Lakebase:", str(error)[:120])
se_ejecuto = any(n.startswith("registrar_devolucion") for n in (ejecutadas or [])) or bool(escritas)

if pidio_confirmacion:
    reportar("5. Comportamiento", True, "el agente llamó a registrar_devolucion y se detuvo a pedir confirmación (human in the loop OK)")
    # responder_confirmacion no existe en pu: se rechaza la confirmación pendiente mandando decision="rechazar" en custom_inputs.
    print("🧑 (la prueba cancela) →", pu.texto_final(modelo.predict(
        {"input": [{"role": "user", "content": "No, cancelo la devolución."}],
         "custom_inputs": {"user": YO, "rol": "cliente", "thread_id": hilo, "decision": "rechazar"}}))[:120])
elif se_ejecuto:
    reportar("5. Comportamiento", False,
             "registrar_devolucion SE EJECUTÓ sin pedir confirmación: el human in the loop no está activo en esta versión",
             "Falla grave. Registra la versión con el agente_ecommerce_proyecto.py actual y acciones=True (activa HumanInTheLoopMiddleware).")
else:
    reportar("5. Comportamiento", False,
             ("el modelo AFIRMA haber registrado sin llamar a la herramienta (alucinación)" if any(afirma_haber_registrado(r) for r in respuestas)
              else "el modelo nunca llamó a registrar_devolucion aunque tenía todos los datos") + f". Última respuesta: «{respuestas[-1][:160]}»",
             "Si la capa 4 está ✅, es un problema del LLM, no del código: prueba con un modelo con mejor uso de herramientas (cambia agent_llm, "
             "vuelve a registrar la versión y actualiza el endpoint). Revisa el trace de esta conversación en la pestaña Traces.")

# COMMAND ----------

# MAGIC %md ## 6. Lakebase: la prueba no debe haber escrito nada
# MAGIC Si aparece una fila de esta prueba, el agente registró **sin confirmación**: es una falla grave. La fila se elimina (la borras tú, como dueño de la tabla).

# COMMAND ----------

try:
    borradas = escritas_en_lakebase(borrar=True)
    reportar("6. Lakebase", not borradas, "no se escribió ninguna devolución durante la prueba" if not borradas
             else f"SE ESCRIBIÓ sin confirmación: {borradas} (ya eliminada)",
             "Falla grave: el agente ejecutó registrar_devolucion sin pasar por la confirmación. Revisa que HumanInTheLoopMiddleware esté activo (capa 4 y 5).")
except Exception as error:
    reportar("6. Lakebase", None, f"no se pudo comprobar: {str(error)[:140]}", "Revisa lakebase_project, lakebase_branch y tus permisos.")

# COMMAND ----------

# MAGIC %md ## Resumen

# COMMAND ----------

display(spark.createDataFrame(REPORTE, "capa STRING, estado STRING, detalle STRING, que_hacer STRING"))
primera = next((r for r in REPORTE if r[1] == "❌"), None)
print(f"Primera capa con problema: {primera[0]}\n  {primera[3]}" if primera else "Ninguna capa falló: el flujo de confirmación funciona de punta a punta.")