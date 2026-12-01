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

dbutils.widgets.text("lakebase_project", "proyecto-ecommerce")
dbutils.widgets.text("lakebase_branch", "production")
dbutils.widgets.text("agent_llm", "")      # endpoint de Model Serving del LLM (vacío = automático)
dbutils.widgets.text("secret_scope", "proyecto_ecommerce")
dbutils.widgets.text("sp_id", "")                                       # opcional: por defecto, el client id del secret scope
dbutils.widgets.dropdown("limpiar", "si", ["si", "no"])

LAKEBASE_PROJECT = dbutils.widgets.get("lakebase_project").strip()
LAKEBASE_BRANCH = dbutils.widgets.get("lakebase_branch").strip()
AGENT_LLM = resolver_llm(dbutils.widgets.get("agent_llm"))
SCOPE = dbutils.widgets.get("secret_scope").strip() or "proyecto_ecommerce"
LIMPIAR = dbutils.widgets.get("limpiar") == "si"

# Los PDFs están en español: un modelo de embeddings multilingüe recupera mejor que uno solo en inglés.
dbutils.widgets.text("EMBEDDING", "", "Modelo de embeddings (vacío = automático)")
EMBEDDING = resolver_embedding(dbutils.widgets.get("EMBEDDING"))

print("Volume    :", VOLUMEN_DOCS)
print("Índice    :", VS_INDEX, "en", VS_ENDPOINT)
print("Embeddings:", EMBEDDING)

# COMMAND ----------

# --- Portabilidad: Lakebase Autoscaling no existe en todas las nubes/regiones (en GCP está en Beta).
from databricks.sdk import WorkspaceClient as _WC

_OK, _MOTIVO = lakebase_disponible(_WC())
if not _OK:
    print("⚠️  Lakebase no está disponible en este workspace:", _MOTIVO)
    dbutils.notebook.exit("Lakebase no disponible aquí: ejecuta ProyectoAgenteEcommerce_08b_Almacen_Delta (plan B) en su lugar.")
print("✅ Lakebase disponible")

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import postgres as pg
from google.protobuf.duration_pb2 import Duration

w = WorkspaceClient()
RAMA = f"projects/{LAKEBASE_PROJECT}/branches/{LAKEBASE_BRANCH}"
ENDPOINT_PG = f"{RAMA}/endpoints/primary"

try:
    w.postgres.get_project(name=f"projects/{LAKEBASE_PROJECT}")
    print("El proyecto ya existe:", LAKEBASE_PROJECT)
except Exception:
    w.postgres.create_project(
        project_id=LAKEBASE_PROJECT,
        project=pg.Project(spec=pg.ProjectSpec(
            display_name="Proyecto ecommerce YWAP",
            # Se suspende a los 5 minutos sin uso: en un trial no queremos compute encendido de más.
            default_endpoint_settings=pg.ProjectDefaultEndpointSettings(suspend_timeout_duration=Duration(seconds=300)))),
    ).wait()
    print("Proyecto creado:", LAKEBASE_PROJECT)

ep = w.postgres.get_endpoint(name=ENDPOINT_PG)
PG_HOST = ep.status.hosts.host
print("Rama    :", RAMA)
print("Host    :", PG_HOST)
print("Estado  :", ep.status.current_state)

# COMMAND ----------

from databricks.sdk.service import iam

SP_NOMBRE = "sp-proyecto-ecommerce"

sp = next(iter(w.service_principals.list(filter=f'displayName eq "{SP_NOMBRE}"')), None)
if sp is None:
    sp = w.service_principals.create(display_name=SP_NOMBRE)
    print("Service principal creado:", SP_NOMBRE)
SP_ID = sp.application_id

# workspace-access: sin este permiso las APIs de Lakebase rechazan al service principal.
w.service_principals.patch(id=sp.id, schemas=[iam.PatchSchema.URN_IETF_PARAMS_SCIM_API_MESSAGES_2_0_PATCH_OP],
                           operations=[iam.Patch(op=iam.PatchOp.ADD, path="entitlements", value=[{"value": "workspace-access"}])])

if SCOPE not in [s.name for s in w.secrets.list_scopes()]:
    w.secrets.create_scope(scope=SCOPE)
claves = [k.key for k in w.secrets.list_secrets(scope=SCOPE)]
if "sp_client_secret" not in claves:
    # El secret se ve una sola vez: va directo al secret scope, nunca a una celda ni a un print.
    secreto = w.service_principal_secrets_proxy.create(service_principal_id=sp.id)
    w.secrets.put_secret(scope=SCOPE, key="sp_client_secret", string_value=secreto.secret)
    w.secrets.put_secret(scope=SCOPE, key="sp_client_id", string_value=SP_ID)
    print("Secret OAuth guardado en el scope", SCOPE)
print("Service principal:", SP_NOMBRE, "·", SP_ID)

# COMMAND ----------

roles = [r.status.postgres_role for r in w.postgres.list_roles(parent=RAMA) if r.status]
if SP_ID not in roles:
    w.postgres.create_role(parent=RAMA, role_id=SP_NOMBRE, role=pg.Role(spec=pg.RoleRoleSpec(
        identity_type=pg.RoleIdentityType.SERVICE_PRINCIPAL, postgres_role=SP_ID,
        auth_method=pg.RoleAuthMethod.LAKEBASE_OAUTH_V1))).wait()
    print("Rol de Postgres creado para el service principal")
else:
    print("El service principal ya tiene rol en la rama")

# COMMAND ----------

import psycopg


def conectar(cliente: WorkspaceClient, usuario: str) -> psycopg.Connection:
    """Conexión a Lakebase con un token OAuth de corta duración: no hay contraseñas guardadas."""
    token = cliente.postgres.generate_database_credential(endpoint=ENDPOINT_PG).token
    return psycopg.connect(host=PG_HOST, dbname="databricks_postgres", user=usuario, password=token,
                           sslmode="require", autocommit=True)


YO = spark.sql("SELECT current_user()").first()[0]
with conectar(w, YO) as con:
    print("Conectado como:", con.execute("SELECT current_user").fetchone()[0])
    print("Postgres      :", con.execute("SHOW server_version").fetchone()[0])

# COMMAND ----------

# MAGIC %md ## Conexión a Lakebase
# MAGIC Se autentica con un token OAuth de corta duración generado por el SDK; el usuario es quien ejecuta el notebook (dueño de la tabla).

# COMMAND ----------

import psycopg
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
YO = w.current_user.me().user_name
DATABASE = "databricks_postgres"


def conectar(w, usuario):
    token = w.postgres.generate_database_credential(endpoint=ENDPOINT_PG).token
    return psycopg.connect(host=PG_HOST, port=5432, dbname=DATABASE, user=usuario,
                           password=token, sslmode="require")


# COMMAND ----------

# MAGIC %md ## 1. Rol del service principal
# MAGIC Si el service principal aún no existe como rol de Postgres en la instancia, se crea (extensión `databricks_auth`). Si ya existe, no se toca.

# COMMAND ----------

with conectar(w, YO) as con:
    if not con.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (SP_ID,)).fetchone():
        con.execute("CREATE EXTENSION IF NOT EXISTS databricks_auth")
        con.execute("SELECT databricks_create_role(%s, 'service_principal')", (SP_ID,))
        print("Rol creado para el service principal:", SP_ID)
    else:
        print("El rol del service principal ya existe:", SP_ID)

# COMMAND ----------

# MAGIC %md ## 2. Tabla y permisos
# MAGIC Reglas que impone la propia base de datos (no dependen del agente):
# MAGIC - `email` siempre en minúsculas; `cantidad` mayor que 0; `motivo` y `estado` solo con valores válidos.
# MAGIC - Un mismo producto de un mismo pedido **no puede tener dos devoluciones abiertas** (pendiente o aprobada) a la vez.

# COMMAND ----------

DDL = f"""
CREATE SCHEMA IF NOT EXISTS ecommerce;
CREATE TABLE IF NOT EXISTS ecommerce.solicitudes_devolucion (
    solicitud_id  BIGSERIAL PRIMARY KEY,
    email         TEXT        NOT NULL,
    pedido_id     INT         NOT NULL,
    producto_id   INT         NOT NULL,
    cantidad      INT         NOT NULL DEFAULT 1,
    motivo        TEXT        NOT NULL,
    comentario    TEXT,
    estado        TEXT        NOT NULL DEFAULT 'pendiente',
    creada_en     TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (email = lower(email)),
    CHECK (cantidad > 0),
    CHECK (motivo IN ('producto_defectuoso', 'producto_equivocado', 'no_cumple_expectativas', 'llego_tarde', 'otro')),
    CHECK (estado IN ('pendiente', 'aprobada', 'rechazada', 'completada'))
);
-- Evita devoluciones abiertas duplicadas del mismo producto en el mismo pedido.
CREATE UNIQUE INDEX IF NOT EXISTS ux_devolucion_abierta
    ON ecommerce.solicitudes_devolucion (pedido_id, producto_id) WHERE estado IN ('pendiente', 'aprobada');
-- Consultas típicas del agente: "mis devoluciones" (por email, más recientes primero).
CREATE INDEX IF NOT EXISTS ix_devolucion_email ON ecommerce.solicitudes_devolucion (email, creada_en DESC);
-- Mínimo privilegio: el agente puede registrar y leer solicitudes, no borrarlas ni modificarlas.
GRANT USAGE ON SCHEMA ecommerce TO "{SP_ID}";
GRANT SELECT, INSERT ON ecommerce.solicitudes_devolucion TO "{SP_ID}";
GRANT USAGE ON SEQUENCE ecommerce.solicitudes_devolucion_solicitud_id_seq TO "{SP_ID}";
-- Para que el checkpointer cree (y sea dueño de) su propio schema de memoria.
GRANT CREATE ON DATABASE {DATABASE} TO "{SP_ID}";
"""
with conectar(w, YO) as con:
    con.execute(DDL)
print("✅ ecommerce.solicitudes_devolucion lista y permisos otorgados al service principal")

# COMMAND ----------

# MAGIC %md ## 3. Verificación
# MAGIC Comprueba que el service principal tiene **solo** `SELECT` e `INSERT`, y que las restricciones rechazan datos inválidos.
# MAGIC La prueba inserta filas marcadas `SMOKE TEST` y las borra al final (el dueño sí puede borrar).

# COMMAND ----------

with conectar(w, YO) as con:
    permisos = sorted(r[0] for r in con.execute(
        "SELECT privilege_type FROM information_schema.role_table_grants "
        "WHERE table_schema = 'ecommerce' AND table_name = 'solicitudes_devolucion' AND grantee = %s", (SP_ID,)))
    print("Permisos del service principal sobre la tabla:", permisos)
    assert permisos == ["INSERT", "SELECT"], "El agente debe tener únicamente SELECT e INSERT."

    INSERTAR = ("INSERT INTO ecommerce.solicitudes_devolucion (email, pedido_id, producto_id, cantidad, motivo, comentario) "
                "VALUES (%s, %s, %s, %s, %s, 'SMOKE TEST') RETURNING solicitud_id")
    nuevo_id = con.execute(INSERTAR, ("cliente@ejemplo.com", 1, 10, 1, "producto_defectuoso")).fetchone()[0]
    print("✅ inserción válida, solicitud_id =", nuevo_id)

    # Cada caso inválido debe ser rechazado por la base de datos
    casos = {"devolución abierta duplicada": ("cliente@ejemplo.com", 1, 10, 1, "otro"),
             "motivo inválido": ("cliente@ejemplo.com", 2, 11, 1, "porque_si"),
             "cantidad cero": ("cliente@ejemplo.com", 2, 11, 0, "otro"),
             "email con mayúsculas": ("Cliente@Ejemplo.com", 2, 11, 1, "otro")}
    for nombre, valores in casos.items():
        try:
            with con.transaction():                   # savepoint: un rechazo no invalida el resto
                con.execute(INSERTAR, valores)
            print(f"❌ NO se rechazó: {nombre}")
            raise AssertionError(nombre)
        except psycopg.errors.IntegrityError:
            print(f"✅ rechazado correctamente: {nombre}")

    for r in con.execute("SELECT solicitud_id, email, pedido_id, producto_id, motivo, estado FROM ecommerce.solicitudes_devolucion "
                         "WHERE comentario = 'SMOKE TEST'"):
        print("   fila de prueba:", r)
    con.execute("DELETE FROM ecommerce.solicitudes_devolucion WHERE comentario = 'SMOKE TEST'")
    print("Filas de prueba eliminadas.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Cómo la usa el agente
# MAGIC Una función UC **no puede escribir en Lakebase**; el agente necesita una *tool* Python que se conecte con su propio service principal.
# MAGIC Esquema recomendado (el `email` debe venir de la identidad autenticada, nunca de lo que escriba el usuario):
# MAGIC ```python
# MAGIC def registrar_devolucion(email: str, pedido_id: int, producto_id: int, cantidad: int, motivo: str, comentario: str = "") -> str:
# MAGIC     # 1) validar contra las tablas gold que el pedido/producto sea de ese cliente (detalle_pedido) y que esté 'entregado'
# MAGIC     # 2) insertar; el índice único evita duplicados abiertos
# MAGIC     with conectar(w, SP_ID) as con:
# MAGIC         fila = con.execute(
# MAGIC             "INSERT INTO ecommerce.solicitudes_devolucion (email, pedido_id, producto_id, cantidad, motivo, comentario) "
# MAGIC             "VALUES (lower(%s), %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING solicitud_id",
# MAGIC             (email, pedido_id, producto_id, cantidad, motivo, comentario)).fetchone()
# MAGIC     return f"Devolución registrada (N° {fila[0]})." if fila else "Ya existe una devolución abierta para ese producto."
# MAGIC ```

# COMMAND ----------

# DBTITLE 1,Prueba del service principal contra Lakebase
# MAGIC %md
# MAGIC # Proyecto E-COMMERCE · Prueba del service principal contra Lakebase
# MAGIC Antes de desplegar el agente, comprobamos **exactamente lo que hará el endpoint**: autenticarse como su service principal
# MAGIC (client id + secret) y operar sobre `ecommerce.solicitudes_devolucion`.
# MAGIC
# MAGIC | Debe poder | No debe poder |
# MAGIC |---|---|
# MAGIC | Conectarse a Lakebase como el service principal | `UPDATE`, `DELETE`, `TRUNCATE` ni `DROP` sobre las devoluciones |
# MAGIC | `INSERT` (lo que hace `registrar_devolucion`) | Guardar datos inválidos (motivo inventado, cantidad 0, email con mayúsculas) |
# MAGIC | `SELECT` (lo que hace `mis_devoluciones`) | |
# MAGIC | Crear su schema de memoria (`memoria_agente`) | |
# MAGIC
# MAGIC **Requisitos:** tabla creada con `ecommerce_lakebase_tabla.py` y un secret scope con `sp_client_id` y `sp_client_secret`.

# COMMAND ----------

# MAGIC %pip install -U databricks-sdk "psycopg[binary]>=3.1" --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md ## 1. Dos identidades
# MAGIC - `w` / `YO`: tú, dueño de la tabla (solo se usa para limpiar las filas de prueba).
# MAGIC - `w_sp` / `SP_ID`: el service principal del agente, autenticado con OAuth máquina a máquina, igual que en el endpoint.

# COMMAND ----------

import time

import psycopg
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
YO = w.current_user.me().user_name.lower()

# El restartPython de la celda de pip borró las variables: se recuperan de los widgets (que sí sobreviven).
SCOPE = dbutils.widgets.get("secret_scope").strip() or "proyecto_ecommerce"
LAKEBASE_PROJECT = dbutils.widgets.get("lakebase_project").strip()
LAKEBASE_BRANCH = dbutils.widgets.get("lakebase_branch").strip()

SP_ID = dbutils.widgets.get("sp_id").strip() or dbutils.secrets.get(SCOPE, "sp_client_id")

# Exactamente lo que hará el endpoint: autenticarse como el service principal con su client id y su secret.
w_sp = WorkspaceClient(host=w.config.host, auth_type="oauth-m2m",
                       client_id=dbutils.secrets.get(SCOPE, "sp_client_id"),
                       client_secret=dbutils.secrets.get(SCOPE, "sp_client_secret"))

ENDPOINT = f"projects/{LAKEBASE_PROJECT}/branches/{LAKEBASE_BRANCH}/endpoints/primary"


def conectar(cliente: WorkspaceClient, usuario: str, intentos: int = 3):
    """Conexión a Lakebase con un token OAuth de corta duración. Lakebase se suspende tras unos minutos sin uso:
    la primera conexión puede fallar mientras despierta, por eso se reintenta. autocommit: un error no invalida lo siguiente."""
    for intento in range(1, intentos + 1):
        try:
            host = cliente.postgres.get_endpoint(name=ENDPOINT).status.hosts.host
            return psycopg.connect(host=host, dbname="databricks_postgres", user=usuario, sslmode="require", autocommit=True,
                                   password=cliente.postgres.generate_database_credential(endpoint=ENDPOINT).token)
        except psycopg.OperationalError:
            if intento == intentos:
                raise
            time.sleep(5)


# COMMAND ----------

# MAGIC %md ## 2. Conexión y permisos del service principal
# MAGIC Primero se consultan los privilegios declarados (`has_table_privilege`) y después se **intentan** las operaciones: lo que cuenta es que la base de datos las acepte o las rechace.

# COMMAND ----------

resultados = []


def verificar(ok: bool, mensaje: str):
    print("✅" if ok else "❌", mensaje)
    resultados.append(ok)


TABLA = "ecommerce.solicitudes_devolucion"

with conectar(w_sp, SP_ID) as con:
    # Sale [REDACTED]: Databricks oculta en la salida cualquier valor guardado como secret, y el client id lo es.
    print("Conectado como el SP:", con.execute("SELECT current_user").fetchone()[0])

    privilegios = {p: con.execute("SELECT has_table_privilege(current_user, %s, %s)", (TABLA, p)).fetchone()[0]
                   for p in ("SELECT", "INSERT", "UPDATE", "DELETE", "TRUNCATE")}
    print("Privilegios sobre la tabla:", privilegios)
    verificar(privilegios == {"SELECT": True, "INSERT": True, "UPDATE": False, "DELETE": False, "TRUNCATE": False},
              "el agente solo tiene SELECT e INSERT (mínimo privilegio)")

    # --- Lo que hace registrar_devolucion (misma sentencia que usa el agente)
    INSERTAR = ("INSERT INTO ecommerce.solicitudes_devolucion (email, pedido_id, producto_id, cantidad, motivo, comentario) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING solicitud_id")
    PRUEBA = (YO, 0, 0, 1, "otro", "PRUEBA SERVICE PRINCIPAL")        # pedido 0 / producto 0: no existen, no chocan con datos reales
    fila = con.execute(INSERTAR, PRUEBA).fetchone()
    if fila:
        verificar(True, f"INSERT aceptado: devolución N° {fila[0]}")
    else:       # el índice único evita devoluciones abiertas duplicadas: ejecutar el notebook dos veces es seguro
        verificar(True, "INSERT idempotente: la devolución de prueba ya estaba abierta (ON CONFLICT DO NOTHING)")

    # --- Lo que hace mis_devoluciones
    filas = con.execute("SELECT solicitud_id, pedido_id, producto_id, cantidad, motivo, estado, creada_en::date "
                        "FROM ecommerce.solicitudes_devolucion WHERE email = %s ORDER BY creada_en DESC LIMIT 3", (YO,)).fetchall()
    for f in filas:
        print("  ", f)
    verificar(len(filas) >= 1, "SELECT devuelve las devoluciones del usuario")

    # --- Operaciones que el agente NO debe poder hacer.
    # Seguridad de la prueba: cada intento corre dentro de una transacción que SIEMPRE se deshace. Si por un GRANT de más
    # la base de datos aceptara el DELETE (sin WHERE) o el DROP, la prueba lo detecta pero no destruye datos reales.
    for sentencia in ("DELETE FROM ecommerce.solicitudes_devolucion",
                      "UPDATE ecommerce.solicitudes_devolucion SET estado = 'aprobada'",
                      "TRUNCATE ecommerce.solicitudes_devolucion",
                      "DROP TABLE ecommerce.solicitudes_devolucion"):
        try:
            with con.transaction():
                con.execute(sentencia)
                raise psycopg.Rollback()          # llegar aquí significa que fue aceptada: se deshace igualmente
            verificar(False, f"¡{sentencia.split()[0]} fue ACEPTADO (y se deshizo)! Revisa los GRANT del service principal")
        except psycopg.errors.InsufficientPrivilege as error:
            verificar(True, f"{sentencia.split()[0]} rechazado, como debe ser: {type(error).__name__}")

    # --- Datos inválidos: los rechaza la propia base de datos, no el agente
    for nombre, valores in {"motivo inventado": (YO, 0, 1, 1, "porque_si", None),
                            "cantidad cero": (YO, 0, 2, 0, "otro", None),
                            "email con mayúsculas": (YO.upper(), 0, 3, 1, "otro", None)}.items():
        try:
            con.execute(INSERTAR, valores)
            verificar(False, f"¡se aceptó un dato inválido: {nombre}!")
        except psycopg.errors.IntegrityError:
            verificar(True, f"dato inválido rechazado por la base de datos: {nombre}")

    # --- Memoria del agente: el checkpointer necesita crear su propio schema
    puede_crear = con.execute("SELECT has_database_privilege(current_user, current_database(), 'CREATE')").fetchone()[0]
    verificar(puede_crear, "puede crear su schema de memoria (CREATE sobre la base de datos)")

# COMMAND ----------

# MAGIC %md ## 3. Limpieza
# MAGIC El agente no puede borrar, así que las filas de prueba las elimina el dueño de la tabla (tú).

# COMMAND ----------

if LIMPIAR:
    with conectar(w, YO) as con:
        borradas = con.execute("DELETE FROM ecommerce.solicitudes_devolucion WHERE comentario = 'PRUEBA SERVICE PRINCIPAL'").rowcount
    print(f"Filas de prueba eliminadas por el dueño: {borradas}")
else:
    print("Limpieza omitida: las filas de prueba siguen en la tabla (comentario = 'PRUEBA SERVICE PRINCIPAL').")

# COMMAND ----------

# MAGIC %md ## 4. Resultado

# COMMAND ----------

assert all(resultados), "Hay verificaciones fallidas: revisa los ❌ de arriba antes de desplegar el agente."
print(f"✅ {len(resultados)} verificaciones correctas: el service principal puede registrar y leer devoluciones, y nada más.")

# COMMAND ----------

# DBTITLE 1,Prueba de la memoria del agente en Lakebase

assert SCOPE, "Indica el secret_scope con sp_client_id y sp_client_secret."

# COMMAND ----------

# MAGIC %md ## 1. Service principal y conexión a Lakebase
# MAGIC La memoria la escribe el service principal del agente, igual que en el endpoint.

# COMMAND ----------

import time
import uuid

import psycopg
from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks, CheckpointSaver
from langchain.agents import create_agent
from psycopg import sql

w = WorkspaceClient()
SP_ID = dbutils.widgets.get("sp_id").strip() or dbutils.secrets.get(SCOPE, "sp_client_id")
w_sp = WorkspaceClient(host=w.config.host, auth_type="oauth-m2m",
                       client_id=dbutils.secrets.get(SCOPE, "sp_client_id"),
                       client_secret=dbutils.secrets.get(SCOPE, "sp_client_secret"))
ENDPOINT = f"projects/{LAKEBASE_PROJECT}/branches/{LAKEBASE_BRANCH}/endpoints/primary"


def conectar(cliente: WorkspaceClient, usuario: str, intentos: int = 3):
    """Conexión a Lakebase con un token OAuth de corta duración. Lakebase se suspende tras unos minutos sin uso:
    la primera conexión puede fallar mientras despierta, por eso se reintenta."""
    for intento in range(1, intentos + 1):
        try:
            host = cliente.postgres.get_endpoint(name=ENDPOINT).status.hosts.host
            return psycopg.connect(host=host, dbname="databricks_postgres", user=usuario, sslmode="require", autocommit=True,
                                   password=cliente.postgres.generate_database_credential(endpoint=ENDPOINT).token)
        except psycopg.OperationalError:
            if intento == intentos:
                raise
            time.sleep(5)


# COMMAND ----------

# MAGIC %md ## 2. La memoria en acción
# MAGIC Mismo esquema que el agente productivo: `create_agent` + `checkpointer`. Aquí `tools=[]` para aislar la memoria de todo lo demás.

# COMMAND ----------

PROMPT = "Eres el asistente de atención al cliente de una tienda online peruana. Responde en español, en una línea."


def crear_agente(memoria):
    return create_agent(ChatDatabricks(endpoint=AGENT_LLM, temperature=0), tools=[], checkpointer=memoria,
                        system_prompt=PROMPT)


def preguntar(agente, hilo, texto):
    return agente.invoke({"messages": [{"role": "user", "content": texto}]}, hilo)["messages"][-1].content


hilo = {"configurable": {"thread_id": f"demo-{uuid.uuid4().hex[:8]}"}}
hilo_ajeno = {"configurable": {"thread_id": f"demo-{uuid.uuid4().hex[:8]}"}}
THREAD_ID = hilo["configurable"]["thread_id"]

with CheckpointSaver(project=LAKEBASE_PROJECT, branch=LAKEBASE_BRANCH, workspace_client=w_sp,
                     schema="memoria_agente") as memoria:
    memoria.setup()   # crea las tablas del checkpointer (solo la primera vez)
    agente = crear_agente(memoria)

    preguntar(agente, hilo, "Hola, soy de Cusco y quiero comprar algo de Hogar para regalar en diciembre.")
    turno2 = preguntar(agente, hilo, "¿De qué ciudad soy y qué categoría busco?")
    print("Turno 2:", turno2)
    print("\nEn el turno 2 solo mandamos UNA pregunta: el resto lo leyó de Lakebase por el thread_id", THREAD_ID)

    # Un agente NUEVO (como tras reiniciar el endpoint) con el mismo thread_id sigue la conversación.
    turno3 = preguntar(crear_agente(memoria), hilo, "¿Para qué mes era el regalo?")
    print("\nTurno 3 (agente nuevo, mismo thread_id):", turno3)

    # Otro thread_id: conversación distinta, sin ningún recuerdo.
    ajeno = preguntar(agente, hilo_ajeno, "¿De qué ciudad soy?")
    print("\nOtro thread_id:", ajeno)

# COMMAND ----------

# MAGIC %md ## 3. ¿Qué quedó guardado en Lakebase?
# MAGIC Se lista cada tabla del schema `memoria_agente` con su número **exacto** de filas, y cuántos checkpoints tiene esta conversación.
# MAGIC (`n_live_tup`, la estadística de PostgreSQL, es aproximada y puede mostrar 0 justo después de escribir.)

# COMMAND ----------

with conectar(w_sp, SP_ID) as con:
    tablas = [r[0] for r in con.execute(
        "SELECT relname FROM pg_stat_user_tables WHERE schemaname = 'memoria_agente' ORDER BY relname")]
    for tabla in tablas:
        filas = con.execute(sql.SQL("SELECT count(*) FROM {}.{}").format(sql.Identifier("memoria_agente"),
                                                                         sql.Identifier(tabla))).fetchone()[0]
        print(f"  memoria_agente.{tabla:<22} {filas} filas")
    checkpoints = con.execute("SELECT count(*) FROM memoria_agente.checkpoints WHERE thread_id = %s", (THREAD_ID,)).fetchone()[0]
    checkpoints_ajeno = con.execute("SELECT count(*) FROM memoria_agente.checkpoints WHERE thread_id = %s",
                                    (hilo_ajeno["configurable"]["thread_id"],)).fetchone()[0]
    print(f"\nCheckpoints de {THREAD_ID}: {checkpoints}   |   del otro thread_id: {checkpoints_ajeno}")

# COMMAND ----------

# MAGIC %md ## 4. Verificaciones
# MAGIC La memoria depende del LLM (con `temperature=0` es estable, pero no es una función pura): si algo falla, revisa la respuesta impresa arriba.

# COMMAND ----------

resultados = []


def verificar(ok: bool, mensaje: str):
    print("✅" if ok else "❌", mensaje)
    resultados.append(ok)


minusculas = lambda texto: str(texto).lower()
verificar("cusco" in minusculas(turno2) and "hogar" in minusculas(turno2), "turno 2: recuerda la ciudad y la categoría")
verificar("diciembre" in minusculas(turno3), "turno 3: un agente nuevo con el mismo thread_id sigue recordando")
verificar("cusco" not in minusculas(ajeno), "otro thread_id: no recuerda nada (conversaciones aisladas)")
verificar({"checkpoints", "checkpoint_blobs", "checkpoint_writes"} <= set(tablas), "las tablas del checkpointer existen en memoria_agente")
verificar(checkpoints > 0 and checkpoints_ajeno > 0, "cada conversación tiene sus propios checkpoints en Lakebase")

# COMMAND ----------

# MAGIC %md ## 5. Limpieza
# MAGIC Borra de Lakebase las dos conversaciones de la demo (el service principal es dueño del schema `memoria_agente`, así que sí puede).

# COMMAND ----------

if LIMPIAR:
    with CheckpointSaver(project=LAKEBASE_PROJECT, branch=LAKEBASE_BRANCH, workspace_client=w_sp,
                         schema="memoria_agente") as memoria:
        for h in (hilo, hilo_ajeno):
            memoria.delete_thread(h["configurable"]["thread_id"])
    with conectar(w_sp, SP_ID) as con:
        quedan = con.execute("SELECT count(*) FROM memoria_agente.checkpoints WHERE thread_id = ANY(%s)",
                             ([THREAD_ID, hilo_ajeno["configurable"]["thread_id"]],)).fetchone()[0]
    verificar(quedan == 0, "conversaciones de la demo eliminadas de Lakebase")
else:
    print("Limpieza omitida: las conversaciones de la demo siguen en memoria_agente.")

assert all(resultados), "Hay verificaciones fallidas: revisa los ❌ de arriba."
print(f"\n✅ {len(resultados)} verificaciones correctas: la memoria vive en Lakebase y está aislada por thread_id.")

# COMMAND ----------

# DBTITLE 1,Guardar el almacén elegido (lo leen los notebooks 09, 10, 11 y 12)
guardar_config(spark, FQ, almacen_estado="lakebase", secret_scope=SCOPE, lakebase_project=LAKEBASE_PROJECT, lakebase_branch=LAKEBASE_BRANCH)
display(spark.table(f"{FQ}.config_proyecto_ecommerce"))