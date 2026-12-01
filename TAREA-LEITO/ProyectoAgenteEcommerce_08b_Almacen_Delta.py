# Databricks notebook source
# MAGIC %md
# MAGIC # 08b · Almacén Delta (plan B cuando Lakebase no está disponible)
# MAGIC
# MAGIC **Úsalo SOLO si el notebook 08 te dijo «Lakebase no disponible».** Lakebase Autoscaling no existe en todas las nubes
# MAGIC ni regiones (en GCP está en Beta). Este notebook deja al agente funcionando igual, con:
# MAGIC
# MAGIC | Pieza | Con Lakebase (08) | Plan B (08b) |
# MAGIC |---|---|---|
# MAGIC | Solicitudes de devolución | tabla Postgres | tabla **Delta** en Unity Catalog, escrita vía SQL warehouse |
# MAGIC | Memoria de la conversación | `CheckpointSaver` durable | `InMemorySaver` (vive en el proceso del endpoint) |
# MAGIC | Identidad de escritura | service principal + secret scope | **igual** |
# MAGIC
# MAGIC **Limitaciones (honestas):** la memoria en proceso se pierde si el endpoint reinicia o escala a otra réplica, y una
# MAGIC confirmación pendiente (Confirmar / Cancelar) puede perderse en ese caso. Para producción con varias réplicas, usa Lakebase.
# MAGIC El control de «una sola devolución abierta por producto» se hace con un `NOT EXISTS` previo, no con un índice único.

# COMMAND ----------

# MAGIC %pip install -q "databricks-sdk==0.157.0"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("CATALOG", "", "Catalog (vacío = automático)")
dbutils.widgets.text("SCHEMA", "proyecto_ecommerce", "Schema")
dbutils.widgets.text("secret_scope", "proyecto_ecommerce")
dbutils.widgets.text("warehouse_id", "")      # vacío = el que registró el notebook 07, o uno disponible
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
SCOPE = dbutils.widgets.get("secret_scope").strip() or "proyecto_ecommerce"
FQ = f"{CATALOG}.{SCHEMA}"
TABLA = f"{FQ}.solicitudes_devolucion"

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
_cfg = dict(spark.table(f"{FQ}.config_proyecto_ecommerce").collect()) if spark.catalog.tableExists(f"{FQ}.config_proyecto_ecommerce") else {}
WAREHOUSE_ID = dbutils.widgets.get("warehouse_id").strip() or _cfg.get("warehouse_id") or resolver_warehouse(w)
print("Tabla     :", TABLA)
print("Warehouse :", WAREHOUSE_ID)

# COMMAND ----------

# DBTITLE 1,Service principal del agente + secret scope (igual que en el notebook 08)
from databricks.sdk.service import iam

SP_NOMBRE = "sp-proyecto-ecommerce"
sp = next(iter(w.service_principals.list(filter=f'displayName eq "{SP_NOMBRE}"')), None)
if sp is None:
    sp = w.service_principals.create(display_name=SP_NOMBRE)
    print("Service principal creado:", SP_NOMBRE)
SP_ID = sp.application_id
w.service_principals.patch(id=sp.id, schemas=[iam.PatchSchema.URN_IETF_PARAMS_SCIM_API_MESSAGES_2_0_PATCH_OP],
                           operations=[iam.Patch(op=iam.PatchOp.ADD, path="entitlements", value=[{"value": "workspace-access"}])])

if SCOPE not in [s.name for s in w.secrets.list_scopes()]:
    w.secrets.create_scope(scope=SCOPE)
if "sp_client_secret" not in [k.key for k in w.secrets.list_secrets(scope=SCOPE)]:
    secreto = w.service_principal_secrets_proxy.create(service_principal_id=sp.id)   # se ve una sola vez: va directo al scope
    w.secrets.put_secret(scope=SCOPE, key="sp_client_secret", string_value=secreto.secret)
    w.secrets.put_secret(scope=SCOPE, key="sp_client_id", string_value=SP_ID)
    print("Secret OAuth guardado en el scope", SCOPE)
print("Service principal:", SP_NOMBRE, "·", SP_ID)

# COMMAND ----------

# DBTITLE 1,Tabla Delta de devoluciones
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {TABLA} (
  solicitud_id BIGINT GENERATED ALWAYS AS IDENTITY COMMENT 'Número de la devolución',
  email        STRING    NOT NULL COMMENT 'Email del cliente (minúsculas)',
  pedido_id    INT       NOT NULL,
  producto_id  INT       NOT NULL,
  cantidad     INT       NOT NULL,
  motivo       STRING    NOT NULL,
  comentario   STRING,
  estado       STRING    NOT NULL DEFAULT 'pendiente' COMMENT 'pendiente, aprobada, rechazada o completada',
  creada_en    TIMESTAMP DEFAULT current_timestamp(),
  fecha_recojo DATE      COMMENT 'Día en que la tienda recoge el producto (opcional)')
COMMENT 'Solicitudes de devolución registradas por el agente (plan B sin Lakebase)'
TBLPROPERTIES ('delta.feature.allowColumnDefaults' = 'supported')""")

for nombre, regla in {"chk_cantidad": "cantidad > 0", "chk_email_minusculas": "email = lower(email)",
                      "chk_motivo": "motivo IN ('producto_defectuoso', 'producto_equivocado', 'no_cumple_expectativas', 'llego_tarde', 'otro')",
                      "chk_estado": "estado IN ('pendiente', 'aprobada', 'rechazada', 'completada')"}.items():
    try:
        spark.sql(f"ALTER TABLE {TABLA} ADD CONSTRAINT {nombre} CHECK ({regla})")
    except Exception as error:
        if "already exists" not in str(error).lower():
            raise
print("✅ tabla lista:", TABLA)

# COMMAND ----------

# DBTITLE 1,Permisos de mínimo privilegio para el service principal
from databricks.sdk.service.sql import WarehouseAccessControlRequest, WarehousePermissionLevel

spark.sql(f"GRANT USE CATALOG ON CATALOG `{CATALOG}` TO `{SP_ID}`")
spark.sql(f"GRANT USE SCHEMA ON SCHEMA {FQ} TO `{SP_ID}`")
spark.sql(f"GRANT SELECT, MODIFY ON TABLE {TABLA} TO `{SP_ID}`")        # lee y agrega; no borra tablas ni toca otros datos
w.warehouses.update_permissions(warehouse_id=WAREHOUSE_ID, access_control_list=[
    WarehouseAccessControlRequest(service_principal_name=SP_ID, permission_level=WarehousePermissionLevel.CAN_USE)])
print("✅ permisos otorgados al service principal")

# COMMAND ----------

# DBTITLE 1,Prueba como el service principal (lo mismo que hará el endpoint)
import time

w_sp = WorkspaceClient(host=w.config.host, auth_type="oauth-m2m",
                       client_id=dbutils.secrets.get(SCOPE, "sp_client_id"), client_secret=dbutils.secrets.get(SCOPE, "sp_client_secret"))


def como_sp(sql):
    r = w_sp.statement_execution.execute_statement(warehouse_id=WAREHOUSE_ID, statement=sql, wait_timeout="50s")
    assert r.status.state.value == "SUCCEEDED", r.status.error
    return r.result.data_array if r.result else None


como_sp(f"INSERT INTO {TABLA} (email, pedido_id, producto_id, cantidad, motivo, comentario) "
        "VALUES ('prueba@ejemplo.com', 0, 0, 1, 'otro', 'SMOKE TEST')")
print("✅ el service principal puede insertar y leer:", como_sp(f"SELECT solicitud_id, estado FROM {TABLA} WHERE comentario = 'SMOKE TEST' LIMIT 1"))
spark.sql(f"DELETE FROM {TABLA} WHERE comentario = 'SMOKE TEST'")       # limpieza con TU usuario (el SP no puede borrar)

# COMMAND ----------

# DBTITLE 1,Guardar el almacén elegido (lo leen los notebooks 09, 10, 11 y 12)
guardar_config(spark, FQ, almacen_estado="delta", secret_scope=SCOPE, warehouse_id=WAREHOUSE_ID)
display(spark.table(f"{FQ}.config_proyecto_ecommerce"))
