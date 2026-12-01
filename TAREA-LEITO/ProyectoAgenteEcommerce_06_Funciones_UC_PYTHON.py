# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
dbutils.widgets.text("catalog", "", "Catalog (vacío = automático)")
dbutils.widgets.text("schema", "proyecto_ecommerce")
dbutils.widgets.text("dias_ventana", "90")       # ventana de ventas para evaluar_reposicion_stock
dbutils.widgets.text("lead_time_dias", "15")     # días de reposición del proveedor (supuesto por defecto)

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
DIAS_VENTANA = int(dbutils.widgets.get("dias_ventana"))
LEAD_TIME_DIAS = int(dbutils.widgets.get("lead_time_dias"))
FQ = f"{CATALOG}.{SCHEMA}"


# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {FQ}.calcular_precio_final(
  precio_unitario DOUBLE COMMENT 'Precio unitario del producto en soles (S/)',
  cantidad INT COMMENT 'Cantidad de unidades a comprar (mínimo 1)',
  segmento STRING COMMENT 'Segmento del cliente: VIP, Recurrente o Nuevo')
RETURNS DOUBLE
LANGUAGE PYTHON
COMMENT 'Total a pagar en soles aplicando descuento por segmento (VIP 15%, Recurrente 8%, Nuevo 5%) más descuento por volumen (3% desde 3 unidades, 5% desde 5). El descuento total tiene tope de 20%. Usar para: cuánto pagaría por 4 unidades, precio con mi descuento VIP.'
AS $$
if precio_unitario is None or cantidad is None or precio_unitario < 0 or cantidad < 1:
    return None

DESC_SEGMENTO = dict(vip=0.15, recurrente=0.08, nuevo=0.05)
desc_segmento = DESC_SEGMENTO.get((segmento or "").strip().lower(), 0.0)

if cantidad >= 5:
    desc_volumen = 0.05
elif cantidad >= 3:
    desc_volumen = 0.03
else:
    desc_volumen = 0.0

descuento = min(desc_segmento + desc_volumen, 0.20)
return round(precio_unitario * cantidad * (1 - descuento), 2)
$$""")
print("✅", f"{FQ}.calcular_precio_final  (Python)")

# COMMAND ----------

# MAGIC %md ## 2. desglosar_igv

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {FQ}.desglosar_igv(
  monto DOUBLE COMMENT 'Monto en soles (S/)',
  incluye_igv BOOLEAN COMMENT 'TRUE si el monto ya incluye IGV (precio final); FALSE si es el monto sin IGV')
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Desglosa un monto en base imponible, IGV (18% Perú) y total, en soles. Usar para: cuánto es el IGV de mi compra, precio sin IGV, necesito factura.'
AS $$
TASA_IGV = 0.18

if monto is None or monto < 0:
    return "Monto inválido: debe ser un número mayor o igual a 0."

if incluye_igv is None or incluye_igv:
    base = monto / (1 + TASA_IGV)
else:
    base = monto

igv = base * TASA_IGV
total = base + igv
return "Base imponible: S/ %.2f | IGV (18%%): S/ %.2f | Total: S/ %.2f" % (base, igv, total)
$$""")
print("✅", f"{FQ}.desglosar_igv  (Python)")

# COMMAND ----------

# MAGIC %md ## 3. estimar_fecha_entrega

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {FQ}.estimar_fecha_entrega(
  ciudad STRING COMMENT 'Ciudad de entrega: Lima, Trujillo, Chiclayo, Piura, Arequipa o Cusco',
  fecha_pedido STRING COMMENT 'Fecha del pedido, formato yyyy-MM-dd')
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Fecha estimada de entrega (yyyy-MM-dd) según la ciudad: Lima 2 días hábiles, Trujillo y Chiclayo 3, Piura y Arequipa 4, Cusco 5 (otras ciudades 6). No cuenta sábados, domingos ni feriados nacionales de Perú. Usar para: cuándo me llega, plazo de entrega a Cusco.'
AS $$
from datetime import date, timedelta
import unicodedata

FERIADOS = (
    "2026-11-01", "2026-12-08", "2026-12-09", "2026-12-25",
    "2027-01-01", "2027-03-25", "2027-03-26", "2027-05-01", "2027-06-07", "2027-06-29",
    "2027-07-23", "2027-07-28", "2027-07-29", "2027-08-06", "2027-08-30", "2027-10-08",
    "2027-11-01", "2027-12-08", "2027-12-09", "2027-12-25",
)
DIAS_POR_CIUDAD = dict(lima=2, trujillo=3, chiclayo=3, piura=4, arequipa=4, cusco=5)
DIAS_DEFAULT = 6

if ciudad is None or fecha_pedido is None:
    return None

clave = unicodedata.normalize("NFKD", ciudad.strip().lower())
clave = "".join(c for c in clave if not unicodedata.combining(c))
faltan = DIAS_POR_CIUDAD.get(clave, DIAS_DEFAULT)

try:
    dia = date.fromisoformat(fecha_pedido.strip())
except ValueError:
    return None

while faltan > 0:
    dia += timedelta(days=1)
    if dia.weekday() < 5 and dia.isoformat() not in FERIADOS:
        faltan -= 1
return dia.isoformat()
$$""")
print("✅", f"{FQ}.estimar_fecha_entrega  (Python)")

# COMMAND ----------

# MAGIC %md ## 4. clasificar_cliente

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {FQ}.clasificar_cliente(
  num_pedidos INT COMMENT 'Cantidad de pedidos válidos (sin cancelados) del cliente',
  total_gastado DOUBLE COMMENT 'Total gastado en soles (S/) en pedidos válidos')
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Clasifica al cliente por comportamiento de compra: VIP (8+ pedidos o S/ 20,000+ gastados), Recurrente (4+ pedidos o S/ 8,000+) o Nuevo. Incluye lo que le falta para subir de nivel. Usar para: qué nivel me corresponde, qué me falta para ser VIP.'
AS $$
if num_pedidos is None or total_gastado is None or num_pedidos < 0 or total_gastado < 0:
    return "Datos inválidos: pedidos y gasto deben ser mayores o iguales a 0."

VIP_PEDIDOS, VIP_GASTO = 8, 20000.0
REC_PEDIDOS, REC_GASTO = 4, 8000.0

if num_pedidos >= VIP_PEDIDOS or total_gastado >= VIP_GASTO:
    return "VIP | Ya alcanzó el nivel máximo."

if num_pedidos >= REC_PEDIDOS or total_gastado >= REC_GASTO:
    faltan_p = VIP_PEDIDOS - num_pedidos
    faltan_g = VIP_GASTO - total_gastado
    return "Recurrente | Para ser VIP le faltan %d pedidos o S/ %.2f en compras (lo que ocurra primero)." % (faltan_p, faltan_g)

faltan_p = REC_PEDIDOS - num_pedidos
faltan_g = REC_GASTO - total_gastado
return "Nuevo | Para ser Recurrente le faltan %d pedidos o S/ %.2f en compras (lo que ocurra primero)." % (faltan_p, faltan_g)
$$""")
print("✅", f"{FQ}.clasificar_cliente  (Python)")

# COMMAND ----------

# MAGIC %md ## 5. evaluar_reposicion_stock

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE FUNCTION {FQ}.evaluar_reposicion_stock(
  stock_actual INT COMMENT 'Unidades actuales en inventario',
  unidades_vendidas INT COMMENT 'Unidades vendidas en el período analizado',
  dias_periodo INT COMMENT 'Duración en días del período analizado (por ejemplo 30, 90)',
  lead_time_dias INT COMMENT 'Días que tarda el proveedor en reponer el producto')
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Evalúa el inventario de un producto: días de cobertura según su ritmo de venta, nivel (SIN STOCK, CRITICO, BAJO, OK, SOBRESTOCK) y unidades sugeridas a reponer para cubrir el lead time más 30 días de colchón. Usar para: hay que reponer este producto, cuánto stock me queda en días.'
AS $$
if (stock_actual is None or unidades_vendidas is None or dias_periodo is None
        or lead_time_dias is None or stock_actual < 0 or unidades_vendidas < 0
        or dias_periodo < 1 or lead_time_dias < 0):
    return "Datos inválidos: revise stock, ventas, período (>=1) y lead time."

COLCHON_DIAS = 30
UMBRAL_SOBRESTOCK = 180

if stock_actual == 0:
    nivel, cobertura_txt = "SIN STOCK", "0 días"
    venta_diaria = unidades_vendidas / float(dias_periodo)
elif unidades_vendidas == 0:
    return "SOBRESTOCK | Sin ventas en el período; cobertura indefinida | Reponer: 0 unidades."
else:
    venta_diaria = unidades_vendidas / float(dias_periodo)
    cobertura = stock_actual / venta_diaria
    cobertura_txt = "%.0f días" % cobertura
    if cobertura < lead_time_dias:
        nivel = "CRITICO"
    elif cobertura < lead_time_dias + COLCHON_DIAS:
        nivel = "BAJO"
    elif cobertura > UMBRAL_SOBRESTOCK:
        nivel = "SOBRESTOCK"
    else:
        nivel = "OK"

objetivo = venta_diaria * (lead_time_dias + COLCHON_DIAS)
reponer = 0 if nivel == "SOBRESTOCK" else max(0, int(round(objetivo - stock_actual)))
return "%s | Cobertura: %s | Venta diaria: %.2f u. | Reponer: %d unidades." % (nivel, cobertura_txt, venta_diaria, reponer)
$$""")
print("✅", f"{FQ}.evaluar_reposicion_stock  (Python)")

# COMMAND ----------

# MAGIC %md ## 6. Pruebas rápidas

# COMMAND ----------

display(spark.sql(f"""
SELECT
  {FQ}.calcular_precio_final(257.59, 5, 'VIP')                       AS precio_final,
  {FQ}.desglosar_igv(118.0, TRUE)                                    AS igv,
  {FQ}.estimar_fecha_entrega('Cusco', '2026-11-25')                  AS entrega_cusco,
  {FQ}.clasificar_cliente(5, 9500.0)                                 AS nivel,
  {FQ}.evaluar_reposicion_stock(40, 49, 90, 15)                      AS reposicion
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Tools del agente
# MAGIC ```python
# MAGIC from databricks_langchain import UCFunctionToolkit
# MAGIC FUNCS_PY = ["calcular_precio_final", "desglosar_igv", "estimar_fecha_entrega",
# MAGIC              "clasificar_cliente", "evaluar_reposicion_stock"]
# MAGIC tools = UCFunctionToolkit(function_names=[f"{FQ}.{n}" for n in FUNCS_PY]).tools
# MAGIC ```