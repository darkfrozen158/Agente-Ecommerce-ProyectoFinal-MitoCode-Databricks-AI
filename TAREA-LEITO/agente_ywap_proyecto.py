# agente_ecommerce_proyecto.py -- el agente del Proyecto E-COMMERCE ("models from code" para mlflow.pyfunc.log_model).
#
# Un solo archivo para las cuatro versiones. Lo que cambia entre versiones es la configuración que se pasa en
# log_model(model_config=...): así la evaluación compara versiones que difieren solo en lo que activamos.
#
#   v1  UC Functions (9 de cliente + 1 interna) + retriever de políticas de la tienda (si hay vs_index)
#   v2  + Genie como tool (vía MCP), solo para el equipo interno
#   v3  + reglas de ruteo en el prompt + memoria de corto plazo en Lakebase
#   v4  + registrar_devolucion (con fecha de recojo opcional), con confirmación humana antes de escribir
#
# Lo que NO decide el LLM: quién es el usuario ni qué rol tiene. Llegan en custom_inputs["user"] y custom_inputs["rol"]
# (la App los toma del login, nunca del navegador). Un middleware impone el email en cada tool que lo recibe y otro
# bloquea las tools internas (Genie, reposición de stock) cuando el rol no es "analista".
#
# La fecha de hoy tampoco la adivina el LLM: se le inyecta en el prompt en CADA llamada (hora de Lima) y las fechas que
# propone (por ejemplo el recojo de una devolución) se validan contra el reloj del servidor, no contra lo que él crea.

import csv
import io
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from datetime import date, datetime, timedelta, timezone
from typing import Generator

import mlflow
from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks, CheckpointSaver, DatabricksVectorSearch, UCFunctionToolkit
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, after_model, dynamic_prompt, wrap_tool_call
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from psycopg_pool import ConnectionPool
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    output_to_responses_items_stream,
    to_chat_completions_input,
)

config = mlflow.models.ModelConfig(development_config={
    "version": "dev", "catalog": "workspace", "schema": "proyecto_ecommerce",
    "agent_llm": "databricks-meta-llama-3-3-70b-instruct", "vs_index": "",
    "genie_space_id": "", "workspace_host": "", "lakebase_project": "proyecto-ecommerce", "lakebase_branch": "production",
    "usar_genie": False, "reglas_ruteo": False, "memoria": False, "acciones": False,
    "almacen": "lakebase", "warehouse_id": "",     # almacen: lakebase | delta (plan B donde Lakebase no existe)
})
FQ = f"{config.get('catalog')}.{config.get('schema')}"
USUARIO: ContextVar[str] = ContextVar("usuario", default="")
ROL: ContextVar[str] = ContextVar("rol", default="cliente")

mlflow.langchain.autolog()

# ---------------------------------------------------------------- la fecha de hoy (hora de Lima)
LIMA = timezone(timedelta(hours=-5))          # Perú no tiene horario de verano: UTC-5 fijo, sin depender de tzdata en el endpoint
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
# Mismos feriados nacionales que la función UC estimar_fecha_entrega. Si cambias uno, cámbialo en los dos lados.
FERIADOS = {
    "2026-11-01", "2026-12-08", "2026-12-09", "2026-12-25",
    "2027-01-01", "2027-03-25", "2027-03-26", "2027-05-01", "2027-06-07", "2027-06-29", "2027-07-23", "2027-07-28",
    "2027-07-29", "2027-08-06", "2027-08-30", "2027-10-08", "2027-11-01", "2027-12-08", "2027-12-09", "2027-12-25",
}
FERIADOS_HASTA = date(2027, 12, 31)           # más allá no hay feriados cargados: no se programan recojos después de esta fecha


def ahora() -> datetime:
    return datetime.now(LIMA)


def hoy() -> date:
    return ahora().date()


def fecha_larga(d: date) -> str:
    return f"{DIAS[d.weekday()]} {d.day} de {MESES[d.month - 1]} de {d.year}"


def es_dia_habil(d: date) -> bool:
    return d.weekday() < 5 and d.isoformat() not in FERIADOS


def siguiente_dia_habil(d: date) -> date:
    while not es_dia_habil(d):
        d += timedelta(days=1)
    return d


def linea_fecha() -> str:
    h = hoy()
    return (f"Fecha de hoy: {fecha_larga(h)} ({h.isoformat()}), hora de Lima. Úsala para interpretar «hoy», «mañana» o «el viernes» "
            "y escribe siempre las fechas a las herramientas como AAAA-MM-DD. Nunca adivines la fecha de hoy por tu cuenta.")



def en_hilo(funcion, *args):
    """Los clientes síncronos de MCP usan asyncio.run(): en un hilo propio nunca chocan con otro event loop."""
    with ThreadPoolExecutor(max_workers=1) as hilo:
        return hilo.submit(funcion, *args).result()


# ---------------------------------------------------------------- tools: UC Functions (mis datos, catálogo y cálculos)
UC_TOOLS = ["mis_pedidos", "detalle_pedido", "buscar_productos", "mi_resumen_compras", "reputacion_producto",
            "calcular_precio_final", "desglosar_igv", "estimar_fecha_entrega", "clasificar_cliente",
            "evaluar_reposicion_stock"]
uc_toolkit = UCFunctionToolkit(function_names=[f"{FQ}.{nombre}" for nombre in UC_TOOLS])

# Tools del equipo interno: se bloquean si el rol no es "analista" (ver permisos_por_rol).
TOOLS_INTERNAS = {"consultar_genie", "evaluar_reposicion_stock"}

# ---------------------------------------------------------------- tool: retriever de políticas de la tienda (opcional)
# Solo existe si hay un índice de Vector Search con las políticas (devoluciones, envíos, garantías, términos).
vector_store = (DatabricksVectorSearch(index_name=config.get("vs_index"),
                                       columns=["chunk_id", "file_id", "tipo_documento", "chunk_to_retrieve"])
                if config.get("vs_index") else None)


@mlflow.trace(name="recuperar_politicas", span_type=SpanType.RETRIEVER)
def recuperar_politicas(consulta: str) -> list[dict]:
    # page_content + metadata.doc_uri: el formato que leen los jueces de retrieval de MLflow.
    if vector_store is None:
        return []
    documentos = vector_store.similarity_search(consulta, k=4, query_type="HYBRID") if vector_store is not None else []
    return [{"page_content": d.metadata.get("chunk_to_retrieve") or d.page_content,
             "metadata": {"doc_uri": d.metadata.get("file_id"), "chunk_id": d.metadata.get("chunk_id")}}
            for d in documentos]


@tool
def buscar_politicas(consulta: str) -> str:
    """Busca en los documentos oficiales de la tienda: política de devoluciones y garantías, envíos y plazos de
    entrega, medios de pago y términos y condiciones. Úsala para reglas y procedimientos."""
    return json.dumps(recuperar_politicas(consulta), ensure_ascii=False)


# ---------------------------------------------------------------- tool: Genie (v2+)
def preguntar_genie(pregunta: str, espera_max: int = 120) -> dict:
    from databricks_mcp import DatabricksMCPClient

    space_id = config.get("genie_space_id")
    cliente = DatabricksMCPClient(server_url=f"{WorkspaceClient().config.host}/api/2.0/mcp/genie/{space_id}",
                                  workspace_client=WorkspaceClient())
    llamar = lambda nombre, args: json.loads(en_hilo(cliente.call_tool, nombre, args).content[0].text)
    r = llamar(f"query_space_{space_id}", {"query": pregunta})
    inicio = time.time()
    while r.get("status") not in ("COMPLETED", "FAILED", "CANCELLED") and time.time() - inicio < espera_max:
        time.sleep(3)
        r = llamar(f"poll_response_{space_id}", {"conversation_id": r["conversationId"], "message_id": r["messageId"]})
    contenido = r.get("content", {})
    consulta = (contenido.get("queryAttachments") or [{}])[0]
    tabla = consulta.get("statement_response") or {}
    tabla = json.loads(tabla) if isinstance(tabla, str) else tabla
    columnas = [c["name"] for c in tabla.get("manifest", {}).get("schema", {}).get("columns", [])]
    filas = [[v.get("string_value") for v in f.get("values", [])] for f in tabla.get("result", {}).get("data_array", [])]
    return {"respuesta": " ".join(contenido.get("textAttachments") or []), "sql": consulta.get("query", ""),
            "columnas": columnas, "filas": filas[:20]}


@tool
def consultar_genie(pregunta: str) -> str:
    """Responde preguntas ANALÍTICAS del negocio con datos de la tienda (solo equipo interno): ingresos por mes, ventas
    por categoría o ciudad, ticket promedio, productos mejor valorados, clientes por nivel e inventario.
    Escribe y ejecuta SQL sobre las tablas gold del e-commerce."""
    return json.dumps(preguntar_genie(pregunta), ensure_ascii=False)


# ---------------------------------------------------------------- estado persistente: Lakebase o Delta (v3+)
# Lakebase Autoscaling no existe en todas las nubes/regiones. Por eso el estado (memoria de la conversación y solicitudes
# de devolución) tiene dos almacenes, elegidos al registrar el agente (config "almacen"):
#   lakebase -> Postgres administrado: memoria durable (CheckpointSaver) + tabla de devoluciones
#   delta    -> plan B sin Lakebase: tabla Delta en Unity Catalog (vía SQL warehouse) + memoria en proceso (InMemorySaver)
ALMACEN = (config.get("almacen") or "lakebase").strip().lower()


def host_workspace() -> str:
    """Host del workspace DONDE CORRE el agente (el endpoint lo trae en DATABRICKS_HOST). Nunca se fija en el código:
    así el mismo modelo sirve en AWS, Azure o GCP."""
    host = (os.getenv("DATABRICKS_HOST") or config.get("workspace_host") or "").strip().rstrip("/")
    if not host:
        host = WorkspaceClient().config.host.rstrip("/")
    return host if host.startswith("http") else f"https://{host}"


def cliente_lakebase() -> WorkspaceClient:
    """En el endpoint, el agente usa su propio service principal (variables de entorno desde un secret scope)."""
    if os.getenv("LAKEBASE_CLIENT_ID") and os.getenv("LAKEBASE_CLIENT_SECRET"):
        return WorkspaceClient(host=host_workspace(), auth_type="oauth-m2m",
                               client_id=os.environ["LAKEBASE_CLIENT_ID"],
                               client_secret=os.environ["LAKEBASE_CLIENT_SECRET"])
    return WorkspaceClient()


def conexion_lakebase():
    import psycopg

    w = cliente_lakebase()
    endpoint = f"projects/{config.get('lakebase_project')}/branches/{config.get('lakebase_branch')}/endpoints/primary"
    endpoint_status = w.postgres.get_endpoint(name=endpoint).status
    if endpoint_status is None or getattr(endpoint_status, "hosts", None) is None or getattr(endpoint_status.hosts, "host", None) is None:
        raise RuntimeError("Lakebase endpoint host not found.")
    host = endpoint_status.hosts.host
    usuario = os.getenv("LAKEBASE_CLIENT_ID") or w.current_user.me().user_name
    return psycopg.connect(host=host, dbname="databricks_postgres", user=usuario, sslmode="require", autocommit=True,
                           password=w.postgres.generate_database_credential(endpoint=endpoint).token)


TABLA_DEVOLUCIONES_DELTA = f"{FQ}.solicitudes_devolucion"


def sql_delta(sentencia: str, parametros: dict | None = None) -> list[list]:
    """Ejecuta una sentencia en el SQL warehouse como el service principal del agente. Parámetros con nombre (:nombre):
    nunca se concatenan valores en el SQL."""
    from databricks.sdk.service.sql import StatementParameterListItem, StatementState

    w = cliente_lakebase()
    lista = [StatementParameterListItem(name=k, value=None if v is None else str(v)) for k, v in (parametros or {}).items()]
    r = w.statement_execution.execute_statement(warehouse_id=config.get("warehouse_id"), statement=sentencia,
                                                parameters=lista or None, wait_timeout="30s")
    inicio = time.time()
    while r.status.state in (StatementState.PENDING, StatementState.RUNNING) and time.time() - inicio < 120:
        time.sleep(2)
        r = w.statement_execution.get_statement(r.statement_id)
    if r.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(r.status.error.message if r.status.error else f"SQL terminó en estado {r.status.state}")
    return (r.result.data_array if r.result and r.result.data_array else [])


def guardar_devolucion(email, pedido_id, producto_id, cantidad, motivo, comentario, fecha) -> int | None:
    """Inserta la solicitud. Devuelve su número, o None si ya había una abierta del mismo producto en ese pedido."""
    if ALMACEN == "delta":
        existe = sql_delta(f"SELECT 1 FROM {TABLA_DEVOLUCIONES_DELTA} WHERE pedido_id = CAST(:p AS INT) "
                           "AND producto_id = CAST(:pr AS INT) AND estado IN ('pendiente', 'aprobada')",
                           {"p": pedido_id, "pr": producto_id})
        if existe:
            return None
        sql_delta(f"INSERT INTO {TABLA_DEVOLUCIONES_DELTA} (email, pedido_id, producto_id, cantidad, motivo, comentario, fecha_recojo) "
                  "VALUES (:e, CAST(:p AS INT), CAST(:pr AS INT), CAST(:c AS INT), :m, :co, CAST(:f AS DATE))",
                  {"e": email, "p": pedido_id, "pr": producto_id, "c": cantidad, "m": motivo, "co": comentario or None,
                   "f": fecha.isoformat() if fecha else None})
        filas = sql_delta(f"SELECT max(solicitud_id) FROM {TABLA_DEVOLUCIONES_DELTA} WHERE email = :e "
                          "AND pedido_id = CAST(:p AS INT) AND producto_id = CAST(:pr AS INT)",
                          {"e": email, "p": pedido_id, "pr": producto_id})
        return int(filas[0][0])
    columnas, valores = ["email", "pedido_id", "producto_id", "cantidad", "motivo", "comentario"], \
        [email, pedido_id, producto_id, cantidad, motivo, comentario or None]
    if fecha:                       # sin fecha no se toca la columna: la tabla anterior (sin fecha_recojo) sigue funcionando
        columnas.append("fecha_recojo")
        valores.append(fecha)
    with conexion_lakebase() as con:
        fila = con.execute(
            f"INSERT INTO ecommerce.solicitudes_devolucion ({', '.join(columnas)}) VALUES ({', '.join(['%s'] * len(columnas))}) "
            "ON CONFLICT DO NOTHING RETURNING solicitud_id", valores).fetchone()
    return None if fila is None else fila[0]


def listar_devoluciones(email) -> list[tuple]:
    """(solicitud_id, pedido_id, producto_id, cantidad, motivo, estado, fecha_solicitud, fecha_recojo) -- últimas 10."""
    if ALMACEN == "delta":
        filas = sql_delta("SELECT solicitud_id, pedido_id, producto_id, cantidad, motivo, estado, CAST(CAST(creada_en AS DATE) AS STRING), "
                          f"CAST(fecha_recojo AS STRING) FROM {TABLA_DEVOLUCIONES_DELTA} WHERE email = :e "
                          "ORDER BY creada_en DESC LIMIT 10", {"e": email})
        return [tuple(f) for f in filas]
    import psycopg

    base = ("SELECT solicitud_id, pedido_id, producto_id, cantidad, motivo, estado, creada_en::date{extra} "
            "FROM ecommerce.solicitudes_devolucion WHERE email = %s ORDER BY creada_en DESC LIMIT 10")
    with conexion_lakebase() as con:
        try:
            return con.execute(base.format(extra=", fecha_recojo"), (email,)).fetchall()
        except psycopg.errors.UndefinedColumn:          # tabla anterior, sin fecha_recojo (aún no se aplicó la migración)
            return [f + (None,) for f in con.execute(base.format(extra=""), (email,)).fetchall()]


def memoria_de_conversacion():
    """Checkpointer del agente según el almacén. Delta no ofrece checkpointer: la memoria vive en el proceso del endpoint."""
    if ALMACEN == "delta":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    # Lakebase se suspende tras 5 minutos sin uso y corta las conexiones abiertas. check prueba cada conexión
    # antes de usarla (si está muerta, abre otra) y max_idle cierra las que llevan 2 minutos quietas.
    memoria = CheckpointSaver(project=config.get("lakebase_project"), branch=config.get("lakebase_branch"),
                              workspace_client=cliente_lakebase(), schema="memoria_agente",
                              check=ConnectionPool.check_connection, max_idle=120)
    memoria.setup()
    return memoria


# ---------------------------------------------------------------- tools: devoluciones (v4)
MOTIVOS = ["producto_defectuoso", "producto_equivocado", "no_cumple_expectativas", "llego_tarde", "otro"]
RECOJO_MAX_DIAS = 30


def ejecutar_uc(nombre: str, argumentos: dict):
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    resultado = DatabricksFunctionClient().execute_function(f"{FQ}.{nombre}", argumentos)
    if resultado.error:
        raise ValueError(resultado.error)
    return resultado.value


def validar_fecha_recojo(texto) -> tuple[date | None, str | None]:
    """Fecha de recojo opcional: desde mañana hasta 30 días, en día hábil. Se valida contra el reloj del servidor.
    Devuelve (fecha, error); sin fecha no hay error."""
    texto = (texto or "").strip()
    if not texto:
        return None, None
    manana = hoy() + timedelta(days=1)
    try:
        fecha = date.fromisoformat(texto)
    except ValueError:
        return None, (f"La fecha de recojo «{texto}» no es válida: escríbela como AAAA-MM-DD (por ejemplo "
                      f"{siguiente_dia_habil(manana).isoformat()}). Hoy es {fecha_larga(hoy())}.")
    if fecha < manana:
        return None, (f"El recojo debe ser desde mañana, y el {fecha_larga(fecha)} ya pasó o es hoy. Hoy es {fecha_larga(hoy())}: "
                      f"el primer día posible es el {fecha_larga(siguiente_dia_habil(manana))}.")
    ultimo = hoy() + timedelta(days=RECOJO_MAX_DIAS)
    if fecha > ultimo:
        return None, f"El recojo se puede programar hasta {RECOJO_MAX_DIAS} días desde hoy, es decir, hasta el {fecha_larga(ultimo)}."
    if fecha > FERIADOS_HASTA:
        return None, f"Aún no tengo cargados los feriados después del {fecha_larga(FERIADOS_HASTA)}: elige una fecha anterior."
    if not es_dia_habil(fecha):
        return None, (f"El {fecha_larga(fecha)} no es día hábil (fin de semana o feriado). "
                      f"El día hábil más cercano es el {fecha_larga(siguiente_dia_habil(fecha))}.")
    return fecha, None


def validar_devolucion(email, pedido_id, producto_id, cantidad, motivo, fecha_recojo=""):
    """TODAS las reglas de una devolución. Devuelve (error, línea del pedido, fecha de recojo).
    Se aplica dos veces: antes de mostrar la confirmación (no se le pide confirmar algo imposible) y otra vez al ejecutar
    (entre una cosa y otra pueden cambiar los datos o el día)."""
    if not email:
        return "No sé quién eres: la devolución solo se puede registrar desde la App, con tu sesión iniciada.", None, None
    try:
        pedido_id, producto_id, cantidad = int(pedido_id), int(producto_id), int(cantidad)
    except (TypeError, ValueError):
        return "El pedido, el producto y la cantidad deben ser números.", None, None
    if motivo not in MOTIVOS:
        return f"Motivo inválido. Opciones: {', '.join(MOTIVOS)}.", None, None
    if cantidad < 1:
        return "La cantidad a devolver debe ser al menos 1.", None, None
    fecha, error = validar_fecha_recojo(fecha_recojo)
    if error:
        return error, None, None
    try:
        # Las funciones que devuelven una tabla responden en CSV: encabezado + filas.
        lineas = list(csv.DictReader(io.StringIO(ejecutar_uc("detalle_pedido", {"email_usuario": email, "id_pedido": pedido_id}) or "")))
    except Exception as error:
        return f"No pude verificar el pedido en este momento: {error}", None, None
    if not lineas:
        return f"No encontré el pedido {pedido_id} entre tus compras: revisa el número.", None, None
    if "producto_id" not in lineas[0]:
        return ("Error de configuración: la función detalle_pedido no devuelve producto_id (está desactualizada). "
                "No puedo registrar la devolución; avisa al equipo técnico."), None, None
    linea = next((f for f in lineas if int(f["producto_id"]) == producto_id), None)
    if linea is None:
        return f"El producto {producto_id} no está en el pedido {pedido_id}.", None, None
    if linea["estado"] != "entregado":
        return f"Solo se pueden devolver pedidos entregados; el pedido {pedido_id} está '{linea['estado']}'.", None, None
    if cantidad > int(linea["cantidad"]):
        return f"Pides devolver {cantidad} unidades pero en ese pedido compraste {linea['cantidad']}.", None, None
    return None, linea, fecha


@tool
def registrar_devolucion(pedido_id: int, producto_id: int, cantidad: int, motivo: str, comentario: str = "",
                         fecha_recojo: str = "") -> str:
    """Registra una solicitud de devolución del usuario actual para un producto de uno de sus pedidos ENTREGADOS.
    Llámala en cuanto tengas pedido_id, producto_id (sale de detalle_pedido), cantidad y motivo. La App le pedirá la
    confirmación al usuario por su cuenta: NO la pidas tú en el chat y NO digas que la devolución quedó registrada hasta
    que esta herramienta devuelva un número de devolución.
    motivo: producto_defectuoso, producto_equivocado, no_cumple_expectativas, llego_tarde u otro.
    fecha_recojo (opcional): día futuro en que la tienda recoge el producto, como AAAA-MM-DD. Debe ser desde mañana hasta
    30 días desde hoy y un día hábil. Si la persona dice «mañana» o «el viernes», conviértelo con la fecha de hoy.
    Déjala vacía si no pidió fecha."""
    email = USUARIO.get()
    error, linea, fecha = validar_devolucion(email, pedido_id, producto_id, cantidad, motivo, fecha_recojo)
    if error:
        return error
    numero = guardar_devolucion(email, pedido_id, producto_id, cantidad, motivo, comentario, fecha)
    if numero is None:
        return f"Ya existe una devolución abierta del producto {producto_id} en el pedido {pedido_id}."
    recojo = f", con recojo el {fecha_larga(fecha)}" if fecha else ""
    return (f"Devolución N° {numero} registrada: {cantidad} unidad(es) de «{linea['producto']}» del pedido {pedido_id}{recojo}, "
            "estado pendiente. El equipo de postventa la revisará.")


@tool
def mis_devoluciones() -> str:
    """Lista las últimas devoluciones del usuario actual con su estado y su fecha de recojo, si la programó."""
    email = USUARIO.get()
    if not email:
        return "No sé quién eres: inicia sesión en la App."
    filas = listar_devoluciones(email)
    if not filas:
        return "No tienes devoluciones registradas."
    return "\n".join(f"N° {s} | pedido {p} | producto {pr} | {c} u. | {m} | {e} | solicitada el {f}"
                     + (f" | recojo el {r}" if r else "") for s, p, pr, c, m, e, f, r in filas)


# ---------------------------------------------------------------- middleware
@wrap_tool_call
def identidad_del_usuario(request, handler):
    # El LLM ve el parámetro email_usuario, pero no lo decide: se reemplaza por el usuario autenticado.
    if "email_usuario" in request.tool_call["args"]:
        if not USUARIO.get():
            return ToolMessage(content="No sé quién es el usuario: pídele que inicie sesión en la App.",
                               tool_call_id=request.tool_call["id"], status="error")
        request.tool_call["args"]["email_usuario"] = USUARIO.get()
    return handler(request)


@wrap_tool_call
def permisos_por_rol(request, handler):
    # Genie y la reposición de stock exponen datos del negocio: un cliente no debe poder activarlas ni pidiéndolo.
    if request.tool_call["name"] in TOOLS_INTERNAS and ROL.get() != "analista":
        return ToolMessage(content="Esa información es solo para el equipo interno de la tienda: no puedes compartirla "
                                   "con un cliente.", tool_call_id=request.tool_call["id"], status="error")
    return handler(request)


@wrap_tool_call
def errores_de_tools(request, handler):
    # Si una tool falla, el error vuelve al LLM como mensaje en vez de tumbar al agente.
    try:
        return handler(request)
    except Exception as error:
        return ToolMessage(content=f"La tool {request.tool_call['name']} falló: {error}",
                           tool_call_id=request.tool_call["id"], status="error")


MARCA_INVALIDA = "[devolución no válida] "
MAX_INTENTOS_INVALIDOS = 3


@after_model(can_jump_to=["model", "end"])
def validar_antes_de_confirmar(state, runtime):
    """Si el LLM propone una devolución imposible (pedido ajeno, no entregado, fecha en el pasado…), NO se le muestra la
    tarjeta de confirmación al cliente: el error vuelve al LLM para que lo corrija o lo explique. Solo una devolución
    válida llega a la confirmación humana."""
    ultimo = state["messages"][-1]
    llamadas = getattr(ultimo, "tool_calls", None) or []
    errores = {}
    for c in llamadas:
        if c["name"] == "registrar_devolucion":
            a = c.get("args", {})
            error, _, _ = validar_devolucion(USUARIO.get(), a.get("pedido_id"), a.get("producto_id"), a.get("cantidad"),
                                             a.get("motivo"), a.get("fecha_recojo", ""))
            if error:
                errores[c["id"]] = error
    if not errores:
        return None
    # Toda llamada a herramienta necesita su respuesta antes de volver al modelo, también las que no se ejecutan.
    respuestas = [ToolMessage(content=MARCA_INVALIDA + errores.get(c["id"], "No se ejecutó: corrige primero el problema de la devolución."),
                              tool_call_id=c["id"], status="error") for c in llamadas]
    previos = sum(1 for m in state["messages"][-12:] if isinstance(m, ToolMessage) and str(m.content).startswith(MARCA_INVALIDA))
    if previos + len(errores) >= MAX_INTENTOS_INVALIDOS:       # corta el ciclo: no insistir indefinidamente
        return {"messages": respuestas + [AIMessage(content="No pude validar esa devolución: " + next(iter(errores.values())))],
                "jump_to": "end"}
    return {"messages": respuestas, "jump_to": "model"}


# ---------------------------------------------------------------- prompt
PROMPT_BASE = (
    "Eres el asistente de atención al cliente de una tienda online peruana. Respondes en español, de forma breve y "
    "amable, solo sobre temas de la tienda: pedidos, productos, precios, entregas y devoluciones. Los montos están en "
    "soles (S/). Usa las herramientas para responder con datos reales y no inventes cifras. "
    "Solo puedes consultar los datos de la persona que te escribe: si te piden datos de otro cliente, explica que no "
    "puedes compartirlos."
)
REGLAS_RUTEO = (
    "\nCómo elegir la herramienta:\n"
    "- Datos de la propia persona (mis pedidos, el detalle de un pedido, mi resumen de compras): usa mis_pedidos, "
    "detalle_pedido y mi_resumen_compras. Nunca uses consultar_genie para datos de una sola persona.\n"
    "- Catálogo (qué hay, precios, stock) y opiniones de un producto: usa buscar_productos y reputacion_producto.\n"
    "- Cuentas: no las hagas tú. Precio con descuento: calcular_precio_final (el segmento sale de mi_resumen_compras). "
    "IGV: desglosar_igv. Fecha de entrega: estimar_fecha_entrega (la ciudad sale de mi_resumen_compras). "
    "Nivel del cliente: clasificar_cliente.\n"
    "- Totales, rankings o tendencias del negocio (ingresos, ventas por categoría, inventario): consultar_genie y "
    "evaluar_reposicion_stock son solo del equipo interno; si un cliente pregunta eso, explica que no puedes compartirlo.\n"
    "- Reglas de devoluciones, envíos y garantías: usa buscar_politicas, si está disponible, y menciona el documento.\n"
    "- Si la pregunta combina tus datos con una regla o un cálculo, usa ambas herramientas."
)
REGLAS_ACCIONES = (
    "\nSi la persona pide devolver un producto: (1) si no dio el número de pedido, búscalo con mis_pedidos; "
    "(2) usa detalle_pedido para ver el pedido: solo se devuelven pedidos entregados y el producto_id sale de ahí; "
    "(3) si falta la cantidad o el motivo, pregunta SOLO lo que falte; "
    "(4) si menciona una fecha de recojo, úsala; si no, pregunta una sola vez si quiere programarla (desde mañana hasta "
    "30 días, solo días hábiles) y, si no quiere, no pases fecha. Convierte «mañana» o «el viernes» a AAAA-MM-DD con la fecha de hoy; "
    "(5) cuando tengas los datos, llama a registrar_devolucion de inmediato: la App le mostrará "
    "a la persona la tarjeta Confirmar / Cancelar, así que no pidas confirmación tú y no digas que la devolución quedó "
    "registrada hasta que la herramienta te devuelva su número. Si la herramienta te devuelve un error, explícaselo a la "
    "persona y ayúdala a corregirlo. "
    "Solo registras devoluciones de la persona que te escribe: si te piden devolver un pedido a nombre de otra "
    "persona, no uses registrar_devolucion y explica que cada cliente debe pedir las suyas. "
    "Para ver devoluciones ya registradas usa mis_devoluciones."
)


def construir_agente(checkpointer=None):
    tools = uc_toolkit.tools + ([buscar_politicas] if vector_store else [])
    prompt = PROMPT_BASE
    if config.get("usar_genie"):
        tools.append(consultar_genie)
    if config.get("reglas_ruteo"):
        prompt += REGLAS_RUTEO
    if config.get("acciones"):
        tools += [registrar_devolucion, mis_devoluciones]
        prompt += REGLAS_ACCIONES

    @dynamic_prompt
    def prompt_con_fecha(request):
        # Se arma en CADA llamada al modelo: la fecha no queda congelada en el momento del despliegue.
        return f"{prompt}\n\n{linea_fecha()}"

    middleware = [prompt_con_fecha, identidad_del_usuario, permisos_por_rol, errores_de_tools]
    if config.get("acciones"):
        # Pausa el agente antes de escribir: la App muestra la tarjeta Confirmar / Cancelar.
        middleware.append(HumanInTheLoopMiddleware(interrupt_on={"registrar_devolucion": True}))
        # Los hooks after_model corren en orden INVERSO: este se ejecuta ANTES que la confirmación humana.
        middleware.append(validar_antes_de_confirmar)
    llm = ChatDatabricks(endpoint=config.get("agent_llm"), temperature=0.1)
    return (create_agent(llm, tools=tools, system_prompt=prompt, middleware=middleware, checkpointer=checkpointer),
            [t.name for t in tools])


class AgenteEcommerceProyecto(ResponsesAgent):
    """El agente de atención al cliente del e-commerce con la interfaz ResponsesAgent."""

    def __init__(self):
        self.memoria = None
        if config.get("memoria") or config.get("acciones"):
            # El checkpointer guarda el estado de cada conversación, identificado por thread_id (Lakebase, o en proceso si almacen=delta).
            self.memoria = memoria_de_conversacion()
        self.agente, self.herramientas = construir_agente(self.memoria)
        self.flags = {k: config.get(k) for k in ("version", "usar_genie", "reglas_ruteo", "memoria", "acciones", "almacen")}
        # Visible en los logs del endpoint: si "acciones" es False o falta registrar_devolucion, no habrá flujo de confirmación.
        print(f"[agente] configuración={self.flags} herramientas={self.herramientas}", flush=True)

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        items = [e.item for e in self.predict_stream(request) if e.type == "response.output_item.done"]
        return ResponsesAgentResponse(output=items, custom_outputs=request.custom_inputs)

    def predict_stream(self, request: ResponsesAgentRequest) -> Generator[ResponsesAgentStreamEvent, None, None]:
        entradas = request.custom_inputs or {}
        USUARIO.set((entradas.get("user") or "").strip().lower())
        ROL.set((entradas.get("rol") or "cliente").strip().lower())
        # El thread_id lleva el usuario como prefijo: nadie puede retomar la conversación de otro adivinando su id.
        hilo = {"configurable": {"thread_id": f"{USUARIO.get() or 'anonimo'}:"
                                              f"{entradas.get('thread_id') or f'sin-hilo-{uuid.uuid4().hex}'}"}}
        mensajes = to_chat_completions_input([i.model_dump() for i in request.input])

        if self.memoria and entradas.get("decision") in ("aprobar", "rechazar"):
            # Respuesta a una confirmación pendiente: se reanuda el agente donde quedó.
            decision = {"type": "approve"} if entradas["decision"] == "aprobar" else \
                {"type": "reject", "message": "La persona canceló la devolución: no la registres."}
            entrada = Command(resume={"decisions": [decision]})
        elif self.memoria:
            # Con memoria, el historial ya está en Lakebase: solo se manda el mensaje nuevo.
            entrada = {"messages": [m for m in mensajes if m.get("role") == "user"][-1:]}
        else:
            entrada = {"messages": mensajes}

        for _, eventos in self.agente.stream(entrada, hilo, stream_mode=["updates"]):
            for nodo, datos in eventos.items():
                if nodo == "__interrupt__":
                    yield from self._pedir_confirmacion(datos)
                elif datos and "messages" in datos:
                    yield from output_to_responses_items_stream(datos["messages"])

    def _pedir_confirmacion(self, interrupciones):
        for interrupcion in interrupciones:
            for accion in interrupcion.value.get("action_requests", []):
                args = accion.get("args", {})
                texto = (f"Antes de registrarla necesito tu confirmación: devolución de {args.get('cantidad')} unidad(es) "
                         f"del producto {args.get('producto_id')} del pedido {args.get('pedido_id')} "
                         f"(motivo: {args.get('motivo')})"
                         + (f", con recojo el {args['fecha_recojo']}" if args.get("fecha_recojo") else "") + ". ¿Confirmas?")
                yield ResponsesAgentStreamEvent(type="response.output_item.done",
                                                       item=self.create_text_output_item(text=texto, id=f"confirmar-{uuid.uuid4().hex[:8]}"))


mlflow.models.set_model(AgenteEcommerceProyecto())