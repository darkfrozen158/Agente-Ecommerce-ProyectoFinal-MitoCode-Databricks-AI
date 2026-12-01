"""App de E-COMMERCE: interfaz de chat delante del endpoint del agente (Model Serving).

La App no contiene al agente: lo consulta con su propia identidad (service principal de la App) y le pasa
QUIÉN es el usuario y QUÉ ROL tiene. Ninguno de los dos sale del texto del chat ni del navegador:
  - el email sale del login de Databricks (encabezado X-Forwarded-Email);
  - el rol sale de una lista de la App (variable ANALISTAS): quien no está en la lista es "cliente".
El rol "analista" habilita Genie y el inventario; sin él, el agente rechaza esas herramientas.

Para probar en local: SERVING_ENDPOINT=<endpoint> USUARIO_LOCAL=<email> uvicorn app:app --port 8000
"""
import csv
import io
import json
import os
import re
from pathlib import Path
from typing import Literal

from databricks.sdk import WorkspaceClient
from databricks_openai import DatabricksOpenAI
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

ENDPOINT = os.environ["SERVING_ENDPOINT"]          # valueFrom: el recurso del endpoint en app.yaml
TIENDA = os.getenv("TIENDA_NOMBRE", "Mi Tienda Online")
ANALISTAS = {e.strip().lower() for e in os.getenv("ANALISTAS", "").split(",") if e.strip()}
EMAIL_CLIENTE_DEMO = os.getenv("EMAIL_CLIENTE_DEMO", "").strip().lower()    # solo demostración (ver app.yaml)
w = WorkspaceClient()
openai = DatabricksOpenAI(workspace_client=w)        # cliente OpenAI autenticado con la identidad de la App
app = FastAPI()
INDEX = Path(__file__).parent / "static" / "index.html"

# Cómo se le muestra al usuario cada tool: en su idioma, no con el nombre técnico.
ETIQUETAS = {
    "mis_pedidos": "Revisó tus pedidos",
    "detalle_pedido": "Revisó el detalle de tu pedido",
    "buscar_productos": "Buscó en el catálogo",
    "mi_resumen_compras": "Revisó tu resumen de compras",
    "reputacion_producto": "Revisó las reseñas del producto",
    "calcular_precio_final": "Calculó tu precio con descuento",
    "desglosar_igv": "Desglosó el IGV",
    "estimar_fecha_entrega": "Estimó la fecha de entrega",
    "clasificar_cliente": "Revisó tu nivel de cliente",
    "evaluar_reposicion_stock": "Evaluó el inventario",
    "buscar_politicas": "Buscó en las políticas de la tienda",
    "consultar_genie": "Consultó a Genie",
    "registrar_devolucion": "Preparó tu devolución",      # se ejecuta solo cuando el usuario confirma
    "mis_devoluciones": "Revisó tus devoluciones",
}

# Las funciones UC que devuelven una tabla responden en CSV (encabezado + filas). Solo se interpreta como tabla si el
# encabezado es EXACTAMENTE el de la función: un mensaje de error de varias líneas nunca se mostrará como si fuera una tabla.
COLUMNAS_TABLA = {
    "mis_pedidos": {"pedido_id", "fecha_pedido", "estado", "total", "items"},
    "detalle_pedido": {"pedido_id", "estado", "fecha_pedido", "producto_id", "producto", "categoria", "cantidad",
                       "precio_unitario", "subtotal"},
    "buscar_productos": {"producto_id", "producto", "categoria", "precio", "stock", "puntaje_promedio", "num_reviews"},
    "mi_resumen_compras": {"nombre", "ciudad", "segmento", "pedidos_validos", "total_gastado", "ticket_promedio",
                           "ultima_compra", "categoria_favorita"},
    "reputacion_producto": {"producto_id", "producto", "categoria", "precio", "num_reviews", "puntaje_promedio",
                            "pct_positivas", "pct_negativas"},
}
MAX_FILAS = 20

# Texto que arma el agente al pedir confirmación (agente_ecommerce_proyecto.py, _pedir_confirmacion).
CONFIRMACION = re.compile(r"devolución de (\d+) unidad\(es\) del producto (\d+) del pedido (\d+) \(motivo: ([^)]+)\)")


def usuario(request: Request) -> dict:
    login = (request.headers.get("x-forwarded-email") or os.getenv("USUARIO_LOCAL", "")).strip().lower()
    nombre = request.headers.get("x-forwarded-preferred-username") or login.split("@")[0]
    return {"login": login, "nombre": nombre,
            "rol": "analista" if login in ANALISTAS else "cliente",
            # Identidad con la que se consulta al agente: la del cliente (en demostración, un cliente fijo).
            "email": EMAIL_CLIENTE_DEMO or login, "demo": bool(EMAIL_CLIENTE_DEMO and login)}


def etiqueta(nombre_tool: str) -> str:
    corto = nombre_tool.split("__")[-1]          # las UC Functions llegan como catalogo__schema__funcion
    return ETIQUETAS.get(corto, corto.replace("_", " "))


def tabla_csv(nombre_tool: str, salida: str) -> dict | None:
    try:
        filas = list(csv.reader(io.StringIO(salida.strip())))
    except csv.Error:
        return None
    if len(filas) < 2 or set(filas[0]) != COLUMNAS_TABLA[nombre_tool]:
        return None
    columnas = filas[0]
    datos = [f for f in filas[1:] if len(f) == len(columnas)][:MAX_FILAS]
    return {"tabla": {"tool": nombre_tool, "columnas": columnas, "filas": datos}} if datos else None


def detalle(nombre_tool: str, salida) -> dict | None:
    """Lo que la interfaz puede mostrar de una tool: fuentes del retriever, SQL y tabla de Genie, o la tabla de una función UC."""
    if not isinstance(salida, str):
        return None
    try:
        datos = json.loads(salida)
    except (TypeError, ValueError):
        datos = None
    if isinstance(datos, str):                   # algunos clientes devuelven el CSV como cadena JSON
        salida = datos
    if nombre_tool == "buscar_politicas" and isinstance(datos, list):
        return {"fuentes": sorted({d.get("metadata", {}).get("doc_uri", "") for d in datos} - {""})}
    if nombre_tool == "consultar_genie" and isinstance(datos, dict):
        return {"sql": datos.get("sql", ""), "columnas": datos.get("columnas", []), "filas": datos.get("filas", [])[:10]}
    if nombre_tool in COLUMNAS_TABLA:
        return tabla_csv(nombre_tool, salida)
    return None


def datos_confirmacion(texto: str) -> dict | None:
    """Los datos de la devolución, para que la interfaz los muestre como etiqueta y no como una frase larga."""
    m = CONFIRMACION.search(texto or "")
    if not m:
        return None
    return {"cantidad": int(m.group(1)), "producto_id": int(m.group(2)), "pedido_id": int(m.group(3)), "motivo": m.group(4)}


class Mensaje(BaseModel):
    texto: str = Field(min_length=1, max_length=2000)
    thread_id: str = Field(min_length=1, max_length=80)
    decision: Literal["aprobar", "rechazar"] | None = None      # cuando responde a una confirmación


class Opinion(BaseModel):
    trace_id: str = Field(min_length=1, max_length=200)
    util: bool
    comentario: str | None = Field(default=None, max_length=500)


@app.get("/")
def inicio():
    return FileResponse(INDEX)


@app.get("/api/yo")
def yo(request: Request):
    quien = usuario(request)
    return {"email": quien["email"], "nombre": quien["nombre"], "rol": quien["rol"], "demo": quien["demo"],
            "tienda": TIENDA}


@app.post("/api/chat")
def chat(mensaje: Mensaje, request: Request):
    quien = usuario(request)
    entradas = {"user": quien["email"], "rol": quien["rol"], "thread_id": mensaje.thread_id}
    if mensaje.decision:
        entradas["decision"] = mensaje.decision

    def eventos():
        nombres = {}                  # call_id -> nombre de la tool, para asociar cada resultado
        if not quien["email"]:
            yield sse({"tipo": "error", "texto": "No pude identificar tu sesión. Vuelve a iniciar sesión e inténtalo de nuevo."})
            yield sse({"tipo": "fin"})
            return
        try:
            stream = openai.responses.create(
                model=ENDPOINT, input=[{"role": "user", "content": mensaje.texto}], stream=True,
                extra_body={"custom_inputs": entradas, "databricks_options": {"return_trace": True}})
            for evento in stream:
                item = getattr(evento, "item", None)
                if evento.type == "response.output_item.done" and item is not None:
                    if item.type == "function_call":
                        nombres[item.call_id] = item.name.split("__")[-1]
                        yield sse({"tipo": "tool", "id": item.call_id, "nombre": nombres[item.call_id],
                                   "etiqueta": etiqueta(item.name)})
                    elif item.type == "function_call_output":
                        extra = detalle(nombres.get(item.call_id, ""), item.output)
                        yield sse({"tipo": "resultado", "id": item.call_id, "detalle": extra})
                    elif item.type == "message":
                        texto = "".join(getattr(c, "text", "") for c in item.content)
                        if (item.id or "").startswith("confirmar-"):
                            yield sse({"tipo": "confirmar", "texto": texto, "datos": datos_confirmacion(texto)})
                        else:
                            yield sse({"tipo": "mensaje", "texto": texto})
                trace_id = buscar_trace_id(evento)
                if trace_id:
                    yield sse({"tipo": "traza", "trace_id": trace_id})
        except Exception as error:
            yield sse({"tipo": "error", "texto": f"No pude completar la consulta: {error}"})
        yield sse({"tipo": "fin"})

    return StreamingResponse(eventos(), media_type="text/event-stream")


def buscar_trace_id(evento) -> str | None:
    """Con return_trace, el endpoint agrega la traza en databricks_output al final de la respuesta."""
    datos = getattr(evento, "databricks_output", None) or (getattr(evento, "model_extra", None) or {}).get("databricks_output")
    if isinstance(datos, dict):
        return (datos.get("trace") or {}).get("info", {}).get("trace_id")
    return None


@app.post("/api/opinion")
def opinion(op: Opinion, request: Request):
    """El "¿Te sirvió?" del usuario queda como assessment HUMAN en la traza."""
    import mlflow
    from mlflow.entities import AssessmentSource, AssessmentSourceType

    mlflow.set_tracking_uri("databricks")
    mlflow.log_feedback(trace_id=op.trace_id, name="util_para_el_usuario", value=op.util, rationale=op.comentario,
                        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN,
                                                source_id=usuario(request)["login"] or "anonimo"))
    return JSONResponse({"ok": True})


def sse(datos: dict) -> str:
    return f"data: {json.dumps(datos, ensure_ascii=False)}\n\n"