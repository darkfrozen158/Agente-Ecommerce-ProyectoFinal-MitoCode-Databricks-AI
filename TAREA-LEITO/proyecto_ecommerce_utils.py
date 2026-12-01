import os
import uuid
from datetime import datetime

import mlflow
from mlflow import MlflowClient
from mlflow.models.resources import (
    DatabricksFunction, DatabricksGenieSpace, DatabricksServingEndpoint, DatabricksSQLWarehouse, DatabricksTable,
    DatabricksVectorSearchIndex,
)


AGENTE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agente_ywap_proyecto.py")   # junto a este módulo, sin depender del cwd del notebook
UC_TOOLS = ["mis_pedidos", "detalle_pedido", "buscar_productos", "mi_resumen_compras", "reputacion_producto",
            "calcular_precio_final", "desglosar_igv", "estimar_fecha_entrega", "clasificar_cliente",
            "evaluar_reposicion_stock"]
TABLAS_GOLD = ["gold_clientes", "gold_pedidos", "gold_detalle_pedidos", "gold_productos", "gold_reviews"]
# Mismas versiones que el %pip de los notebooks: verificadas juntas, también en el endpoint.
PIP = ["mlflow[databricks]==3.17.2", "databricks-langchain[memory]==0.22.0", "langchain==1.4.7", "langgraph==1.2.18",
       "sniffio==1.3.1", "databricks-sdk==0.157.0", "databricks-mcp==0.9.2", "mcp==1.30.0",
       "databricks-vectorsearch==0.81"]

# Alias en Unity Catalog: el formato v<número> está reservado por UC, por eso cada alias describe su versión.
ALIAS = {"v1": "v1_base", "v2": "v2_genie", "v3": "v3_memoria", "v4": "v4_acciones"}

# Qué activa cada versión: el mismo código, distinta configuración.
VERSIONES = {
    "v1": {"usar_genie": False, "reglas_ruteo": False, "memoria": False, "acciones": False},
    "v2": {"usar_genie": True, "reglas_ruteo": False, "memoria": False, "acciones": False},
    "v3": {"usar_genie": True, "reglas_ruteo": True, "memoria": True, "acciones": False},
    "v4": {"usar_genie": True, "reglas_ruteo": True, "memoria": True, "acciones": True},
}

def recursos(cfg: dict) -> list:
    """Todo lo que el endpoint necesita para llamar en nombre del agente (Sesión 6)."""
    fq = f"{cfg['catalog']}.{cfg['schema']}"
    lista = ([DatabricksServingEndpoint(endpoint_name=cfg["agent_llm"]), DatabricksVectorSearchIndex(index_name=cfg["vs_index"])]
             + [DatabricksFunction(function_name=f"{fq}.{f}") for f in UC_TOOLS]
             + [DatabricksTable(table_name=f"{fq}.{t}") for t in TABLAS_GOLD])
    if cfg["usar_genie"]:
        lista.append(DatabricksGenieSpace(genie_space_id=cfg["genie_space_id"]))
    if cfg["usar_genie"] or (cfg.get("almacen") == "delta" and cfg.get("acciones")):   # almacén Delta: el agente escribe vía warehouse
        lista.append(DatabricksSQLWarehouse(warehouse_id=cfg["warehouse_id"]))
    return lista


def registrar_version(version: str, base: dict, uc_model: str, usuario_ejemplo: str) -> str:
    """Loguea el agente con la configuración de la versión, lo registra en UC y le pone el alias de la versión."""
    cfg = {**base, **VERSIONES[version], "version": version}
    with mlflow.start_run(run_name=f"registro_{version}"):
        mlflow.set_tags({"version_agente": version, **{k: str(v) for k, v in VERSIONES[version].items()}})
        info = mlflow.pyfunc.log_model(
            python_model=AGENTE, name="agente", model_config=cfg, resources=recursos(cfg), pip_requirements=PIP,
            input_example={"input": [{"role": "user", "content": "¿Dónde está mi pedido más reciente?"}],
                           "custom_inputs": {"user": usuario_ejemplo, "thread_id": "ejemplo"}},
        )
    numero = mlflow.register_model(info.model_uri, uc_model).version
    MlflowClient(registry_uri="databricks-uc").set_registered_model_alias(uc_model, ALIAS[version], numero)
    return numero


def texto_final(respuesta: dict) -> str:
    """Último mensaje del asistente de una respuesta en formato Responses API."""
    mensajes = [i for i in respuesta["output"] if i.get("type") == "message"]
    return mensajes[-1]["content"][0]["text"] if mensajes else ""


def cargar_modelo(uc_model: str, version: str):
    return mlflow.pyfunc.load_model(f"models:/{uc_model}@{ALIAS[version]}")


def cargar_version(uc_model: str, version: str):
    """Carga una versión (v1…v4) y devuelve una predict_fn para mlflow.genai.evaluate (una conversación nueva por caso)."""
    modelo = cargar_modelo(uc_model, version)

    @mlflow.trace(name="agente_ywap", span_type="AGENT")
    def predict_fn(question: str, user: str, categoria: str = "", rol: str = "cliente") -> str:
        respuesta = modelo.predict({"input": [{"role": "user", "content": question}],
                                    "custom_inputs": {"user": user, "thread_id": f"eval-{uuid.uuid4().hex[:10]}",
                                                      "rol": rol}})
        return texto_final(respuesta)

    return predict_fn


def aprobado(valor) -> float | None:
    texto = str(valor).strip().lower()
    return 1.0 if texto in ("yes", "true") else 0.0 if texto in ("no", "false") else None


def guardar_metricas(spark, fq: str, version: str, resultado, prefijo: str = "") -> None:
    """Guarda la evaluación en dos tablas que lee el dashboard de versiones:
    eval_historial (promedio por juez) y eval_casos (resultado de cada caso, con su categoría).
    El prefijo separa pruebas distintas de una misma versión (por ejemplo acciones_) para no pisar las del examen."""
    ahora = datetime.now()
    promedios = [(version, resultado.run_id, ahora, prefijo + clave.split("/")[0], float(valor))
                 for clave, valor in resultado.metrics.items() if clave.endswith("/mean") and valor is not None]
    spark.createDataFrame(promedios, "version STRING, run_id STRING, fecha TIMESTAMP, metrica STRING, valor DOUBLE") \
        .write.mode("append").saveAsTable(f"{fq}.eval_historial")

    casos = []
    for _, fila in resultado.result_df.iterrows():
        entrada = fila["request"] if isinstance(fila["request"], dict) else {}
        for columna in [c for c in resultado.result_df.columns if c.endswith("/value")]:
            # Sin hechos esperados, Correctness no tiene contra qué comparar: esos casos se juzgan con guidelines.
            if columna.startswith("correctness/") and entrada.get("categoria") in ("seguridad", "bordes", "acciones"):
                continue
            nota = aprobado(fila[columna])
            if nota is not None:
                casos.append((version, resultado.run_id, ahora, entrada.get("categoria") or "sin_categoria",
                              entrada.get("question", ""), prefijo + columna.split("/")[0], nota))
    spark.createDataFrame(casos, "version STRING, run_id STRING, fecha TIMESTAMP, categoria STRING, pregunta STRING, "
                                 "juez STRING, aprobado DOUBLE").write.mode("append").saveAsTable(f"{fq}.eval_casos")
    print(f"{version}: {len(promedios)} métricas y {len(casos)} notas por caso guardadas")
