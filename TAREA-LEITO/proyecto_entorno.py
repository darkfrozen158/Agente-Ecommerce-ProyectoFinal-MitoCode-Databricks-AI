"""proyecto_entorno.py -- lo que hace que el proyecto corra en CUALQUIER workspace de Databricks (AWS, Azure o GCP).

Principio: nada del código asume un usuario, un catálogo, un modelo, un tipo de máquina ni una nube concreta.
Todo se DESCUBRE en el workspace donde se ejecuta, y si no se puede, el error dice exactamente qué hacer.

Solo usa la librería estándar + databricks-sdk (importado de forma perezosa), para poder importarse desde cualquier
notebook sin instalar nada.
"""
import os
import time

# ------------------------------------------------------------------------------------------------ catálogo y esquema
_CATALOGOS_DEL_SISTEMA = {"system", "samples", "hive_metastore", "information_schema"}
ESQUEMA_VOLUMEN = "volumen_data"
CARPETA_DOCS = "documents"


def resolver_catalogo(spark, valor: str = "") -> str:
    """Catálogo donde vive el proyecto.

    Orden: el que indiques en el widget -> el catálogo por defecto del workspace -> 'workspace' -> 'main' -> el primero
    disponible. El nombre del catálogo por defecto cambia entre workspaces (workspace, main, el nombre del workspace...),
    por eso no se escribe fijo en el código.
    """
    valor = (valor or "").strip()
    catalogos = [fila[0] for fila in spark.sql("SHOW CATALOGS").collect()]
    utilizables = [c for c in catalogos if c not in _CATALOGOS_DEL_SISTEMA and not c.startswith("__")]
    if valor:
        if valor not in catalogos:
            raise ValueError(f"El catálogo '{valor}' no existe o no tienes acceso. Catálogos visibles: {utilizables}")
        return valor
    actual = spark.sql("SELECT current_catalog()").first()[0]
    for candidato in [actual, "workspace", "main"] + utilizables:
        if candidato in utilizables:
            print(f"Catálogo automático: {candidato}  (para otro, escríbelo en el widget CATALOG)")
            return candidato
    raise RuntimeError("No hay ningún catálogo de Unity Catalog utilizable. Pide a un admin que cree uno o que te dé permisos.")


def preparar_esquema(spark, catalogo: str, esquema: str) -> str:
    """Crea (si faltan) el esquema, el volume de los PDFs y su carpeta. Devuelve la ruta de la carpeta de documentos."""
    try:
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalogo}`.`{esquema}`")
        spark.sql(f"CREATE VOLUME IF NOT EXISTS `{catalogo}`.`{esquema}`.`{ESQUEMA_VOLUMEN}`")
    except Exception as error:
        texto = str(error)
        if "storage root" in texto.lower() or "managed location" in texto.lower() or "MANAGED LOCATION" in texto:
            raise RuntimeError(
                f"El catálogo '{catalogo}' no tiene almacenamiento administrado asignado. Pide a un admin que lo cree con "
                "MANAGED LOCATION apuntando a un external location de TU nube (s3://… en AWS, abfss://… en Azure, "
                "gs://… en GCP), o usa otro catálogo en el widget CATALOG.") from error
        raise
    ruta = f"/Volumes/{catalogo}/{esquema}/{ESQUEMA_VOLUMEN}/{CARPETA_DOCS}"
    os.makedirs(ruta, exist_ok=True)
    return ruta


# ------------------------------------------------------------------------------------------------ modelos (LLM / embeddings)
# Los modelos pay-per-token cambian de nombre, se retiran y NO están en todas las nubes ni regiones. Se elige el primero
# que exista en este workspace.
LLM_AGENTE = ["databricks-meta-llama-3-3-70b-instruct", "databricks-llama-4-maverick", "databricks-gpt-oss-120b",
              "databricks-claude-sonnet-4-6", "databricks-claude-sonnet-4-5", "databricks-gpt-oss-20b"]
LLM_JUEZ = ["databricks-gpt-oss-120b", "databricks-llama-4-maverick", "databricks-meta-llama-3-3-70b-instruct",
            "databricks-claude-sonnet-4-6", "databricks-claude-sonnet-4-5", "databricks-gpt-oss-20b"]
EMBEDDINGS = ["databricks-qwen3-embedding-0-6b", "databricks-gte-large-en", "databricks-bge-large-en"]
_EMBEDDINGS_SOLO_INGLES = {"databricks-gte-large-en", "databricks-bge-large-en"}


def _endpoints(w=None) -> dict:
    """{nombre: tarea} de los endpoints de Model Serving visibles en el workspace."""
    if w is None:
        from databricks.sdk import WorkspaceClient

        w = WorkspaceClient()
    return {e.name: (e.task or "") for e in w.serving_endpoints.list()}


def resolver_llm(valor: str = "", rol: str = "agente", evitar: str = "", w=None) -> str:
    """Nombre del endpoint de LLM a usar. valor vacío = automático. rol: 'agente' o 'juez'.
    evitar: el juez debería ser un modelo distinto del agente (si hay alternativa)."""
    valor = (valor or "").strip()
    disponibles = _endpoints(w)
    if valor:
        if disponibles and valor not in disponibles:
            chat = sorted(n for n, t in disponibles.items() if t == "llm/v1/chat")
            raise ValueError(f"El endpoint '{valor}' no existe en este workspace. Endpoints de chat disponibles: {chat}")
        return valor
    preferidos = LLM_JUEZ if rol == "juez" else LLM_AGENTE
    elegibles = [n for n in preferidos if n in disponibles]
    if not elegibles:   # ningún preferido: cualquier modelo de chat alojado por Databricks
        elegibles = sorted(n for n, t in disponibles.items() if t == "llm/v1/chat" and n.startswith("databricks-"))
    if not elegibles:
        raise RuntimeError(
            "Este workspace no tiene ningún endpoint de chat de Foundation Model APIs (pay-per-token) disponible; "
            "suele pasar en regiones sin esa función. Opciones: usar un workspace en otra región, crear un endpoint con "
            "provisioned throughput o un external model, y pasar su nombre en el widget AGENT_LLM / JUDGE_LLM.")
    distinto = [n for n in elegibles if n != evitar]
    elegido = (distinto or elegibles)[0]
    print(f"LLM {rol} automático: {elegido}")
    return elegido


def resolver_embedding(valor: str = "", w=None) -> str:
    """Modelo de embeddings para Vector Search. Prefiere uno multilingüe (los PDFs están en español)."""
    valor = (valor or "").strip()
    disponibles = _endpoints(w)
    if valor:
        if disponibles and valor not in disponibles:
            raise ValueError(f"El endpoint de embeddings '{valor}' no existe en este workspace. "
                             f"Disponibles: {sorted(n for n, t in disponibles.items() if 'embed' in t or 'embed' in n)}")
        return valor
    elegidos = [n for n in EMBEDDINGS if n in disponibles]
    if not elegidos:
        raise RuntimeError("No hay un endpoint de embeddings de Databricks en este workspace. Crea uno (provisioned "
                           "throughput o external model) y pasa su nombre en el widget EMBEDDING.")
    if elegidos[0] in _EMBEDDINGS_SOLO_INGLES:
        print(f"⚠️  Embeddings '{elegidos[0]}' es solo inglés y tus PDFs están en español: la recuperación será peor. "
              "Si tu región tiene un modelo multilingüe, indícalo en el widget EMBEDDING.")
    print(f"Embeddings automático: {elegidos[0]}")
    return elegidos[0]


# ------------------------------------------------------------------------------------------------ SQL warehouse
def resolver_warehouse(w, valor: str = "") -> str:
    """SQL warehouse para Genie y para el agente. Prefiere serverless; si no hay ninguno, intenta crear uno."""
    valor = (valor or "").strip()
    if valor:
        return valor
    lista = list(w.warehouses.list())
    elegido = (next((x for x in lista if getattr(x, "enable_serverless_compute", False)), None)
               or next((x for x in lista if str(getattr(x, "warehouse_type", "")).endswith("PRO")), None)
               or next(iter(lista), None))
    if elegido:
        return elegido.id
    from databricks.sdk.service.sql import CreateWarehouseRequestWarehouseType as Tipo

    base = dict(name="proyecto_ecommerce_wh", cluster_size="2X-Small", min_num_clusters=1, max_num_clusters=1,
                auto_stop_mins=10, warehouse_type=Tipo.PRO)
    try:
        return w.warehouses.create_and_wait(enable_serverless_compute=True, **base).id
    except Exception:
        return w.warehouses.create_and_wait(enable_serverless_compute=False, **base).id


# ------------------------------------------------------------------------------------------------ jobs (serverless o clúster)
_PISTAS_SIN_COMPUTO = ("serverless", "compute", "cluster", "environment", "node type", "node_type")


def _con_cluster(w, config: dict) -> dict:
    """Misma definición de job, pero con un job cluster. select_node_type / select_spark_version eligen un tipo de
    máquina que EXISTE en la nube del workspace (i3 en AWS, Standard_DS en Azure, n2 en GCP): no se escribe ninguno."""
    from databricks.sdk.service import compute, jobs

    nodo = w.clusters.select_node_type(local_disk=True, min_memory_gb=16)
    version = w.clusters.select_spark_version(latest=True, long_term_support=True)
    cluster = compute.ClusterSpec(spark_version=version, node_type_id=nodo, num_workers=1,
                                  data_security_mode=compute.DataSecurityMode.SINGLE_USER,
                                  single_user_name=w.current_user.me().user_name)
    nueva = dict(config)
    nueva["job_clusters"] = [jobs.JobCluster(job_cluster_key="principal", new_cluster=cluster)]
    nueva["tasks"] = [jobs.Task(**{**{k: v for k, v in vars(t).items() if not k.startswith("_") and v is not None},
                                   "job_cluster_key": "principal"}) for t in config["tasks"]]
    print(f"Job con clúster: nodo {nodo}, runtime {version}")
    return nueva


def _aplicar_job(w, config: dict) -> int:
    from databricks.sdk.service import jobs

    existente = next(iter(w.jobs.list(name=config["name"])), None)
    if existente:
        w.jobs.reset(job_id=existente.job_id, new_settings=jobs.JobSettings(**config))
        print("Job actualizado:", existente.job_id)
        return existente.job_id
    job_id = w.jobs.create(**config).job_id
    print("Job creado:", job_id)
    return job_id


def crear_o_actualizar_job(w, config: dict) -> int:
    """Crea/actualiza el job SIN definir compute (serverless). Si el workspace no tiene serverless, usa un job cluster."""
    try:
        return _aplicar_job(w, config)
    except Exception as error:
        if not any(p in str(error).lower() for p in _PISTAS_SIN_COMPUTO):
            raise
        print("Serverless no disponible al crear el job; se usa un clúster clásico.")
        return _aplicar_job(w, _con_cluster(w, config))


def correr_job(w, job_id: int, config: dict):
    """Ejecuta el job y espera. Si falla por falta de compute serverless, lo convierte a job cluster y reintenta una vez."""
    try:
        corrida = w.jobs.run_now(job_id=job_id).result()
        mensaje = (corrida.state.state_message or "") if corrida.state else ""
        resultado = corrida.state.result_state.value if corrida.state and corrida.state.result_state else ""
        fallo_compute = resultado != "SUCCESS" and any(p in mensaje.lower() for p in _PISTAS_SIN_COMPUTO)
    except Exception as error:
        if not any(p in str(error).lower() for p in _PISTAS_SIN_COMPUTO):
            raise
        corrida, fallo_compute = None, True
    if fallo_compute:
        print("El job no pudo obtener compute serverless; se reintenta con un clúster clásico.")
        _aplicar_job(w, _con_cluster(w, config))
        corrida = w.jobs.run_now(job_id=job_id).result()
    return corrida


# ------------------------------------------------------------------------------------------------ Lakebase
def lakebase_disponible(w) -> tuple[bool, str]:
    """¿Este workspace puede usar Lakebase Autoscaling? Lakebase Autoscaling no está en todas las regiones (y en GCP está
    en Beta). Devuelve (disponible, motivo)."""
    try:
        if not hasattr(w, "postgres"):
            return False, "la versión del SDK no incluye la API de Lakebase Autoscaling"
        list(w.postgres.list_projects())
        return True, "ok"
    except Exception as error:
        return False, str(error)[:300]


def guardar_config(spark, fq: str, **valores) -> None:
    """Upsert de claves en {fq}.config_proyecto_ecommerce (la tabla clave/valor que comparten los notebooks)."""
    spark.sql(f"CREATE TABLE IF NOT EXISTS {fq}.config_proyecto_ecommerce (clave STRING, valor STRING)")
    claves = ", ".join(f"'{k}'" for k in valores)
    spark.sql(f"DELETE FROM {fq}.config_proyecto_ecommerce WHERE clave IN ({claves})")
    filas = ", ".join(f"('{k}', '{str(v).replace(chr(39), chr(39) * 2)}')" for k, v in valores.items())
    spark.sql(f"INSERT INTO {fq}.config_proyecto_ecommerce VALUES {filas}")


def esperar(condicion, intentos: int = 30, pausa: int = 10):
    for _ in range(intentos):
        resultado = condicion()
        if resultado:
            return resultado
        time.sleep(pausa)
    return None
