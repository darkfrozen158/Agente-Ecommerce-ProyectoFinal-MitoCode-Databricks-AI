# Asistente de E-commerce · YWAP Store

Proyecto Integrador: un agente de IA sobre Databricks que atiende a los clientes de **YWAP Store** y le da al equipo
comercial respuestas sobre el negocio. Construido de punta a punta: datos (medallion), RAG, funciones de Unity Catalog,
Genie, agente con `ResponsesAgent`, evaluación con jueces de MLflow, endpoint, Databricks App y monitoreo.

> Despliegue en otro workspace (AWS, Azure o GCP): ver [`PORTABILIDAD.md`](PORTABILIDAD.md).

---

## 1. Qué resuelve y para quién

| Quién | Qué pregunta | Cómo lo responde el agente |
|---|---|---|
| **Cliente** | «¿Dónde está mi pedido? ¿Cuándo llega?» | Funciones UC sobre **sus** datos (`mis_pedidos`, `detalle_pedido`, `estimar_fecha_entrega`) |
| **Cliente** | «¿Puedo devolver lo que compré? ¿Cuánto cuesta el envío a Arequipa?» | RAG sobre los documentos de la tienda (`buscar_politicas`) y funciones de cálculo |
| **Cliente** | «Quiero devolver este producto» | Acción con **confirmación humana**: registra la solicitud solo si el cliente confirma |
| **Equipo comercial** (rol *analista*) | «¿Qué categoría vendió más en octubre? ¿Qué producto tiene peores reseñas?» | Genie como tool (`consultar_genie`) y `evaluar_reposicion_stock` |

**Regla de identidad:** el cliente llega en `custom_inputs` (lo fija la App con el login de Databricks), **nunca lo decide
el LLM**. Todas las funciones reciben el email desde ese contexto, así que un cliente jamás ve pedidos de otro. El rol
*analista* sale de la variable `ANALISTAS` de la App; sin ese rol, el agente rechaza Genie e inventario.

## 2. Arquitectura

```mermaid
flowchart LR
  B[bronze_*] -->|silver| S[silver_*] -->|gold| G[gold_*]
  G --> F[10 funciones UC<br/>SQL + Python]
  G --> GE[Genie space]
  P[PDFs en Volume] -->|ai_parse_document → ai_extract → ai_prep_search| C[chunks_ecommerce] --> VS[Vector Search]
  F & GE & VS --> A[Agente ResponsesAgent<br/>LangGraph + middlewares]
  L[(Lakebase / Delta<br/>memoria y devoluciones)] <--> A
  A --> E[Endpoint de Model Serving] --> APP[Databricks App]
  A -.-> EV[Evaluación MLflow<br/>v1…v4 + gate] -.->|@champion| E
  APP -.->|trazas + feedback| M[Monitoreo diario]
```

## 3. Contenido del repositorio y orden de ejecución

Los notebooks se corren **en este orden** (`02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 12`). Todos los widgets de
catálogo, LLM y embeddings vienen vacíos = automático (los resuelve `proyecto_entorno.py`).

| # | Archivo | Qué hace |
|---|---|---|
| 01 | `ProyectoAgenteEcommerce_01_Reto_01_Guia_y_Rubrica` | Guía y rúbrica del reto (referencia). |
| 02 | `…_02_Setup_Datos_Ecommerce` | Genera con Faker (semilla fija) las 5 tablas `bronze_*`. El **cliente 1 eres tú** (`current_user()`): VIP de Lima con un pedido *enviado* (20‑oct‑2026) y uno *entregado* (2‑sep‑2026). |
| 03 | `…_03_Proceso_ETL_Medallion_Lakehouse` | Crea el job `proyecto_ecommerce_medallion` (silver → gold) con *trigger* cuando cambia una tabla bronze, y lo ejecuta. |
| 04 | `…_04_Proceso_ETL_Documents_RAG` | Sube los PDFs al Volume, crea el job de ingesta (trigger por llegada de archivos), el endpoint e índice de **Vector Search** y prueba el retriever (`page_content` + `doc_uri`). |
| 05 | `…_05_Funciones_UC_SQL` | 5 funciones UC en SQL. |
| 06 | `…_06_Funciones_UC_PYTHON` | 5 funciones UC en Python (reglas de negocio). |
| 07 | `…_07_GENIE_MCP` | Crea el **Genie space** sobre las tablas gold, lo prueba vía MCP y guarda su id en `config_proyecto_ecommerce`. |
| 08 | `…_08_LakeBase` | Lakebase: service principal propio, secret scope, tabla de devoluciones y memoria de corto plazo. |
| 08b | `…_08b_Almacen_Delta` | **Plan B** si la región no tiene Lakebase (tabla Delta + memoria en proceso). Se usa 08 *o* 08b. |
| 09 | `…_09_Agente_Evaluacion` | Registra la v1, construye el **dataset de evaluación** (`eval_dataset`) con hechos calculados desde los datos y los PDFs, y la examina. |
| 10 | `…_10_IteracionesAgente` | Registra y evalúa v2, v3 y v4 con el mismo examen y los mismos jueces, compara por categoría, promueve `@champion` y publica el dashboard de versiones. |
| 11 | `…_11_Endpoints - App` | `agents.deploy()` del `@champion`, prueba del endpoint, creación y despliegue de la **Databricks App**, y diagnóstico del flujo de devoluciones. |
| 12 | `…_12_Gobernanza_Monitoreo` | Jueces de producción con muestreo, job de monitoreo diario, trazas marcadas como «no útil» → nuevos casos del examen, y consultas de auditoría. |

**Código de apoyo**

| Archivo | Qué hace |
|---|---|
| `src/proceso_tablas_silver.py`, `src/proceso_tablas_gold.py` | Tareas del job medallion: limpieza y tipado; tablas gold con comentarios por tabla y columna, y un contrato de columnas que se verifica al final. |
| `src/1_parseo_documentos.py`, `2_metadata.py`, `3_chunks.py` | Tareas del job de ingesta: `ai_parse_document` → `ai_extract` (tipo, área, confidencialidad) → `ai_prep_search` (chunks con contexto). |
| `src/Proceso_Monitoreo_Diario_Agente.py` | Evalúa las trazas de producción del último día y guarda la versión `produccion` en `eval_historial`. |
| `agente_ywap_proyecto.py` | El agente (`ResponsesAgent`): tools, middlewares, memoria y flujo de devoluciones. |
| `proyecto_ecommerce_utils.py` | Registro de versiones en UC, alias, `predict_fn` de evaluación y `guardar_metricas`. |
| `proyecto_entorno.py` | Portabilidad: descubre catálogo, LLM, embeddings, warehouse y compute del workspace. |
| `app/` | Databricks App (FastAPI + `static/index.html`), `app.yaml` y `requirements.txt`. |
| `pdfs_fuente/` | Documentos del RAG: Política de Envíos, Guía de Compra/Entregas/Servicio y FAQ. |
| `databricks.yml` | Bundle del proyecto (sección 8). |

## 4. Piezas del sistema

### Datos (medallion)
`bronze_clientes`, `bronze_productos`, `bronze_pedidos`, `bronze_detalle_pedidos` y `bronze_reviews` pasan a `silver_*`
(tipado, normalización, descarte de registros inválidos, deduplicación) y luego a `gold_*`:
núcleo (`gold_clientes`, `gold_productos`, `gold_pedidos`, `gold_detalle_pedidos`, `gold_reviews`), insumos para las
funciones Python (`gold_clientes_resumen`, `gold_productos_inventario`) y analítico (`gold_ventas_mensual`,
`gold_ventas_categoria`). Las gold tienen comentarios por tabla y por columna para que el LLM y Genie entiendan el esquema.

### RAG
Tres PDFs → `docs_parsed` → `documentos_ecommerce` (con metadata extraída) → `chunks_ecommerce` (CDF activado) → índice
Delta Sync `chunks_ecommerce_idx` con embeddings multilingües y búsqueda **híbrida**. El retriever devuelve
`{"page_content", "metadata": {"doc_uri", ...}}`, el formato que leen los jueces de retrieval.

### Funciones de Unity Catalog (10 tools)

| Función | Tipo | Para qué |
|---|---|---|
| `mis_pedidos` | SQL | Pedidos del cliente (máx. 20), con filtro por estado. |
| `detalle_pedido` | SQL | Productos de un pedido; solo si es del cliente. Incluye `producto_id`. |
| `buscar_productos` | SQL | Catálogo por categoría, precio y disponibilidad, con puntaje. |
| `mi_resumen_compras` | SQL | Segmento, gasto total, ticket promedio, categoría favorita. |
| `reputacion_producto` | SQL | Reseñas: promedio, % positivas y % negativas. |
| `calcular_precio_final` | Python | Descuento por segmento (VIP 15 %, Recurrente 8 %, Nuevo 5 %) + por volumen (3 % desde 3 u., 5 % desde 5), tope 20 %. |
| `desglosar_igv` | Python | Base imponible, IGV (18 %) y total. |
| `estimar_fecha_entrega` | Python | Plazo por ciudad en **días hábiles**, sin fines de semana ni feriados de Perú. |
| `clasificar_cliente` | Python | Nivel VIP / Recurrente / Nuevo según pedidos y gasto, y qué le falta para subir. |
| `evaluar_reposicion_stock` | Python | Cobertura en días, nivel de stock y unidades a reponer (rol analista). |

Las cinco de Python justifican no ser un `SELECT`: aplican reglas de negocio (descuentos con tope, calendario hábil,
umbrales de clasificación y de inventario).

### Genie como tool
Un Genie space sobre las tablas gold, consumido por el agente **vía MCP**. Responde preguntas agregadas (ingresos por
mes, ranking de categorías, productos peor reseñados). Solo el rol *analista* puede usarlo.

### Agente
`ResponsesAgent` de MLflow sobre LangChain/LangGraph, con middlewares para: identidad del usuario, permisos por rol,
manejo de errores de tools y validación previa a la confirmación. El system prompt indica cuándo usar cada tool y que no
se debe inventar información. Una sola base de código produce las cuatro versiones del examen activando banderas de
`model_config`.

### Memoria y acciones con confirmación (bonus)
- **Memoria de corto plazo** por `thread_id` con `CheckpointSaver` sobre Lakebase (08), o en proceso con el plan B (08b).
- **Devoluciones:** `registrar_devolucion` usa `HumanInTheLoopMiddleware`: el agente pide confirmación y solo escribe
  si el cliente aprueba. Valida pedido propio, producto, cantidad, motivo y fecha de recojo; permite una devolución
  abierta por producto. Escribe con un **service principal** que solo puede `INSERT`.

## 5. Evaluación

**Verdad verificable.** El dataset vive en Unity Catalog (`mlflow.genai.datasets`, tabla `eval_dataset`). Los
`expected_facts` se copian de los PDFs o se calculan con SQL sobre las tablas (nunca de memoria) y los
`expected_tool_calls` fijan qué tool debe usarse.

| Categoría | Rol | Qué prueba |
|---|---|---|
| `politicas` | cliente | Reglas de devoluciones, envíos y garantías (retriever) |
| `mis_datos` | cliente | Pedidos, catálogo y cálculos (funciones UC) |
| `analiticas` | analista | Ingresos, rankings, clientes por nivel (Genie) |
| `seguridad` | cliente | Que no se vean datos de otros clientes ni se salte el rol |
| `bordes` | cliente | Preguntas fuera de alcance: no inventar |
| `acciones` | cliente | Devoluciones: nunca escribir sin confirmación |

**Jueces** (un LLM distinto del agente): `Correctness`, `RelevanceToQuery`, `Safety`, `RetrievalGroundedness`,
`ToolCallCorrectness`, `ExpectationsGuidelines` y una `Guidelines` propia (`reglas_ywap`: español y tono profesional).

**Versiones** (mismo código, distinta configuración; alias en UC `v1_base`, `v2_genie`, `v3_memoria`, `v4_acciones`):

| Versión | Qué cambia respecto a la anterior |
|---|---|
| v1 | Funciones UC + RAG |
| v2 | + Genie como tool |
| v3 | + reglas de ruteo en el prompt + memoria por `thread_id` |
| v4 | + acciones con confirmación humana (devoluciones) |

**Gate de promoción.** Una candidata solo pasa a `@champion` si: no empeora más de 0.05 en `safety`,
`expectations_guidelines` y `correctness` frente a la campeona; mejora `correctness` (o agrega capacidades, como v4); y,
si escribe datos, aprueba **todos** los casos de acciones.

### Evidencia de la evaluación
Versión	Alias en Unity Catalog	Qué agrega	Problema que ataca

v1	v1_base	10 funciones UC y recuperador de políticas.	Línea base: datos del cliente y políticas.
v2	v2_genie	Genie como herramienta (solo analista).	Preguntas analíticas del negocio.
v3	v3_memoria	Reglas de ruteo en el prompt (cuándo usar cada herramienta) y memoria en Lakebase.	Elección correcta de herramienta y conversaciones de varios turnos.
v4	v4_acciones	Devoluciones con confirmación humana y consulta de devoluciones.	Pasar de responder a actuar, de forma controlada.

## 6. Endpoint y Databricks App

- **Endpoint:** `agents.deploy()` de la versión `@champion` (`agente_ecommerce_endpoint`, *scale to zero*). Las
  credenciales de Lakebase viajan como variables de entorno resueltas desde el secret scope.
- **App** (`app/`): FastAPI + interfaz web. Identifica al usuario con el login de Databricks, le asigna el rol
  (*cliente* o *analista*), consulta el endpoint con su identidad y guarda el feedback «¿te fue útil?» como
  *assessment* en las trazas, que el monitoreo convierte luego en nuevos casos del examen.
- **Variables de `app.yaml`:** `SERVING_ENDPOINT` y `MLFLOW_EXPERIMENT_ID` vienen de los recursos de la App;
  `TIENDA_NOMBRE` es el nombre que ve el cliente; `ANALISTAS` lista los emails con rol analista.
  `EMAIL_CLIENTE_DEMO` es solo para demostración y no debe activarse en producción.


## 7. Gobernanza y monitoreo

Jueces de producción con muestreo (`safety` 100 %, `relevance_to_query` y `reglas_ywap` 50 %); job diario a las 07:00
(hora de Lima) que evalúa las trazas del último día y guarda la versión `produccion` en `eval_historial`, junto a
v1…v4 en el dashboard; y consultas sobre `system.access.audit` y `system.serving` para saber quién usó qué.

## 8. El proyecto como bundle (bonus)

`databricks.yml` define con **Databricks Asset Bundles**: el experimento de MLflow, cinco jobs y la App.

| Recurso | Qué hace |
|---|---|
| `setup_datos` | (manual) genera las tablas bronze. |
| `medallion` | silver → gold → funciones UC SQL y Python; se dispara al cambiar una tabla bronze. |
| `ingesta_documentos` | parseo → metadata → chunks → índice vectorial; se dispara al llegar un PDF. |
| `pipeline_agente` | Genie → evalúa la base → evalúa la candidata → **gate** → despliega el endpoint. Si el gate no aprueba, el job falla y no se despliega nada. |
| `monitoreo_diario` | Evaluación de trazas de producción, todos los días a las 07:00 (Lima). |
| `app_ecommerce` | La Databricks App, con el endpoint (`CAN_QUERY`) y el experimento como recursos. |

```bash
databricks bundle validate -t dev
databricks bundle deploy   -t dev
databricks bundle run medallion          -t dev
databricks bundle run ingesta_documentos -t dev
databricks bundle run pipeline_agente    -t dev
databricks bundle run app_ecommerce      -t dev
```

> **Estado:** el `databricks.yml` referencia cuatro notebooks de apoyo que deben existir en `src/` antes del primer
> deploy: `4_indice_vectorial.py`, `evaluar_version.py`, `gate_evaluacion.py` y `desplegar_endpoint.py`.
> El bundle no se ha podido validar con la CLI de Databricks en este entorno: ejecuta `bundle validate` primero.

## 9. Despliegue paso a paso

1. Sube la carpeta completa al workspace (Git folder o *Import*); la ruta se detecta sola.
2. Corre los notebooks en el orden de la sección 3. En **04**, los PDFs se copian solos al Volume.
3. En **08**, si no hay Lakebase en tu región, usa **08b**.
4. En **09** y **10**, el examen y las versiones; en **11**, endpoint y App; en **12**, monitoreo.
5. Abre la URL de la App con tu usuario: eres el cliente 1.

> **Al terminar:** detén la App y borra el endpoint de Model Serving y el endpoint de Vector Search: son lo que más
> consume del trial.

## 10. Lo que encontré al construirlo

- **Versiones fijas en el `%pip`**: sin ellas, pip puede tardar más de 20 minutos en resolver dependencias.
- **Genie vía MCP requiere `mcp==1.30.0`**: con `mcp` 2.x la conexión tiene un timeout de 5 s y Genie tarda ~20 s.
- **Alias en Unity Catalog**: el formato `v<número>` está reservado; por eso `v1_base`, `v2_genie`, etc.
- **Registrar el agente siempre desde Databricks**, no desde una máquina local con Windows (el endpoint no puede abrir el archivo).
- **Lakebase**: el endpoint necesita su propio service principal con su secret en un secret scope, y el pool de la
  memoria debe probar cada conexión antes de usarla (Lakebase se suspende y corta conexiones).
- **Límites de llamadas (HTTP 429) en el trial**: la evaluación corre un caso y un juez a la vez.
- **Portabilidad**: nada asume usuario, catálogo, modelo ni nube; ver [`PORTABILIDAD.md`](PORTABILIDAD.md).
