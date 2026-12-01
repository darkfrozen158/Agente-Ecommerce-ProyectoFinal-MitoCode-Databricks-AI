# Despliegue portable: AWS · Azure · GCP

Este proyecto corre en **cualquier workspace de Databricks** sin editar código. Nada asume un usuario, un catálogo, un modelo,
un tipo de máquina o una nube: todo se **descubre** en el workspace donde ejecutas (`proyecto_entorno.py`).

## Cómo desplegar en un workspace nuevo

1. Sube la carpeta completa del proyecto al workspace (Git folder o *Import*). **Da igual la ruta**: se detecta sola.
2. Ejecuta los notebooks en orden: `02 → 03 → 04 → 05 → 06 → 07 → 08` (o `08b`) `→ 09 → 10 → 11 → 12`.
3. Todos los widgets de catálogo / LLM / embeddings vienen **vacíos = automático**. Solo escribe un valor si quieres forzarlo.

## Qué cambió y por qué (cada punto era un bloqueo real al cambiar de workspace)

| Antes (atado a un workspace) | Ahora | Por qué importa |
|---|---|---|
| `/Users/leitopunk1903@hotmail.com/...` en 8 archivos | Ruta detectada desde el notebook en ejecución | Cualquier usuario / Git folder |
| Catálogo `workspace` fijo | `resolver_catalogo`: widget → catálogo por defecto → `workspace` → `main` → primero usable | El catálogo por defecto cambia entre workspaces |
| El volume `volumen_data` **nunca se creaba** | `preparar_esquema` crea esquema, volume y carpeta | Fallaba en un workspace limpio |
| LLM / juez / embeddings con nombre fijo | `resolver_llm`, `resolver_embedding`: el primero disponible de una lista | Los modelos pay-per-token no están en todas las regiones |
| `experiment_id = 627048953187307` | Se busca por nombre (`/Shared/<schema>`) | Ese ID solo existía en tu workspace |
| Lakebase obligatorio | 08 detecta si existe; si no → **08b** (tabla Delta + memoria en proceso) | Lakebase Autoscaling es regional (GCP: Beta) |
| `ai_parse_document` obligatorio | Si falla en la región → `pypdf` (mismas tablas finales) | Las AI Functions tienen disponibilidad regional |
| Jobs solo serverless | Si no hay serverless → job cluster con `select_node_type` / `select_spark_version` | El tipo de nodo es distinto en cada nube; no se escribe ninguno |
| SQL warehouse: el primero de la lista | Serverless → Pro → cualquiera → lo crea | Workspaces sin warehouses |
| `workspace_host` guardado en el modelo | El endpoint usa su `DATABRICKS_HOST` | El mismo modelo sirve en otro workspace |
| Secret scope escrito 4 veces | Un único valor en `config_proyecto_ecommerce` | Coherencia entre notebooks |
| Pregunta de ejemplo de RRHH, tag `rrhh_ywap`, typo `volumen_data_` | Corregidos | Restos del proyecto de referencia |

## Lo que NO se puede automatizar (requiere a un admin)

- **Unity Catalog con almacenamiento administrado.** Si `CREATE SCHEMA` falla, el catálogo no tiene *managed location*. Un admin debe
  crearlo apuntando a un external location de tu nube (`s3://…`, `abfss://…` o `gs://…`). El código te lo dice con ese texto.
- **Regiones sin Foundation Model APIs pay-per-token.** Si no hay ningún LLM de chat, el código se detiene y explica las
  alternativas (provisioned throughput o external model → pásalo en `AGENT_LLM`).
- **Embeddings.** Si solo hay modelos en inglés (`gte`/`bge`), funciona pero recupera peor sobre PDFs en español; se avisa.
- **Permisos:** crear service principals, secret scopes y Vector Search requiere los permisos correspondientes en el workspace.

## Plan B sin Lakebase (08b): qué se pierde

Memoria en proceso (`InMemorySaver`): se pierde si el endpoint reinicia o escala a otra réplica, y una confirmación
pendiente puede perderse. «Una devolución abierta por producto» se valida con `NOT EXISTS`, no con un índice único.
Para producción multi-réplica, usa Lakebase.

## Verificación

Probado localmente: sintaxis de los 24 archivos Python, y la lógica de `proyecto_entorno.py` con workspaces simulados
(catálogos, LLM, embeddings y conversión serverless → job cluster con el SDK real).
**No se ejecutó en un workspace real de cada nube**: haz una primera corrida de punta a punta en el tuyo.
