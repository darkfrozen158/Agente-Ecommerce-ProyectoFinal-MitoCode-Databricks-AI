# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md-sandbox
# MAGIC <div style="background:linear-gradient(135deg,#3B82D4,#163254);padding:32px 34px;border-radius:16px;color:white;font-family:system-ui,sans-serif;">
# MAGIC   <h1 style="margin:0;color:#fff;font-size:2em;">Sesión 8 · Reto — Guía y rúbrica</h1>
# MAGIC   <h2 style="margin:10px 0 0 0;color:#fff;font-weight:500;font-size:1.25em;">Construye tu propio asistente, de punta a punta</h2>
# MAGIC   <p style="font-size:16px;margin:16px 0 0 0;color:#BDD4F0;">E-commerce &middot; Mismo patrón que el proyecto de RRHH &middot; Evaluación por versiones</p>
# MAGIC   <p style="font-size:14px;margin:10px 0 0 0;color:#BDD4F0;"><b>Instructor:</b> Yersy Aliaga &middot; MitoCode</p>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <h2 style="color:#163254;border-bottom:3px solid #3EB1E5;padding-bottom:6px;">🎯 El encargo</h2>
# MAGIC
# MAGIC <p style="color:#1A1A2E;">YWAP Store, la tienda en línea del grupo, quiere un asistente que responda a sus clientes: el estado de <b>sus</b> pedidos, las políticas de envío, cambios y garantías, y que el equipo comercial pueda hacerle preguntas analíticas sobre ventas y reseñas.</p>
# MAGIC
# MAGIC <p style="color:#1A1A2E;">El proyecto de RRHH es tu guía: cada pieza que te pedimos tiene su equivalente funcionando ahí. Ante la duda de “¿cómo se hace X?”, mira primero cómo lo resolvió ese proyecto.</p>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <h2 style="color:#163254;border-bottom:3px solid #3EB1E5;padding-bottom:6px;">🧱 Qué construir</h2>
# MAGIC
# MAGIC <table style="width:100%;border-collapse:collapse;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;">
# MAGIC <tr style="background:#3B82D4;color:white;"><th style="padding:10px 12px;text-align:left;">#</th><th style="padding:10px 12px;text-align:left;">Pieza</th><th style="padding:10px 12px;text-align:left;">Obligatorio</th><th style="padding:10px 12px;text-align:left;">Referencia en RRHH</th></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">1</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Medallion: <code>bronze_*</code> → <code>silver_*</code> → <code>gold_*</code> con un job</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Sí</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>01</code></td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">2</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">RAG sobre tus PDFs (envíos, devoluciones, garantías, FAQ) e índice de Vector Search</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Sí</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>02</code></td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">3</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Al menos <b>3 UC Functions</b>, una de ellas en <b>Python</b>, con datos del cliente que pregunta</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Sí</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>03</code></td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">4</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Un <b>Genie space</b> sobre tus tablas gold, usado como tool del agente</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Sí</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>03</code></td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">5</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">El agente con la interfaz <b>ResponsesAgent</b>; el cliente llega en <code>custom_inputs</code>, no lo decide el LLM</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Sí</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>05</code></td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">6</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Un dataset de evaluación en UC con <code>expected_facts</code> y <code>expected_tool_calls</code></td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Sí</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>05</code></td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">7</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><b>Al menos dos versiones</b> del agente, evaluadas con el mismo examen y comparadas por categoría</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Sí</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>06</code></td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">8</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">El endpoint (<code>agents.deploy</code>) y una Databricks App que lo consulte</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Sí</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>07</code></td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">B1</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Memoria de corto plazo en Lakebase</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Bonus</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>04</code></td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">B2</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Una acción con confirmación humana (por ejemplo, solicitar un cambio de producto)</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Bonus</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>06</code></td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">B3</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">El proyecto como bundle con un gate de evaluación</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Bonus</td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><code>09</code></td></tr>
# MAGIC </table>
# MAGIC
# MAGIC <details style="border:1px solid #C9DDF2;border-radius:8px;background:#FFFFFF;margin:12px 0;">
# MAGIC <summary style="cursor:pointer;padding:10px 14px;background:#F2F8FE;border-radius:8px;color:#163254;font-weight:600;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;">💡 Ejemplo: una UC Function en Python <span style="font-weight:400;color:#6B7280;font-size:13px;">(clic para ver)</span></summary>
# MAGIC <div style="padding:12px 18px;color:#1A1A2E;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;line-height:1.5;"><div style="position:relative;border:1px solid #C9DDF2;border-radius:8px;background:#F2F8FE;margin:10px 0;padding:34px 12px 10px 12px;">
# MAGIC <span style="position:absolute;top:9px;left:12px;font-size:12px;font-weight:700;color:#3B82D4;text-transform:uppercase;letter-spacing:.06em;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;">SQL</span>
# MAGIC <button onclick="(function(b){var box=b.parentElement,c=box.querySelector('.cp-text');if(!c)return;var v=c.textContent,t=document.createElement('textarea');t.value=v;t.style.position='fixed';t.style.opacity='0';document.body.appendChild(t);t.select();var ok=false;try{ok=document.execCommand('copy')}catch(e){}document.body.removeChild(t);if(!ok&&navigator.clipboard){navigator.clipboard.writeText(v);ok=true}if(ok){b.textContent='✅ ¡Copiado!';setTimeout(function(){b.textContent='📋 Copiar'},2000)}})(this)" style="position:absolute;top:6px;right:8px;background:white;border:1px solid #C9DDF2;color:#163254;cursor:pointer;padding:4px 10px;border-radius:6px;font-size:12px;font-weight:600;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;">📋 Copiar</button>
# MAGIC <pre class="cp-text" style="margin:0;white-space:pre-wrap;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;color:#163254;">-- Ejemplo de una tool en Python: el costo de envío no es un SELECT, es lógica de negocio.
# MAGIC CREATE OR REPLACE FUNCTION workspace.proyecto_ecommerce.costo_envio(ciudad STRING, total DOUBLE)
# MAGIC RETURNS DOUBLE
# MAGIC LANGUAGE PYTHON
# MAGIC COMMENT 'Costo de envío en soles según la ciudad y el total del pedido (envío gratis desde 300 soles).'
# MAGIC AS $$
# MAGIC if total &gt;= 300:
# MAGIC     return 0.0
# MAGIC return 10.0 if ciudad == "Lima" else 18.0
# MAGIC $$</pre>
# MAGIC </div></div>
# MAGIC </details>
# MAGIC
# MAGIC <div style="background:#F2F8FE;border-radius:10px;padding:18px 22px;border-top:5px solid #3EB1E5;margin:18px 0;">
# MAGIC <strong style="color:#163254;font-size:1.05em;">🧠 Para pensar</strong>
# MAGIC <ul style="margin:10px 0 0 0;color:#1A1A2E;">
# MAGIC <li>¿Qué preguntas de tus clientes necesitan un dato exacto (UC Function) y cuáles son analíticas (Genie)?</li>
# MAGIC <li>¿Qué caso de tu examen demostraría que tu agente no le muestra a un cliente los pedidos de otro?</li>
# MAGIC </ul>
# MAGIC </div>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <h2 style="color:#163254;border-bottom:3px solid #3EB1E5;padding-bottom:6px;">📏 Rúbrica</h2>
# MAGIC
# MAGIC <table style="width:100%;border-collapse:collapse;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;">
# MAGIC <tr style="background:#163254;color:white;"><th style="padding:10px 12px;text-align:left;">Criterio</th><th style="padding:10px 12px;text-align:left;">Puntos</th><th style="padding:10px 12px;text-align:left;">Qué se mira</th></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">Datos y medallion</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">10</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Tablas gold limpias, con comentarios por columna; el job corre</td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">RAG</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">15</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Índice creado; el retriever devuelve documentos con <code>doc_uri</code> (span RETRIEVER legible)</td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">Tools</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">15</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">3 UC Functions útiles, una en Python; descripciones claras</td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">Genie como tool</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">10</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">El agente responde preguntas analíticas a través de Genie</td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">Agente e identidad</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">10</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">ResponsesAgent; un cliente nunca ve datos de otro</td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">Evaluación</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">25</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Verdad de referencia verificable (de los PDFs o de SQL); dos versiones comparadas; la mejora explicada con evidencia</td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">Endpoint y App</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">10</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Desplegados y funcionando con tu usuario</td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">README y evidencias</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">5</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Cómo correr el proyecto, capturas de la App y de la evaluación</td></tr>
# MAGIC <tr style="background:#F2F8FE;"><td style="padding:8px 12px;text-align:left;vertical-align:top;"><b>Total</b></td><td style="padding:8px 12px;text-align:left;vertical-align:top;"><b>100</b></td><td style="padding:8px 12px;text-align:left;vertical-align:top;"></td></tr>
# MAGIC <tr style="background:white;"><td style="padding:8px 12px;text-align:left;vertical-align:top;">Bonus (memoria, acción con confirmación, bundle)</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">+5 c/u</td><td style="padding:8px 12px;text-align:left;vertical-align:top;">Funcionando y evaluado</td></tr>
# MAGIC </table>

# COMMAND ----------

# MAGIC %md-sandbox
# MAGIC <h2 style="color:#163254;border-bottom:3px solid #3EB1E5;padding-bottom:6px;">📦 Qué entregar</h2>
# MAGIC
# MAGIC <ul style="color:#1A1A2E;line-height:1.55;">
# MAGIC <li style="margin:4px 0;">El enlace a tu repositorio con los notebooks, el código del agente y la App.</li>
# MAGIC <li style="margin:4px 0;">Un <code>README.md</code> con: el caso de uso, el orden de los notebooks, capturas de la App con al menos dos intercambios reales y la comparación de tus versiones (tabla o dashboard).</li>
# MAGIC <li style="margin:4px 0;">Tus datos de alumno, por correo a <b>cursos@mitocodenetwork.com</b>. <b>Fecha máxima: 30 de noviembre.</b></li>
# MAGIC </ul>
# MAGIC
# MAGIC <div style="border-left:4px solid #C44B4B;background:#fdecea;padding:16px 20px;border-radius:4px;margin:16px 0;">
# MAGIC <strong style="color:#8a2f2f;font-size:1.05em;">⚠️ Cuida tu trial</strong>
# MAGIC <p style="margin:8px 0 0 0;color:#1A1A2E;">Al terminar, detén la App y borra el endpoint y el endpoint de Vector Search: son los recursos que más consumen.</p>
# MAGIC </div>