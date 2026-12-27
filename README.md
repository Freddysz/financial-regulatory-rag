# Financial Regulatory Intelligence RAG

**Asistente DORA** es una aplicación local de consulta en español sobre la resiliencia operativa digital del sector financiero. Busca en 13 reglamentos de la Unión Europea y permite leer los pasajes citados, identificar la página del PDF y abrir la fuente en EUR-Lex.

**Estado.** RAG clásico disponible en Streamlit y por terminal. La [evaluación v6](evaluation/outputs/rag_v6.txt) es la referencia para comparar con el **RAG agéntico con LangGraph**, en desarrollo.

## DORA y los 13 reglamentos del proyecto

DORA (*Digital Operational Resilience Act*) es el [Reglamento (UE) 2022/2554](https://eur-lex.europa.eu/eli/reg/2022/2554/oj?locale=es). Establece un marco común para que las entidades financieras puedan mantener y recuperar sus servicios ante una interrupción tecnológica. Regula la gestión del riesgo TIC, la notificación de incidentes, las pruebas de resiliencia y la dependencia de proveedores tecnológicos.

El corpus contiene **el reglamento principal y 12 actos de desarrollo**. El 2022/2554 define a quién se aplica DORA y las obligaciones generales. Los **10 reglamentos delegados** concretan requisitos como criterios y plazos, y los **2 reglamentos de ejecución** establecen plantillas y procedimientos comunes. [Normas de desarrollo en la Comisión Europea](https://finance.ec.europa.eu/regulation-and-supervision/financial-services-legislation/implementing-and-delegated-acts/digital-operational-resilience-regulation_en).

| Tema | Qué concretan las normas de desarrollo |
| --- | --- |
| Gestión del riesgo TIC | **2024/1774** regula las políticas, herramientas y procesos de gestión del riesgo. |
| Incidentes | **2024/1772** define criterios y umbrales de clasificación. **2025/301** concreta el contenido y los plazos. **2025/302** establece los formularios y procedimientos. |
| Pruebas de resiliencia | **2025/1190** concreta quién debe realizar pruebas avanzadas basadas en amenazas y cómo se organizan. |
| Proveedores TIC | **2024/1773** desarrolla la política contractual. **2024/2956** fija las plantillas del registro de acuerdos. **2025/532** desarrolla la evaluación de la subcontratación. |
| Supervisión de proveedores esenciales | **2024/1502** desarrolla los criterios de designación. **2024/1505** regula las tasas. **2025/295** armoniza las actividades de supervisión. **2025/420** regula los equipos conjuntos de examinadores. |

Por ejemplo, el **artículo 19 del 2022/2554** establece la obligación de notificar incidentes graves. Para saber **cuándo** se notifica, se consulta el **2025/301**. Para encontrar el **formulario**, se consulta el **2025/302** y sus anexos. El asistente indexa los documentos relacionados para citar la norma que responde a cada parte de la pregunta.

## Modelos para ejecución local

Se eligieron dos modelos Qwen compactos para equilibrar **consumo de memoria, tiempo de respuesta y capacidad** en un proyecto que se ejecuta en un equipo personal. Ambos funcionan a través del mismo servidor local de Ollama.

- **Qwen3-4B GGUF (`Q4_K_M`)** genera las respuestas en español a partir de los pasajes recuperados. La cuantización reduce la memoria que necesita el modelo.
- **Qwen3-Embedding-0.6B** convierte fragmentos y preguntas en vectores para la búsqueda semántica. Usar el mismo modelo al indexar y al consultar permite comparar esos vectores en Chroma.

## Ejecutar en local

Los pasos se han preparado para Windows con PowerShell, Git y Conda.

### 1. Clonar el repositorio y crear el entorno

```powershell
git clone https://github.com/Freddysz/financial-regulatory-rag.git
cd financial-regulatory-rag
conda create -n dora-rag python=3.11 -y
conda activate dora-rag
python -m pip install -r requirements.txt
```

### 2. Instalar Ollama y descargar los modelos

Instala [Ollama para Windows](https://ollama.com/download/windows) con el instalador oficial y abre la aplicación. Mantén Ollama en ejecución para que los clientes de LangChain puedan conectarse a `http://127.0.0.1:11434`.

```powershell
ollama --version
ollama pull "hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M"
ollama pull "qwen3-embedding:0.6b"
ollama list
```

### 3. Crear el índice

El repositorio incluye los 13 PDF en `data/pdfs/`. El [manifiesto](sources_manifest.json) identifica sus nombres y fuentes oficiales. Desde la raíz del proyecto, ejecuta la ingesta y espera a que termine antes de abrir el chat.

```powershell
python src/ingest.py
```

El índice se guarda en `chroma_db/` y se reutiliza en las siguientes consultas.

### 4. Abrir el chat o consultar desde la terminal

```powershell
python -m streamlit run src/chat.py --server.address 127.0.0.1
```

Abre `http://127.0.0.1:8501`, selecciona **Chat con RAG clásico** y despliega **Evidencia** debajo de la respuesta para consultar las citas. Cada pregunta del RAG clásico se procesa de forma independiente.

Para usar el mismo motor desde la terminal:

```powershell
python src/rag.py "Según el artículo 5 del Reglamento 2025/301, ¿cuándo debe presentarse la notificación inicial de un incidente grave relacionado con las TIC?"
```

### CPU y GPU

La configuración del repositorio usa **CPU** con `num_gpu=0` en los dos clientes. Para probar una [GPU compatible con Ollama](https://docs.ollama.com/gpu), elimina ese argumento en `ChatOllama` de [`src/rag.py`](src/rag.py) y en `OllamaEmbeddings` de [`src/ingest.py`](src/ingest.py). Ollama decidirá cuánto del modelo puede cargar en la GPU. El índice de Chroma se puede reutilizar. Comprueba el reparto en la columna `PROCESSOR` de `ollama ps` mientras se ejecuta una consulta. [Documentación de Ollama](https://docs.ollama.com/faq#how-can-i-tell-if-my-model-was-loaded-onto-the-gpu).

## Flujo del RAG clásico

![Diagrama de indexación de los PDF en Chroma y del flujo de consulta hasta la respuesta con citas](images/rag_diagram.jpeg)

1. **Indexación.** `pypdf` extrae el texto por página. LangChain lo divide en fragmentos y `OllamaEmbeddings` solicita sus vectores al servidor local de Ollama. Chroma guarda los vectores, el texto y metadatos como el reglamento, el artículo, la página y el enlace oficial.
2. **Recuperación.** Si la pregunta cita una sola norma, Chroma puede recuperar su articulado o el artículo indicado por metadatos cuando el texto cabe en el presupuesto de contexto. En las búsquedas por similitud, `OllamaEmbeddings` convierte la pregunta en un vector y Chroma recupera los fragmentos más cercanos.
3. **Respuesta y citas.** `ChatOllama` envía la pregunta y los fragmentos al modelo de chat de Ollama. El RAG interpreta la respuesta estructurada y relaciona las citas con sus fuentes. Streamlit muestra los pasajes citados y la terminal imprime las referencias.

## Evaluación y rendimiento

La evaluación reúne 12 preguntas puntuales, de enumeración, comparación y fuera del corpus. Guarda la evidencia recuperada, la respuesta, sus citas, la respuesta esperada y el tiempo total.

```powershell
python evaluation/tests/test_rag.py evaluation/outputs/rag_nueva_evaluacion.txt
```

Equipo de prueba: **Intel Core i5-11400H**, **16 GB de RAM** y **NVIDIA GeForce RTX 3050 Laptop GPU de 4 GB**.

| Configuración | Embeddings | Modelo de chat | Tiempo total | Promedio por pregunta |
| --- | --- | --- | ---: | ---: |
| [CPU](evaluation/outputs/rag_cpu.txt) | 100 % CPU | 100 % CPU | 742,45 s | 61,87 s |
| [Con GPU](evaluation/outputs/rag_gpu.txt) | 100 % GPU | 45 % CPU / 55 % GPU | 362,38 s | 30,20 s |

En estas dos pasadas con las mismas 12 preguntas, el tiempo total se redujo un **51,2 %** con aceleración parcial del modelo de chat. El tiempo mide la ejecución completa del test y depende del equipo y de los modelos cargados en memoria.

V6 se abstuvo sin citas en los tres casos fuera del corpus de la evaluación. La confusión entre plazos y la cobertura de listas largas quedan como casos de comparación para la fase agéntica.

## Estructura del proyecto

```text
financial-regulatory-rag/
├── src/
│   ├── ingest.py          # Extracción, indexación y recuperación en Chroma
│   ├── rag.py             # Generación de respuestas y referencias
│   ├── chat.py            # Interfaz Streamlit
│   └── chat.css           # Estilos de la interfaz
├── data/pdfs/             # 13 reglamentos originales en español
├── evaluation/
│   ├── tests/             # Comprobación de recuperación y evaluación de respuestas
│   └── outputs/           # Informes de referencia y rendimiento
├── images/                # Recursos gráficos de la interfaz
├── .streamlit/config.toml # Tema de Streamlit
├── sources_manifest.json  # Identificadores CELEX, archivos y enlaces oficiales
└── requirements.txt      # Dependencias de Python
```

## Alcance y licencia

Proyecto académico personal de Juan Freddy Serrano, sin afiliación con la Unión Europea. El corpus usa publicaciones originales del Diario Oficial de la Unión Europea con fecha de referencia del 7 de diciembre de 2026. Para decisiones jurídicas, consulta la normativa oficial vigente. [Condiciones de reutilización de EUR-Lex](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en).

Código bajo [licencia MIT](LICENSE).
