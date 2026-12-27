# Financial Regulatory Intelligence RAG

Proyecto de portfolio para desarrollar un asistente local de consulta en español sobre DORA. Su objetivo es facilitar que profesionales de cumplimiento, riesgos tecnológicos y ciberseguridad localicen obligaciones distribuidas entre 13 reglamentos de la Unión Europea y puedan comprobarlas en la fuente.

## Estado

El entorno Conda `dora-rag` está preparado en Windows con Python 3.11. Ollama ejecuta localmente el modelo de chat Qwen3-4B y el modelo de embeddings Qwen3-Embedding-0.6B. La fase del RAG clásico está cerrada para el alcance del proyecto. La versión v6 sirve de referencia para la futura evaluación del RAG agéntico.

`ingest.py` utiliza `OllamaEmbeddings` y `rag.py` utiliza `ChatOllama`, ambos de `langchain-ollama`. El RAG clásico usa los 13 reglamentos indexados en la colección `dora_es_articles` del directorio `chroma_db`. Cuando la consulta cita un artículo de una sola norma, recupera sus fragmentos en orden si caben en el límite de contexto. Si cita una norma breve sin artículo, intenta recuperar su articulado. Para ámbitos más extensos usa similitud vectorial. Si la pregunta incluye varias normas, reparte la recuperación entre ellas.

Desde la raíz del proyecto, con el entorno activo y Ollama en ejecución:

```powershell
python src/rag.py "¿Qué subcriterios establece el Reglamento Delegado (UE) 2024/1502?" --k 5
```

La evaluación manual reúne doce preguntas, tres de cada tipo: puntual, enumeración, comparación y fuera del corpus. El informe muestra el texto recuperado, la respuesta generada, las fuentes citadas y una respuesta esperada aproximada basada en los reglamentos. La comparación debe revisar el contenido de cada respuesta y de cada cita. Para generar el informe desde la raíz del proyecto:

```powershell
python src/ingest.py
python evaluation/tests/test_rag.py evaluation/outputs/rag_nueva_evaluacion.txt
```

La prueba breve de recuperación se ejecuta con `python evaluation/tests/test_ingest.py`. El [informe de referencia v6](evaluation/outputs/rag_v6.txt) contiene las doce respuestas. En los tres casos fuera del corpus, el RAG se abstuvo y dejó vacía la lista de fuentes. Quedan como casos de comparación el plazo incorrecto del informe intermedio y la mezcla de fases en la enumeración de subcriterios.

## Chat local

Con el entorno `dora-rag` activo, Ollama en ejecución y la indexación terminada, abre **Asistente DORA** desde la raíz del proyecto.

```powershell
python -m streamlit run src/chat.py --server.address 127.0.0.1
```

La portada y la barra lateral permiten abrir los dos modos. **RAG clásico** usa el mismo motor que la línea de comandos. Cada pregunta se procesa de forma independiente y el historial dura lo que dura la sesión. En **Evidencia**, debajo de cada respuesta con fuentes, puedes leer los pasajes citados y abrir la norma en EUR-Lex. **RAG agéntico** abre su propia pantalla y muestra «No disponible» hasta la fase con LangGraph.

## Stack previsto

- Python 3.11 y Conda en Windows.
- LangChain para dividir texto, recuperar fragmentos y consultar el modelo local. ChromaDB almacena el índice y pypdf extrae texto por página.
- Ollama para ejecutar Qwen3-4B y Qwen3-Embedding-0.6B.
- Streamlit para el chat local. FastAPI y Uvicorn para la API cuando se incorpore.
- Pytest para comprobaciones básicas. LangGraph se incorporará después de probar el RAG tradicional.

## Instalación en Windows

Desde PowerShell con Conda disponible, abre la raíz del repositorio y ejecuta estos comandos.

```powershell
conda create -n dora-rag python=3.11 -y
conda activate dora-rag
python -m pip install -r requirements.txt
```

Instala Ollama manualmente desde su página oficial para Windows. Las dependencias Python incluyen la integración que se comunica con la API local. [Descarga oficial de Ollama para Windows](https://ollama.com/download/windows)

## Corpus

El [manifiesto de fuentes](sources_manifest.json) relaciona cada reglamento con su URL oficial y el nombre exacto de su PDF en español. Si necesitas preparar una copia local, abre cada ficha en EUR-Lex y guarda la publicación original en `data/pdfs/` con el nombre indicado en `pdf_filename`.

El corpus cerrado usa 13 publicaciones originales, con fecha de referencia del 7 de diciembre de 2026. Puede omitir modificaciones y correcciones posteriores. El proyecto tiene una finalidad educativa y de portfolio. Para decisiones jurídicas, consulta las fuentes oficiales vigentes.

La fuente documental es el Diario Oficial de la Unión Europea, consultado a través de EUR-Lex. [Aviso legal y condiciones de reutilización de EUR-Lex](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en).
