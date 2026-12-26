# Financial Regulatory Intelligence RAG

Proyecto de portfolio para desarrollar un asistente local de consulta en español sobre DORA. Su objetivo es facilitar que profesionales de cumplimiento, riesgos tecnológicos y ciberseguridad localicen obligaciones distribuidas entre 13 reglamentos de la Unión Europea y puedan comprobarlas en la fuente.

## Estado

El entorno Conda `dora-rag` está preparado en Windows con Python 3.11. Ollama ejecuta localmente el modelo de chat Qwen3-4B y el modelo de embeddings Qwen3-Embedding-0.6B. La fase de RAG tradicional está en evaluación.

El índice de Chroma contiene 1127 fragmentos de 13 reglamentos. `ingest.py` utiliza `OllamaEmbeddings` y `rag.py` utiliza `ChatOllama`, ambos de `langchain-ollama`. Ollama sigue ejecutándose como servidor local. Cuando la pregunta incluye un número de reglamento, Chroma filtra por ese metadato. Si incluye varios, reparte los fragmentos solicitados entre ellos. El modelo recibe los fragmentos recuperados y devuelve una respuesta con los números de sus fuentes. La búsqueda de listas largas puede omitir elementos porque utiliza los primeros `k` fragmentos recuperados.

Desde la raíz del proyecto, con el entorno activo y Ollama en ejecución:

```powershell
python src/rag.py "¿Qué subcriterios establece el Reglamento Delegado (UE) 2024/1502?" --k 5
```

La evaluación manual reúne doce preguntas, tres de cada tipo: puntual, enumeración, comparación y fuera del corpus. El informe muestra el texto recuperado, la respuesta generada, las fuentes citadas y una respuesta esperada aproximada basada en los reglamentos. La comparación debe revisar el contenido de cada respuesta y de cada cita. Para generar el informe desde la raíz del proyecto:

```powershell
python evaluation/tests/prueba_rag.py evaluation/outputs/rag_langchain.txt
```

La prueba breve de recuperación se ejecuta con `python evaluation/tests/prueba_ingest.py`. Los informes anteriores están en `evaluation/outputs/`, incluido [rag_antes.txt](evaluation/outputs/rag_antes.txt). La versión actual aún requiere ejecutar y revisar las doce preguntas antes de dar por terminada esta fase.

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
