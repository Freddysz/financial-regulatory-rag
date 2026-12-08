# Financial Regulatory Intelligence RAG

Proyecto de portfolio para desarrollar un asistente local de consulta en español sobre DORA. Su objetivo es facilitar que profesionales de cumplimiento, riesgos tecnológicos y ciberseguridad localicen obligaciones distribuidas entre 13 reglamentos de la Unión Europea y puedan comprobarlas en la fuente.

## Estado

Fase 1 completada. El entorno Conda `dora-rag` está preparado en Windows con Python 3.11. Desde Python, Ollama generó una frase en español con Qwen3-4B y devolvió un vector de 1024 dimensiones con Qwen3-Embedding-0.6B.

Las pruebas pasaron en CPU con `num_gpu=0`. La carga inicial del modelo de embeddings en GPU agotó el tiempo de espera. Para la prueba de generación se usó el cliente Python de Ollama con la plantilla de Qwen explícita en el prompt. La indexación, el asistente y la interfaz corresponden a fases posteriores.

## Stack previsto

- Python 3.11 y Conda en Windows.
- LangChain para dividir texto, recuperar fragmentos y consultar el modelo local. ChromaDB almacenará el índice y pypdf extraerá texto por página.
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
