# Financial Regulatory Intelligence RAG

Proyecto de portfolio para desarrollar un asistente local de consulta en español sobre DORA. Su objetivo es facilitar que profesionales de cumplimiento, riesgos tecnológicos y ciberseguridad localicen obligaciones distribuidas entre 13 reglamentos de la Unión Europea y puedan comprobarlas en la fuente.

## Estado

Fase 1 completada. El entorno Conda `dora-rag` está preparado en Windows con Python 3.11. Desde Python, Ollama generó una frase en español con Qwen3-4B y devolvió un vector de 1024 dimensiones con Qwen3-Embedding-0.6B.

El índice de Chroma contiene 1127 fragmentos de 13 reglamentos. El RAG tradicional se consulta desde la terminal y usa Ollama en CPU. Cuando la pregunta identifica una norma, la búsqueda utiliza sus metadatos. Para enumeraciones con rótulos numéricos puede recuperar las definiciones en orden. Las fuentes indican el reglamento y las páginas del PDF.

Desde la raíz del proyecto, con el entorno activo y Ollama en ejecución:

```powershell
python src/rag.py "¿Qué subcriterios establece el Reglamento Delegado (UE) 2024/1502?" --k 5
```

La prueba usa el mismo modelo y las mismas cuatro consultas en cada versión. Los informes posteriores incluyen la evidencia recuperada. La revisión de `rag.py` muestra las definiciones numeradas en su formulación literal y utiliza el título oficial para explicar qué regula cada norma cuando recupera sus primeras páginas. En otras comparaciones, consulta a Ollama por separado para cada norma. Para repetir la prueba, pasa un nombre de salida nuevo. [Informe inicial](evaluation/rag_antes.txt), [informe del primer ajuste](evaluation/rag_despues.txt) e [informe de la revisión](evaluation/rag_refactor.txt).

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
