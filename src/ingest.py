import json
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdfs"
MANIFEST_PATH = ROOT / "sources_manifest.json"
INDEX_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "dora_es_articles"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
BATCH_SIZE = 16
MAX_SCOPE_CHARS = 18_000

REGULATION_HEADER = re.compile(
    r"\bREGLAMENTO(?: DELEGADO| DE EJECUCIÓN)?\s*\(UE\)\s*(\d{4}/\d+)",
    re.IGNORECASE,
)
ARTICLE_HEADING = re.compile(
    r"^[ \t]*(Artículo[ \t]+\d+|ANEXO(?:[ \t]+[IVXLCDM]+)?)[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)


def load_chunks() -> list[Document]:
    sources = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected = {source["pdf_filename"] for source in sources}
    actual = {path.name for path in PDF_DIR.glob("*.pdf") if path.is_file()}

    if len(sources) != 13 or len(expected) != 13 or expected != actual:
        raise ValueError(
            "El corpus no contiene los 13 PDF "
            f"Faltan: {sorted(expected - actual)}. Sobran: {sorted(actual - expected)}."
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    chunks = []

    for source in sources:
        filename = source["pdf_filename"]
        reader = PdfReader(PDF_DIR / filename)
        article = 0

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()

            if page_number == 1:
                header = REGULATION_HEADER.search(" ".join(text.split()))
                if not header or header.group(1) != source["regulation"]:
                    raise ValueError(
                        f"{filename} no empieza con el reglamento {source['regulation']}."
                    )

            metadata = {
                "celex": source["celex"],
                "regulation": source["regulation"],
                "title": source["title"],
                "page": page_number,
                "url": source["url"],
                "pdf_filename": filename,
            }

            # Una página puede continuar un artículo y empezar otro.
            parts = ARTICLE_HEADING.split(text)
            sections = [(article, parts[0])]
            for heading, body in zip(parts[1::2], parts[2::2]):
                if heading.lower().startswith("artículo"):
                    article = int(heading.split()[1])
                else:
                    article = 0  # El anexo queda fuera del artículo anterior.
                sections.append((article, f"{heading}\n{body}"))

            position = 0
            for article_number, section in sections:
                for fragment in splitter.split_text(section):
                    position += 1
                    chunks.append(
                        Document(
                            id=f"{source['celex']}:{page_number}:{position}",
                            page_content=fragment,
                            metadata={
                                **metadata,
                                "article": article_number,
                                "position": position,
                            },
                        )
                    )

    return chunks


def embedding_client() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url="http://127.0.0.1:11434",
        num_gpu=0,
        num_ctx=2048,
        validate_model_on_init=True,
        client_kwargs={"timeout": 120},
    )


def open_index(*, create: bool = False) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_client(),
        persist_directory=str(INDEX_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},
        create_collection_if_not_exists=create,
    )


def search_index(question: str, k: int = 5) -> list[Document]:
    if k < 1:
        raise ValueError("k debe ser positivo.")

    search_question = re.sub(
        r"artículo (\d+)\.(\d+)",
        r"artículo \1, apartado \2",
        question,
        flags=re.IGNORECASE,
    )

    query = (
        "Instruct: Recupera fragmentos de normativa DORA que respondan a la pregunta.\n"
        f"Query: {search_question}"
    )
    index = open_index()

    # Detecta referencias como 2024/1502 y busca en el reglamento citado.
    regulations = list(dict.fromkeys(re.findall(r"\b\d{4}/\d+\b", question)))
    if not regulations:
        return index.similarity_search(query, k=k)

    if len(regulations) == 1:
        regulation_filter = {"regulation": regulations[0]}
        article = re.search(r"\bartículo\s+(\d+)", question, re.IGNORECASE)

        # Acota al artículo citado o al articulado de la norma.
        if article:
            scope_filter = {
                "$and": [regulation_filter, {"article": int(article.group(1))}]
            }
        else:
            scope_filter = {"$and": [regulation_filter, {"article": {"$gt": 0}}]}

        rows = index.get(where=scope_filter, include=["documents", "metadatas"])
        texts = rows["documents"]
        if texts and sum(len(text) for text in texts) <= MAX_SCOPE_CHARS:
            documents = [
                Document(id=doc_id, page_content=text, metadata=metadata)
                for doc_id, text, metadata in zip(
                    rows["ids"], texts, rows["metadatas"]
                )
            ]
            return sorted(
                documents,
                key=lambda doc: (doc.metadata["page"], doc.metadata["position"]),
            )

        # Si el ámbito es demasiado largo, recupera los k fragmentos más relevantes.
        return index.similarity_search(
            query,
            k=k,
            filter=scope_filter if article else regulation_filter,
        )

    # Si hay varias referencias, busca en cada norma para que puedan aportar contexto.
    per_regulation, extra = divmod(k, len(regulations))
    documents = []
    for position, regulation in enumerate(regulations):
        count = per_regulation
        if position < extra:
            count += 1
        hits = index.similarity_search(query, k=max(1, count), filter={"regulation": regulation})
        documents.extend(hits)
    return documents


def main() -> None:
    chunks = load_chunks()
    index = open_index(create=True)
    total = len(chunks)

    for start in range(0, total, BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        index.add_documents(batch)
        print(f"Fragmentos procesados: {start + len(batch)}/{total}", flush=True)

    print(f"Índice disponible en {INDEX_DIR}")


if __name__ == "__main__":
    main()
