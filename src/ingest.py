import json
import re
from bisect import bisect_right
from itertools import groupby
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
COLLECTION_NAME = "dora_es"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
BATCH_SIZE = 16
CHUNK_OVERLAP = 150

REGULATION_HEADER = re.compile(
    r"\bREGLAMENTO(?: DELEGADO| DE EJECUCIÓN)?\s*\(UE\)\s*(\d{4}/\d+)",
    re.IGNORECASE,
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

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=CHUNK_OVERLAP)
    chunks = []

    for source in sources:
        filename = source["pdf_filename"]
        reader = PdfReader(PDF_DIR / filename)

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

            for position, fragment in enumerate(splitter.split_text(text), start=1):
                chunks.append(
                    Document(
                        id=f"{source['celex']}:{page_number}:{position}",
                        page_content=fragment,
                        metadata=metadata,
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


# Normaliza números de reglamento y códigos CELEX para filtrarlos en Chroma.
def requested_regulations(text: str) -> list[str]:
    text = re.sub(r"\b3(\d{4})R(\d{4})\b", r"\1/\2", text, flags=re.I)
    numbers = re.findall(r"(?<![\d/])\b((?:19|20)\d{2})\s*/\s*(\d{1,4})\b(?!/\d)", text)
    return list(dict.fromkeys(f"{year}/{int(number)}" for year, number in numbers))


# El ID de cada fragmento contiene su página y posición en el PDF.
def ordered_chunks(index: Chroma, regulation: str) -> list[Document]:
    records = index.get(where={"regulation": regulation}, include=["metadatas", "documents"])
    rows = zip(records["ids"], records["metadatas"], records["documents"])
    return [
        Document(id=key, metadata=meta, page_content=text)
        for key, meta, text in sorted(rows, key=lambda row: tuple(map(int, row[0].split(":")[-2:])))
    ]


# Une los fragmentos de una página eliminando el texto repetido al dividirla.
def join_page(chunks: list[Document]) -> str:
    body = chunks[0].page_content
    for doc in chunks[1:]:
        chunk = doc.page_content
        limit = min(CHUNK_OVERLAP, len(body), len(chunk))
        for size in range(limit, 0, -1):
            if (
                body.endswith(chunk[:size])
                and (size == len(chunk) or chunk[size].isspace())
                and (size == len(body) or body[-size - 1].isspace())
            ):
                body += chunk[size:]
                break
        else:
            body += "\n" + chunk
    return re.split(r"\n(?:ES DO L de |DO L de \d|ELI: https?://)", body, maxsplit=1)[0].strip()


# Extrae las definiciones en orden y guarda las páginas si alguna cruza de página.
def numbered_definitions(chunks: list[Document], label: str) -> list[Document]:
    text = ""
    starts = []
    pages = []
    for _, group in groupby(chunks, key=lambda doc: doc.metadata["page"]):
        page = list(group)
        starts.append(len(text))
        pages.append(page[0].metadata)
        text += join_page(page) + "\n"

    numbered_label = rf"{re.escape(label)}\s+\d+(?:\.\d+)*"
    heading = rf"\b({numbered_label})\s*:"
    boundary = (
        rf"(?=\n\s*(?:{numbered_label}\s*:|[a-z]\)|\d+\.\s|"
        r"Artículo\s+\d+\b|[—-]\s+\w+\s+\d)|\Z)"
    )
    results = []
    for match in re.finditer(heading + r"\s*(.+?)" + boundary, text, re.I | re.S):
        first = pages[bisect_right(starts, match.start()) - 1]
        last = pages[bisect_right(starts, match.end() - 1) - 1]
        results.append(Document(
            page_content=" ".join(match[0].split()),
            metadata={**first, "page_end": last["page"], "label": " ".join(match[1].split())},
        ))
    return results


def search_index(question: str, k: int = 5) -> list[Document]:
    if k < 1:
        raise ValueError("k debe ser positivo.")
    scope = requested_regulations(question)
    if scope:
        sources = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if set(scope) - {source["regulation"] for source in sources}:
            return []
    index = open_index()
    query = (
        "Instruct: Recupera fragmentos de normativa DORA que respondan a la pregunta.\n"
        f"Query: {question}"
    )
    if not scope:
        return index.similarity_search(query, k=k)

    listing = re.search(r"\b(subcriterio|criterio|requisito|principio|obligaci[oó]n)(?:es|s)\b", question, re.I)
    if not re.search(r"\b(qué|cuáles|enumera|enumere|lista|todos|todas)\b", question, re.I):
        listing = None
    specific = re.search(r"\bartículo\s+\d|\b\d+\.\d+\b", question, re.I)

    # Reparte k entre las normas citadas para que cada una aporte evidencia.
    per_regulation, extra = divmod(k, len(scope))
    documents = []
    for position, number in enumerate(scope):
        count = max(1, per_regulation + (position < extra))
        if listing:
            chunks = ordered_chunks(index, number)
            label = listing[1].lower().replace("obligacion", "obligación")
            definitions = [] if specific else numbered_definitions(chunks, label)
            if definitions:
                # Una lista rotulada puede contener más elementos que k.
                documents.extend(definitions)
                continue

        hits = index.similarity_search(query, k=count, filter={"regulation": number})
        if not listing:
            documents.extend(hits)
            continue

        # Si la lista no tiene rótulos, añade la continuación de cada coincidencia.
        selected = {doc.id for doc in hits}
        for i, doc in enumerate(chunks):
            if doc.id in selected or (i > 0 and chunks[i - 1].id in selected):
                doc.metadata["partial_list"] = True
                documents.append(doc)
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
