import json
import re
from bisect import bisect_right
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

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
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


def requested_regulations(question: str) -> list[str]:
    # Reconoce números de reglamento y su equivalente CELEX.
    question = re.sub(r"\b3(\d{4})R(\d{4})\b", lambda m: f"{m[1]}/{int(m[2])}", question, flags=re.I)
    numbers = re.findall(r"(?<![\d/])\b((?:19|20)\d{2})\s*/\s*(\d{1,4})\b(?!/\d)", question)
    return list(dict.fromkeys(f"{year}/{int(number)}" for year, number in numbers))


def ordered_chunks(index: Chroma, regulation: str) -> list[Document]:
    records = index.get(where={"regulation": regulation}, include=["metadatas", "documents"])
    rows = zip(records["ids"], records["metadatas"], records["documents"])
    return [
        Document(id=key, metadata=meta, page_content=text)
        for key, meta, text in sorted(rows, key=lambda row: tuple(map(int, row[0].split(":")[-2:])))
    ]


def numbered_definitions(chunks: list[Document], label: str) -> list[Document]:
    pages = {}
    metadata = {}
    for doc in chunks:
        meta, chunk = doc.metadata, doc.page_content
        page = meta["page"]
        previous = pages.get(page, "")
        # Restaura los párrafos partidos y elimina el solapamiento del splitter.
        overlap = min(len(previous), len(chunk))
        while overlap and not (
            previous.endswith(chunk[:overlap])
            and (overlap == len(chunk) or chunk[overlap].isspace())
            and (overlap == len(previous) or previous[-overlap - 1].isspace())
        ):
            overlap -= 1
        pages[page] = previous + ("" if overlap or not previous else "\n") + chunk[overlap:]
        metadata[page] = meta

    text = ""
    starts = []
    page_numbers = list(pages)
    for page, body in pages.items():
        starts.append(len(text))
        body = re.split(r"\n(?:ES DO L de |DO L de \d|ELI: https?://)", body, maxsplit=1)[0]
        text += body.strip() + "\n"

    heading = rf"\b({re.escape(label)}\s+\d+(?:\.\d+)*)\s*:"
    boundary = r"(?=\n\s*(?:[a-z]\)|\d+\.\s|Artículo\s+\d+\b|[—-]\s+\w+\s+\d)|\Z)"
    results = []
    for match in re.finditer(heading + r"\s*(.+?)" + boundary, text, re.I | re.S):
        first = page_numbers[bisect_right(starts, match.start()) - 1]
        last = page_numbers[bisect_right(starts, match.end() - 1) - 1]
        name = " ".join(match[1].split())
        results.append(Document(
            page_content=" ".join(match[0].split()),
            metadata={**metadata[first], "page_end": last, "label": name},
        ))
    return results


def search_index(question: str, k: int = 5) -> list[Document]:
    if k < 1:
        raise ValueError("k debe ser positivo.")
    scope = requested_regulations(question)
    known = {s["regulation"] for s in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))}
    if any(number not in known for number in scope):
        return []
    index = open_index()
    query = (
        "Instruct: Recupera fragmentos de normativa DORA que respondan a la pregunta.\n"
        f"Query: {question}"
    )
    if not scope:
        return index.similarity_search(query, k=k)

    # Las listas rotuladas se recuperan en orden documental, también si superan k.
    listing = re.search(r"\b(subcriterio|criterio|requisito|principio|obligaci[oó]n)(?:es|s)\b", question, re.I)
    broad = re.search(r"\b(qué|cuáles|enumera|enumere|lista|todos|todas)\b", question, re.I)
    documents = []
    for position, number in enumerate(scope):
        # Reparte el presupuesto entre normas para que cada una aporte evidencia.
        count = max(1, k // len(scope) + int(position < k % len(scope)))
        if listing and broad:
            ordered = ordered_chunks(index, number)
            label = listing[1].lower().replace("obligacion", "obligación")
            if not re.search(r"\bartículo\s+\d|\b\d+\.\d+\b", question, re.I):
                definitions = numbered_definitions(ordered, label)
                if definitions:
                    documents.extend(definitions)
                    continue
            # Para listas sin rótulos, incluye la continuación de cada coincidencia.
            hits = index.similarity_search(query, k=count, filter={"regulation": number})
            selected = {doc.id for doc in hits}
            for i, doc in enumerate(ordered):
                if doc.id in selected or (i and ordered[i - 1].id in selected):
                    doc.metadata["partial_list"] = True
                    documents.append(doc)
        else:
            documents.extend(index.similarity_search(query, k=count, filter={"regulation": number}))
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
