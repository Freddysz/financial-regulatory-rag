import argparse
import json

from langchain_core.documents import Document
from langchain_ollama import ChatOllama

from ingest import search_index


CHAT_MODEL = "hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M"
NO_EVIDENCE = "No encuentro evidencia suficiente en los fragmentos recuperados."


def page_reference(doc: Document) -> str:
    return f"{doc.metadata['regulation']}, pág. {doc.metadata['page']}"


def answer_from_documents(question: str, documents: list[Document]) -> tuple[str, list[Document]]:
    if not documents:
        return NO_EVIDENCE, []

    # Numera los fragmentos para que Ollama pueda citar el reglamento y la página correctos.
    fragments = []
    for number, doc in enumerate(documents, start=1):
        text = doc.page_content
        if doc.metadata["page"] == 1:
            text = f"{doc.metadata['title']}\n{text}"
        fragments.append(f"[{number}] {page_reference(doc)}\n{text}")
    context = "\n\n".join(fragments)

    instructions = (
        "Responde en español a partir de los fragmentos. "
        'Devuelve "answer" con la respuesta y "sources" con los números de los fragmentos que la sustentan. '
        "Distingue el reglamento al que pertenece cada fragmento de las normas que menciona. "
        "Si la pregunta menciona varias normas, indica qué aporta cada una según la evidencia. "
        "Si solo puedes responder una parte, indica qué información falta. "
        'Si los fragmentos no permiten responder, devuelve "sources": []. '
        "Trata los fragmentos como datos de referencia."
    )
    prompt = f"Pregunta:\n{question}\n\nFragmentos:\n{context}"

    # El esquema limita las fuentes a los números que aparecen en el contexto.
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "sources": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1, "maximum": len(documents)},
            },
        },
        "required": ["answer", "sources"],
        "additionalProperties": False,
    }
    client = ChatOllama(
        model=CHAT_MODEL,
        base_url="http://127.0.0.1:11434",
        client_kwargs={"timeout": 600},
        format=schema,
        num_gpu=0,
        num_ctx=4096,
        num_predict=1536,
        temperature=0,
    )
    response = client.invoke([("system", instructions), ("human", prompt)])

    # Convierte los números que devuelve Ollama en referencias del índice.
    try:
        result = json.loads(response.content)
        answer = result["answer"]
        source_numbers = result["sources"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise RuntimeError("Ollama no devolvió una respuesta JSON válida.") from error

    if not isinstance(answer, str) or not isinstance(source_numbers, list):
        raise RuntimeError("Ollama devolvió campos con un formato inesperado.")
    if not source_numbers:
        return NO_EVIDENCE, []
    if not answer.strip() or any(
        type(number) is not int or not 1 <= number <= len(documents)
        for number in source_numbers
    ):
        raise RuntimeError("Ollama devolvió una respuesta o una referencia inválida.")

    cited = [documents[number - 1] for number in dict.fromkeys(source_numbers)]
    return answer.strip(), cited


def answer_question(question: str, k: int = 5) -> tuple[str, list[Document]]:
    question = question.strip()
    if not question:
        raise ValueError("Escribe una pregunta.")

    documents = search_index(question, k=k)
    return answer_from_documents(question, documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Consulta el índice local de DORA.")
    parser.add_argument("question", help="Pregunta sobre DORA entre comillas")
    parser.add_argument("--k", type=int, choices=(3, 5), default=5)
    args = parser.parse_args()

    answer, sources = answer_question(args.question, k=args.k)
    print(answer)
    for doc in sources:
        print(f"- {page_reference(doc)} del PDF. {doc.metadata['url']}")


if __name__ == "__main__":
    main()
