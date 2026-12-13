# Comparamos dos versiones del RAG con las mismas preguntas. Al preguntar con k=5
# «¿Qué subcriterios establece el Reglamento Delegado (UE) 2024/1502?», la primera
# versión atribuyó las dos fases al 2025/295 y citó el 2025/420 (página 3).
# El informe anterior conserva la respuesta completa y el enlace que devolvió.
import argparse
from pathlib import Path

from rag import CHAT_MODEL, answer_from_documents, page_reference, search_index


K = 5
CASES = (
    (
        "Pregunta puntual",
        "Según el Reglamento (UE) 2022/2554, ¿en qué plazo se debe adoptar y notificar "
        "la decisión sobre la solicitud voluntaria de un proveedor TIC para ser designado esencial?",
    ),
    ("Enumeración", "¿Qué subcriterios establece el Reglamento Delegado (UE) 2024/1502?"),
    (
        "Comparación",
        "¿Qué regula el Reglamento Delegado (UE) 2025/301 y qué regula el Reglamento de "
        "Ejecución (UE) 2025/302 respecto a la notificación de incidentes graves relacionados con las TIC?",
    ),
    ("Fuera del corpus", "¿Cuál es la capital de Canadá?"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta cuatro consultas fijas sobre el RAG local.")
    parser.add_argument("output", type=Path, help="Ruta del nuevo informe de texto")
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = output.open("x", encoding="utf-8")
    except FileExistsError:
        parser.error(f"Ya existe {output}. Elige otro nombre para conservar ese informe.")

    errors = 0
    with report:
        print(f"Modelo: {CHAT_MODEL}\nk: {K}", file=report)
        for number, (label, question) in enumerate(CASES, start=1):
            print(f"[{number}/{len(CASES)}] {label}", flush=True)
            print(f"\nCaso {number}. {label}\nPregunta: {question}", file=report, flush=True)
            try:
                retrieved = search_index(question, k=K)
                print("Evidencia recuperada:", file=report)
                for doc in retrieved:
                    detail = doc.metadata.get("label") or doc.id or ""
                    print(f"- {page_reference(doc)} {detail}", file=report)
                answer, sources = answer_from_documents(question, retrieved)
            except Exception as error:
                # Un fallo en una consulta también forma parte del resultado.
                print(f"Error: {type(error).__name__}: {error}", file=report, flush=True)
                errors += 1
                continue

            print(f"Respuesta: {answer}", file=report)
            print("Fuentes citadas:" if sources else "Fuentes citadas: ninguna", file=report)
            for doc in sources:
                meta = doc.metadata
                print(f"- {page_reference(doc)} del PDF. {meta['url']}", file=report)
            report.flush()

    print(f"Informe: {output} ({errors} errores de ejecución)")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
