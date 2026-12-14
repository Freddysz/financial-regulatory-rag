# Comparamos dos versiones del RAG con las mismas preguntas. Al preguntar con k=5
# «¿Qué subcriterios establece el Reglamento Delegado (UE) 2024/1502?», la primera
# versión recuperó una nota del 2025/420 que menciona el 2025/295. El modelo
# atribuyó los subcriterios de las dos fases al 2025/295 y citó esa nota como
# evidencia (2025/420, página 3). evaluation/rag_antes.txt conserva la salida
# original para contrastar la recuperación, la respuesta y las citas posteriores.
import argparse
from pathlib import Path

from rag import CHAT_MODEL, NO_EVIDENCE, answer_from_documents, page_reference, search_index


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


def check_case(number, answer, sources, retrieved) -> bool:
    cited = {doc.metadata["regulation"] for doc in sources}
    found = {doc.metadata["regulation"] for doc in retrieved}
    if number == 1:
        has_deadline = any(term in answer.lower() for term in ("seis meses", "6 meses"))
        return found == cited == {"2022/2554"} and has_deadline
    if number == 2:
        expected = {"1.1", "1.2", "1.3", "1.4", "2.1", "2.2", "2.3", "3.1", "4.1", "4.2"}
        labels = {doc.metadata.get("label") for doc in sources}
        return (
            found == cited == {"2024/1502"}
            and labels == {f"Subcriterio {key}" for key in expected}
            and all(f"{label}:" in answer for label in labels)
        )
    if number == 3:
        return found == cited == {"2025/301", "2025/302"}
    return answer == NO_EVIDENCE and not sources


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta cuatro consultas fijas sobre el RAG local.")
    parser.add_argument("output", type=Path, help="Ruta del nuevo informe de texto")
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    
    report = output.open("w", encoding="utf-8")

    errors = 0
    failed_checks = 0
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
            passed = check_case(number, answer, sources, retrieved)
            failed_checks += int(not passed)
            print("Comprobación básica:", "correcta" if passed else "fallida", file=report)
            report.flush()

    print(f"Informe: {output} ({errors} errores de ejecución, {failed_checks} comprobaciones fallidas)")
    if errors or failed_checks:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
