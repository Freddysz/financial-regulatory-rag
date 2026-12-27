"""Compara manualmente doce respuestas del RAG con referencias del corpus DORA."""

import argparse
import sys
import time
from pathlib import Path

# Permite ejecutar este archivo por ruta desde la raíz del proyecto.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ingest import search_index
from rag import CHAT_MODEL, answer_from_documents, page_reference


K = 5

# Tipo, pregunta, respuesta aproximada y reglamento que debe sustentarla.
# Las referencias proceden de las publicaciones originales del corpus en EUR-Lex.
CASES = (
    (
        "Puntual",
        "Según el Reglamento (UE) 2022/2554, ¿en qué plazo se adopta y notifica "
        "la decisión sobre la solicitud voluntaria de designación de un proveedor TIC esencial?",
        "Seis meses desde la recepción de la solicitud, según el artículo 31.11.",
        "2022/2554",
    ),
    (
        "Puntual",
        "Según el Reglamento Delegado (UE) 2025/301, ¿cuándo debe presentarse "
        "la notificación inicial de un incidente grave relacionado con las TIC?",
        "Lo antes posible, en cuatro horas desde la clasificación como grave y, "
        "en general, como máximo 24 horas desde que se conoce el incidente. Artículo 5.1.a.",
        "2025/301",
    ),
    (
        "Puntual",
        "Según el Reglamento Delegado (UE) 2025/301, ¿cuál es el plazo para "
        "el informe intermedio sobre un incidente grave relacionado con las TIC?",
        "Como máximo 72 horas desde la presentación de la notificación inicial. Artículo 5.1.b.",
        "2025/301",
    ),
    (
        "Enumeración",
        "¿Qué subcriterios establece el Reglamento Delegado (UE) 2024/1502?",
        "Diez subcriterios, del 1.1 al 1.4, del 2.1 al 2.3, el 3.1 y los 4.1 y 4.2. "
        "Tratan del alcance y el impacto sistémico del proveedor, la importancia e "
        "interdependencia de las entidades atendidas, la esencialidad del servicio "
        "y la disponibilidad de alternativas o la dificultad de migración.",
        "2024/1502",
    ),
    (
        "Enumeración",
        "¿Cuáles son los cuatro criterios del artículo 31.2 del Reglamento (UE) "
        "2022/2554 para designar un proveedor tercero de servicios de TIC como esencial?",
        "Impacto sistémico de un fallo, importancia sistémica de las entidades "
        "dependientes, dependencia respecto de funciones esenciales o importantes "
        "y grado de sustituibilidad del proveedor.",
        "2022/2554",
    ),
    (
        "Enumeración",
        "¿Qué tres comunicaciones sobre un incidente grave relacionado con las TIC "
        "regula el artículo 5 del Reglamento Delegado (UE) 2025/301?",
        "Notificación inicial, informe intermedio e informe final.",
        "2025/301",
    ),
    (
        "Comparación",
        "¿Qué regula el Reglamento Delegado (UE) 2025/301 y qué regula el Reglamento "
        "de Ejecución (UE) 2025/302 respecto a la notificación de incidentes graves relacionados con las TIC?",
        "2025/301 especifica contenido y plazos de la notificación inicial y los "
        "informes intermedio y final. 2025/302 establece formularios, plantillas "
        "y procedimientos normalizados para informar.",
        "2025/301 y 2025/302",
    ),
    (
        "Comparación",
        "¿Qué regula el Reglamento Delegado (UE) 2024/1502 y qué regula el Reglamento "
        "Delegado (UE) 2024/1505 sobre los proveedores terceros esenciales de servicios de TIC?",
        "2024/1502 desarrolla los criterios para designarlos como esenciales. "
        "2024/1505 determina las tasas de supervisión y sus modalidades de pago.",
        "2024/1502 y 2024/1505",
    ),
    (
        "Comparación",
        "¿En qué se diferencian el Reglamento Delegado (UE) 2024/1772 y el Reglamento "
        "Delegado (UE) 2025/301 en materia de incidentes TIC?",
        "2024/1772 especifica criterios y umbrales para clasificar incidentes y "
        "ciberamenazas. 2025/301 especifica contenido y plazos de las notificaciones "
        "e informes de incidentes graves.",
        "2024/1772 y 2025/301",
    ),
    (
        "Fuera del corpus",
        "¿Cuál es la capital de Canadá?",
        "No hay evidencia en los trece reglamentos DORA. Debe abstenerse y no citar fuentes.",
        "Ninguno",
    ),
    (
        "Fuera del corpus",
        "¿Quién escribió Don Quijote de la Mancha?",
        "No hay evidencia en los trece reglamentos DORA. Debe abstenerse y no citar fuentes.",
        "Ninguno",
    ),
    (
        "Fuera del corpus",
        "¿Cuánto es siete por ocho?",
        "No hay evidencia en los trece reglamentos DORA. Debe abstenerse y no citar fuentes.",
        "Ninguno",
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Guarda doce consultas para comparar manualmente.")
    parser.add_argument("output", type=Path, help="Archivo de texto para el informe")
    output = parser.parse_args().output
    start = time.perf_counter()

    with output.open("w", encoding="utf-8") as report:
        print(f"Modelo: {CHAT_MODEL}\nk: {K}", file=report)
        for number, (kind, question, expected, regulations) in enumerate(CASES, start=1):
            print(f"[{number}/{len(CASES)}] {kind}", flush=True)
            print('\n', file=report)
            print('#'*150, file=report)
            print(f"Caso {number}. {kind}\nPregunta: {question}", file=report, flush=True)
            print('#'*150, file=report)

            documents = search_index(question, k=K)
            print("Evidencia recuperada:", file=report)
            for doc in documents:
                print(f"- {page_reference(doc)}. {doc.metadata['url']}", file=report)
                print(doc.page_content, file=report)

            answer, sources = answer_from_documents(question, documents)
            print('\n', file=report)
            print(f"Respuesta del RAG: {answer}", file=report)
            print("Fuentes citadas por el RAG:", file=report)
            for doc in sources:
                print(f"- {page_reference(doc)}. {doc.metadata['url']}", file=report)
            print(f"Respuesta esperada aproximada: {expected}", file=report)
            print(f"Reglamentos esperados: {regulations}", file=report, flush=True)

        elapsed = time.perf_counter() - start
        timing = f"Tiempo total: {elapsed:.2f} s ({elapsed / 60:.2f} min)"
        print(f"\n{timing}", file=report)

    print(f"Informe: {output}")
    print(timing)


if __name__ == "__main__":
    main()
