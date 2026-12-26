"""Muestra los fragmentos recuperados en una consulta de prueba."""

import sys
from pathlib import Path

# Permite ejecutar este archivo por ruta desde la raíz del proyecto.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ingest import search_index

results = search_index("¿Cuáles son los criterios para designar proveedores TIC esenciales?", k=5)
for doc in results:
    print(doc.metadata["regulation"], "página", doc.metadata["page"])
    print(doc.page_content, "\n")
