from ingest import search_index

results = search_index("¿Cuáles son los criterios para designar proveedores TIC esenciales?", k=5)
for doc in results:
    print(doc.metadata["regulation"], "página", doc.metadata["page"])
    print(doc.page_content, "\n")