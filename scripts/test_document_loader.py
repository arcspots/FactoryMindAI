from app.rag.document_router import DocumentRouter
from app.rag.loader import DocumentLoader


router = DocumentRouter()

loader = DocumentLoader()


test_faults = [
    "rolamento_inner",
    "desalinhamento",
    "desbalanceamento",
    "correia",
    "polia",
    "cocked_rotor",
]


print("=" * 70)
print("FACTORYMIND AI - DOCUMENT LOADER REPORT")
print("=" * 70)


for fault in test_faults:

    routing_result = router.route(fault)

    print(f"\nFALHA: {fault}")

    if not routing_result.has_documentation:

        print(
            routing_result.message
        )

        continue

    loaded_documents = loader.load_many(
        routing_result.documents
    )

    for document in loaded_documents:

        print(
            f"\nDocumento...............: {document.title}"
        )

        print(
            f"Caminho.................: {document.source_path}"
        )

        print(
            f"Total de páginas........: {document.total_pages}"
        )

        print(
            f"Páginas com texto.......: {len(document.pages)}"
        )

        print(
            f"Caracteres extraídos....: {document.total_characters}"
        )

        if document.pages:

            first_page = document.pages[0]

            print(
                f"Primeira página útil....: {first_page.page_number}"
            )

            print("\nPRÉVIA DO TEXTO")
            print("-" * 70)

            print(
                first_page.text[:500]
            )

            print("-" * 70)

print("\n" + "=" * 70)
print("DOCUMENT LOADER CONCLUÍDO")
print("=" * 70)