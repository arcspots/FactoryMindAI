from app.rag.chunker import DocumentChunker
from app.rag.document_router import DocumentRouter
from app.rag.loader import DocumentLoader


router = DocumentRouter()
loader = DocumentLoader()

chunker = DocumentChunker(
    chunk_size=800,
    chunk_overlap=150,
    minimum_chunk_size=100,
)

test_faults = [
    "rolamento_inner",
    "desalinhamento",
    "desbalanceamento",
    "correia",
    "polia",
    "cocked_rotor",
]

print("=" * 70)
print("FACTORYMIND AI - DOCUMENT CHUNKER REPORT")
print("=" * 70)

total_chunks = 0

for fault in test_faults:
    routing_result = router.route(fault)

    print(f"\nFALHA: {fault}")

    if not routing_result.has_documentation:
        print(routing_result.message)
        continue

    loaded_documents = loader.load_many(
        routing_result.documents
    )

    chunks = chunker.chunk_many(
        loaded_documents
    )

    total_chunks += len(chunks)

    print(
        f"Documentos carregados....: "
        f"{len(loaded_documents)}"
    )

    print(
        f"Chunks gerados...........: "
        f"{len(chunks)}"
    )

    if not chunks:
        print("Nenhum chunk foi gerado.")
        continue

    first_chunk = chunks[0]
    last_chunk = chunks[-1]

    print(
        f"Primeiro chunk...........: "
        f"{first_chunk.chunk_id}"
    )

    print(
        f"Página...................: "
        f"{first_chunk.page_number}"
    )

    print(
        f"Caracteres...............: "
        f"{first_chunk.character_count}"
    )

    print("\nPRÉVIA DO PRIMEIRO CHUNK")
    print("-" * 70)
    print(first_chunk.text[:500])
    print("-" * 70)

    print(
        f"Último chunk.............: "
        f"{last_chunk.chunk_id}"
    )

    print(
        f"Caracteres no último.....: "
        f"{last_chunk.character_count}"
    )

print("\nTOTAL DE CHUNKS")
print(f"Chunks gerados...........: {total_chunks}")

print("\n" + "=" * 70)
print("DOCUMENT CHUNKER CONCLUÍDO")
print("=" * 70)