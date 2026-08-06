from app.rag.chunker import DocumentChunker
from app.rag.document_router import DocumentRouter
from app.rag.embeddings import EmbeddingService
from app.rag.loader import DocumentLoader
from app.rag.vector_store import InMemoryVectorStore


router = DocumentRouter()
loader = DocumentLoader()

chunker = DocumentChunker(
    chunk_size=800,
    chunk_overlap=150,
    minimum_chunk_size=100,
)

embedding_service = EmbeddingService()
vector_store = InMemoryVectorStore()

test_faults = [
    "rolamento_inner",
    "desalinhamento",
    "desbalanceamento",
    "correia",
    "polia",
    "cocked_rotor",
]

all_chunks = []

print("=" * 70)
print("FACTORYMIND AI - VECTOR STORE REPORT")
print("=" * 70)

for fault in test_faults:
    routing_result = router.route(fault)

    if not routing_result.has_documentation:
        continue

    loaded_documents = loader.load_many(
        routing_result.documents
    )

    chunks = chunker.chunk_many(
        loaded_documents
    )

    all_chunks.extend(chunks)

embedding_result = (
    embedding_service.encode_chunks(
        tuple(all_chunks)
    )
)

vector_store.build(
    embedding_result
)

statistics = vector_store.statistics()

print("\nESTATÍSTICAS DO ÍNDICE")

print(
    f"Vetores armazenados......: "
    f"{statistics['total_vectors']}"
)

print(
    f"Dimensão dos vetores.....: "
    f"{statistics['vector_dimension']}"
)

print(
    f"Documentos indexados.....: "
    f"{statistics['total_documents']}"
)

print("\nCHUNKS POR DOCUMENTO")

for document_id, count in (
    vector_store
    .document_chunk_count()
    .items()
):
    print(
        f"- {document_id}: {count}"
    )

query = (
    "Quais procedimentos são recomendados "
    "para corrigir um desalinhamento?"
)

query_vector = (
    embedding_service.encode_query(
        query
    )
)

print("\nPERGUNTA")
print(query)

print("\nBUSCA EM TODOS OS DOCUMENTOS")

all_results = vector_store.search(
    query_vector=query_vector,
    top_k=5,
)

for result in all_results:
    print(
        f"\nResultado {result.rank}"
    )
    print(
        f"Documento...............: "
        f"{result.chunk.document_id}"
    )
    print(
        f"Chunk...................: "
        f"{result.chunk.chunk_id}"
    )
    print(
        f"Página..................: "
        f"{result.chunk.page_number}"
    )
    print(
        f"Similaridade............: "
        f"{result.score:.4f}"
    )
    print("Trecho:")
    print("-" * 70)
    print(
        result.chunk.text[:500]
    )
    print("-" * 70)

routing_result = router.route(
    "desalinhamento"
)

allowed_document_ids = {
    document.document_id
    for document
    in routing_result.documents
}

print("\nBUSCA FILTRADA PELO DOCUMENT ROUTER")

filtered_results = vector_store.search(
    query_vector=query_vector,
    top_k=5,
    document_ids=allowed_document_ids,
)

for result in filtered_results:
    print(
        f"\nResultado {result.rank}"
    )
    print(
        f"Documento...............: "
        f"{result.chunk.document_id}"
    )
    print(
        f"Chunk...................: "
        f"{result.chunk.chunk_id}"
    )
    print(
        f"Página..................: "
        f"{result.chunk.page_number}"
    )
    print(
        f"Similaridade............: "
        f"{result.score:.4f}"
    )
    print("Trecho:")
    print("-" * 70)
    print(
        result.chunk.text[:500]
    )
    print("-" * 70)

print("\n" + "=" * 70)
print("VECTOR STORE CONCLUÍDO")
print("=" * 70)