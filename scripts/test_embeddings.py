from app.rag.chunker import DocumentChunker
from app.rag.document_router import DocumentRouter
from app.rag.embeddings import EmbeddingService # type: ignore
from app.rag.loader import DocumentLoader


router = DocumentRouter()
loader = DocumentLoader()

chunker = DocumentChunker(
    chunk_size=800,
    chunk_overlap=150,
    minimum_chunk_size=100,
)

embedding_service = EmbeddingService()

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
print("FACTORYMIND AI - EMBEDDINGS REPORT")
print("=" * 70)

for fault in test_faults:
    routing_result = router.route(fault)

    if not routing_result.has_documentation:
        print(
            f"\nSem documentação para: {fault}"
        )
        continue

    loaded_documents = loader.load_many(
        routing_result.documents
    )

    chunks = chunker.chunk_many(
        loaded_documents
    )

    all_chunks.extend(chunks)

print(
    f"\nChunks preparados........: "
    f"{len(all_chunks)}"
)

embedding_result = (
    embedding_service.encode_chunks(
        tuple(all_chunks)
    )
)

print(
    f"Modelo utilizado.........: "
    f"{embedding_result.model_name}"
)

print(
    f"Quantidade de vetores....: "
    f"{len(embedding_result.vectors)}"
)

print(
    f"Dimensão dos vetores.....: "
    f"{embedding_result.vector_dimension}"
)

print(
    f"Formato da matriz........: "
    f"{embedding_result.vectors.shape}"
)

print(
    f"Tipo numérico............: "
    f"{embedding_result.vectors.dtype}"
)

print("\nTESTE SEMÂNTICO")

query = (
    "Como corrigir uma falha "
    "no rolamento interno?"
)

query_vector = (
    embedding_service.encode_query(
        query
    )
)

similarities = []

for embedded_chunk in (
    embedding_result.embedded_chunks
):
    similarity = (
        embedding_service.cosine_similarity(
            query_vector,
            embedded_chunk.vector,
        )
    )

    similarities.append(
        (
            similarity,
            embedded_chunk.chunk,
        )
    )

similarities.sort(
    key=lambda item: item[0],
    reverse=True,
)

top_results = similarities[:5]

print(f"Pergunta.................: {query}")

print("\nCHUNKS MAIS PARECIDOS")

for position, (
    similarity,
    chunk,
) in enumerate(
    top_results,
    start=1,
):
    print(
        f"\nResultado {position}"
    )
    print(
        f"Documento................: "
        f"{chunk.document_title}"
    )
    print(
        f"Chunk....................: "
        f"{chunk.chunk_id}"
    )
    print(
        f"Página...................: "
        f"{chunk.page_number}"
    )
    print(
        f"Similaridade.............: "
        f"{similarity:.4f}"
    )

    print("Trecho:")
    print("-" * 70)
    print(chunk.text[:500])
    print("-" * 70)

print("\n" + "=" * 70)
print("EMBEDDINGS CONCLUÍDOS")
print("=" * 70)