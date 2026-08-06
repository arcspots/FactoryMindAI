from app.rag.chunker import DocumentChunker
from app.rag.document_router import DocumentRouter
from app.rag.embeddings import EmbeddingService
from app.rag.loader import DocumentLoader
from app.rag.retriever import DocumentRetriever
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

faults_to_index = [
    "rolamento_inner",
    "desalinhamento",
    "desbalanceamento",
    "correia",
    "polia",
    "cocked_rotor",
]

all_chunks = []

print("=" * 70)
print("FACTORYMIND AI - RETRIEVER REPORT")
print("=" * 70)

print("\nCONSTRUINDO ÍNDICE DOCUMENTAL")

for fault in faults_to_index:
    routing_result = router.route(fault)

    if not routing_result.has_documentation:
        continue

    loaded_documents = loader.load_many(
        routing_result.documents
    )

    chunks = chunker.chunk_many(
        loaded_documents
    )

    known_chunk_ids = {
        chunk.chunk_id
        for chunk in all_chunks
    }

    for chunk in chunks:
        if chunk.chunk_id not in known_chunk_ids:
            all_chunks.append(chunk)
            known_chunk_ids.add(
                chunk.chunk_id
            )

print(
    f"Chunks únicos preparados.: "
    f"{len(all_chunks)}"
)

embedding_result = (
    embedding_service.encode_chunks(
        tuple(all_chunks)
    )
)

vector_store.build(
    embedding_result
)

retriever = DocumentRetriever(
    router=router,
    embedding_service=embedding_service,
    vector_store=vector_store,
)

test_cases = [
    {
        "fault": "desalinhamento",
        "query": (
            "Quais etapas devem ser executadas "
            "para corrigir o desalinhamento?"
        ),
    },
    {
        "fault": "rolamento_inner",
        "query": (
            "Quais causas e inspeções são "
            "recomendadas para falha na pista interna?"
        ),
    },
    {
        "fault": "falta_fase",
        "query": (
            "Como corrigir uma falta de fase?"
        ),
    },
]

for test_case in test_cases:
    print("\n" + "=" * 70)
    print(
        f"FALHA: {test_case['fault']}"
    )
    print(
        f"PERGUNTA: {test_case['query']}"
    )

    result = retriever.retrieve(
        fault=test_case["fault"],
        query=test_case["query"],
        top_k=4,
        minimum_score=0.20,
    )

    print(
        f"Possui documentação.....: "
        f"{result.has_documentation}"
    )

    print(
        f"Mensagem.................: "
        f"{result.message}"
    )

    if not result.contexts:
        print(
            "Contextos recuperados....: nenhum"
        )
        continue

    print(
        f"Contextos recuperados....: "
        f"{len(result.contexts)}"
    )

    for context in result.contexts:
        print(
            f"\nResultado {context.rank}"
        )
        print(
            f"Documento...............: "
            f"{context.document_id}"
        )
        print(
            f"Título..................: "
            f"{context.document_title}"
        )
        print(
            f"Página..................: "
            f"{context.page_number}"
        )
        print(
            f"Chunk...................: "
            f"{context.chunk_id}"
        )
        print(
            f"Similaridade............: "
            f"{context.score:.4f}"
        )

        print("Trecho:")
        print("-" * 70)
        print(
            context.text[:600]
        )
        print("-" * 70)

print("\n" + "=" * 70)
print("RETRIEVER CONCLUÍDO")
print("=" * 70)