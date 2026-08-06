from app.rag.chunker import DocumentChunker
from app.rag.document_router import DocumentRouter
from app.rag.embeddings import EmbeddingService
from app.rag.generator import PromptGenerator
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
prompt_generator = PromptGenerator()

faults_to_index = [
    "rolamento_inner",
    "desalinhamento",
    "desbalanceamento",
    "correia",
    "polia",
    "cocked_rotor",
]

all_chunks = []
known_chunk_ids: set[str] = set()

print("=" * 70)
print("FACTORYMIND AI - PROMPT GENERATOR REPORT")
print("=" * 70)

print("\nCONSTRUINDO BASE DOCUMENTAL")

for fault in faults_to_index:
    routing_result = router.route(
        fault
    )

    if not routing_result.has_documentation:
        continue

    loaded_documents = loader.load_many(
        routing_result.documents
    )

    chunks = chunker.chunk_many(
        loaded_documents
    )

    for chunk in chunks:
        if chunk.chunk_id in known_chunk_ids:
            continue

        all_chunks.append(chunk)
        known_chunk_ids.add(
            chunk.chunk_id
        )

print(
    f"Chunks únicos preparados.: "
    f"{len(all_chunks)}"
)

embedding_result = embedding_service.encode_chunks(
    tuple(all_chunks)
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
            "Quais inspeções e ações corretivas "
            "devem ser realizadas?"
        ),
    },
    {
        "fault": "rolamento_inner",
        "query": (
            "Quais são as possíveis causas "
            "da falha na pista interna?"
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

    retrieval_result = retriever.retrieve(
        fault=test_case["fault"],
        query=test_case["query"],
        top_k=4,
        minimum_score=0.20,
    )

    generated_prompt = prompt_generator.generate(
        retrieval_result
    )

    print(
        f"FALHA....................: "
        f"{generated_prompt.fault}"
    )

    print(
        f"PERGUNTA.................: "
        f"{generated_prompt.query}"
    )

    print(
        f"Pode gerar resposta......: "
        f"{generated_prompt.can_generate_answer}"
    )

    print(
        f"Contextos utilizados.....: "
        f"{generated_prompt.context_count}"
    )

    print(
        f"Fontes utilizadas........: "
        f"{generated_prompt.source_count}"
    )

    if generated_prompt.fallback_message:
        print(
            f"Fallback.................: "
            f"{generated_prompt.fallback_message}"
        )

    print("\nSYSTEM PROMPT")
    print("-" * 70)
    print(
        generated_prompt.system_prompt
    )
    print("-" * 70)

    print("\nUSER PROMPT")
    print("-" * 70)
    print(
        generated_prompt.user_prompt
    )
    print("-" * 70)

print("\n" + "=" * 70)
print("PROMPT GENERATOR CONCLUÍDO")
print("=" * 70)