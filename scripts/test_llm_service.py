from app.llm.llm_service import LLMService
from app.llm.providers import MockLLMProvider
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

provider = MockLLMProvider()

llm_service = LLMService(
    provider=provider,
    temperature=0.1,
    max_tokens=1200,
)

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
print("FACTORYMIND AI - LLM SERVICE REPORT")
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
            "Quais inspeções e ações corretivas "
            "devem ser realizadas?"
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
        f"FALHA....................: "
        f"{test_case['fault']}"
    )

    print(
        f"PERGUNTA.................: "
        f"{test_case['query']}"
    )

    retrieval_result = retriever.retrieve(
        fault=test_case["fault"],
        query=test_case["query"],
        top_k=4,
        minimum_score=0.20,
    )

    generated_prompt = prompt_generator.generate(
        retrieval_result
    )

    response = llm_service.answer(
        generated_prompt
    )

    print(
        f"Provider.................: "
        f"{response.provider_name}"
    )

    print(
        f"Modelo...................: "
        f"{response.model_name}"
    )

    print(
        f"Resposta gerada por LLM..: "
        f"{response.was_generated}"
    )

    print(
        f"Caracteres de entrada....: "
        f"{response.input_characters}"
    )

    print(
        f"Caracteres de saída......: "
        f"{response.output_characters}"
    )

    print("\nRESPOSTA")
    print("-" * 70)
    print(response.content)
    print("-" * 70)

print("\n" + "=" * 70)
print("LLM SERVICE CONCLUÍDO")
print("=" * 70)