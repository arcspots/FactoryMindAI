from app.application.models import (
    PrescriptiveRequest,
)
from app.application.prescriptive_service import (
    PrescriptiveService,
)
from app.llm.llm_service import LLMService
from app.llm.providers import MockLLMProvider
from app.rag.chunker import DocumentChunker
from app.rag.document_router import DocumentRouter
from app.rag.embeddings import EmbeddingService
from app.rag.generator import PromptGenerator
from app.rag.loader import DocumentLoader
from app.rag.retriever import DocumentRetriever
from app.rag.vector_store import InMemoryVectorStore


print("=" * 70)
print("FACTORYMIND AI - PRESCRIPTIVE SERVICE REPORT")
print("=" * 70)


# ==========================================================
# 1. CONSTRUÇÃO DA BASE DOCUMENTAL
# ==========================================================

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
known_chunk_ids: set[str] = set()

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


# ==========================================================
# 2. CONSTRUÇÃO DOS SERVIÇOS
# ==========================================================

retriever = DocumentRetriever(
    router=router,
    embedding_service=embedding_service,
    vector_store=vector_store,
)

prompt_generator = PromptGenerator()

llm_service = LLMService(
    provider=MockLLMProvider(),
    temperature=0.1,
    max_tokens=1200,
)

prescriptive_service = PrescriptiveService(
    retriever=retriever,
    prompt_generator=prompt_generator,
    llm_service=llm_service,
)


# ==========================================================
# 3. TESTES
# ==========================================================

test_requests = [
    PrescriptiveRequest(
        fault="desalinhamento",
        question=(
            "Quais inspeções, cuidados de segurança "
            "e ações corretivas devem ser realizados?"
        ),
        top_k=5,
        minimum_score=0.20,
    ),
    PrescriptiveRequest(
        fault="rolamento_inner",
        question=(
            "Quais são as possíveis causas "
            "da falha na pista interna?"
        ),
        top_k=4,
        minimum_score=0.20,
    ),
    PrescriptiveRequest(
        fault="falta_fase",
        question=(
            "Como corrigir uma falta de fase?"
        ),
        top_k=4,
        minimum_score=0.20,
    ),
]

for request in test_requests:
    print("\n" + "=" * 70)

    response = prescriptive_service.analyze(
        request
    )

    print(
        f"FALHA....................: "
        f"{response.fault}"
    )

    print(
        f"PERGUNTA.................: "
        f"{response.question}"
    )

    print(
        f"Possui documentação......: "
        f"{response.has_documentation}"
    )

    print(
        f"Contextos recuperados....: "
        f"{len(response.retrieval.contexts)}"
    )

    print(
        f"Pode gerar resposta......: "
        f"{response.generated_prompt.can_generate_answer}"
    )

    print(
        f"Resposta gerada por LLM..: "
        f"{response.answer_generated}"
    )

    print(
        f"Provider.................: "
        f"{response.llm_response.provider_name}"
    )

    print(
        f"Modelo...................: "
        f"{response.llm_response.model_name}"
    )

    print("\nRESPOSTA FINAL")
    print("-" * 70)
    print(
        response.llm_response.content
    )
    print("-" * 70)

    if response.retrieval.contexts:
        print("\nFONTES RECUPERADAS")

        for context in (
            response.retrieval.contexts
        ):
            print(
                f"- {context.document_title}"
            )
            print(
                f"  Página: "
                f"{context.page_number}"
            )
            print(
                f"  Chunk: "
                f"{context.chunk_id}"
            )
            print(
                f"  Similaridade: "
                f"{context.score:.4f}"
            )

print("\n" + "=" * 70)
print("PRESCRIPTIVE SERVICE CONCLUÍDO")
print("=" * 70)