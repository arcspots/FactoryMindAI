from app.application.models import (
    PrescriptiveRequest,
)
from app.bootstrap.factory import (
    FactoryMindApplication,
)
from app.llm.providers import (
    MockLLMProvider,
)


print("=" * 70)
print("FACTORYMIND AI - APPLICATION FACTORY REPORT")
print("=" * 70)

print("\nINICIALIZANDO A APLICAÇÃO")

application = FactoryMindApplication(
    llm_provider=MockLLMProvider()
)

statistics = application.statistics()

print("\nESTATÍSTICAS")

print(
    f"Chunks indexados.........: "
    f"{statistics['total_chunks']}"
)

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

print(
    f"Provider de LLM..........: "
    f"{statistics['llm_provider']}"
)

print(
    f"Modelo de LLM............: "
    f"{statistics['llm_model']}"
)

print("\nEXECUTANDO CONSULTA")

request = PrescriptiveRequest(
    fault="desalinhamento",
    question=(
        "Quais inspeções, cuidados de segurança "
        "e ações corretivas devem ser realizados?"
    ),
    top_k=5,
    minimum_score=0.20,
)

response = (
    application
    .prescriptive_service
    .analyze(request)
)

print(
    f"\nFalha....................: "
    f"{response.fault}"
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
    f"Resposta gerada por LLM..: "
    f"{response.answer_generated}"
)

print("\nRESPOSTA FINAL")
print("-" * 70)
print(
    response.llm_response.content
)
print("-" * 70)

print("\nFONTES")

for context in response.retrieval.contexts:
    print(
        f"- Documento: "
        f"{context.document_title}"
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
print("APPLICATION FACTORY CONCLUÍDA")
print("=" * 70)