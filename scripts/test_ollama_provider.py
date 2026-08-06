from app.llm.llm_service import LLMService
from app.llm.models import LLMRequest
from app.llm.providers import OllamaProvider


print("=" * 70)
print("FACTORYMIND AI - OLLAMA PROVIDER REPORT")
print("=" * 70)

provider = OllamaProvider()

service = LLMService(
    provider=provider,
    temperature=0.1,
    max_tokens=300,
)

request = LLMRequest(
    system_prompt=(
        "Você é um assistente técnico industrial. "
        "Responda de forma objetiva e em português."
    ),
    user_prompt=(
        "Responda somente com esta frase: "
        "Ollama integrado ao FactoryMind AI."
    ),
    temperature=0.1,
    max_tokens=300,
)

response = provider.generate(
    request
)

print(
    f"\nProvider.................: "
    f"{response.provider_name}"
)

print(
    f"Modelo...................: "
    f"{response.model_name}"
)

print(
    f"Resposta gerada..........: "
    f"{response.was_generated}"
)

print("\nRESPOSTA")
print("-" * 70)
print(response.content)
print("-" * 70)

print("\n" + "=" * 70)
print("OLLAMA PROVIDER CONCLUÍDO")
print("=" * 70)