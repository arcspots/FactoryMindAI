from __future__ import annotations

import os
from typing import Protocol

import openai
import requests
from dotenv import load_dotenv
from openai import OpenAI

from app.llm.models import (
    LLMRequest,
    LLMResponse,
)


load_dotenv()


class LLMProvider(Protocol):
    """
    Contrato implementado por todos
    os providers de modelos de linguagem.
    """

    provider_name: str
    model_name: str

    def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """
        Gera uma resposta usando os prompts.
        """
        ...


class BaseProviderValidator:
    """
    Centraliza as validações comuns
    aos providers de LLM.
    """

    @staticmethod
    def validate_request(
        request: LLMRequest,
    ) -> None:
        if not request.system_prompt.strip():
            raise ValueError(
                "O system prompt não pode estar vazio."
            )

        if not request.user_prompt.strip():
            raise ValueError(
                "O user prompt não pode estar vazio."
            )

        if not 0.0 <= request.temperature <= 2.0:
            raise ValueError(
                "A temperature deve estar entre 0 e 2."
            )

        if request.max_tokens <= 0:
            raise ValueError(
                "max_tokens deve ser maior que zero."
            )


class MockLLMProvider:
    """
    Provider simulado utilizado para
    testes sem dependência externa.
    """

    provider_name = "mock"
    model_name = "factorymind-mock-v1"

    def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        BaseProviderValidator.validate_request(
            request
        )

        content = """
CONDIÇÃO ANALISADA

A condição informada foi recebida corretamente pelo FactoryMind AI.

INTERPRETAÇÃO TÉCNICA

O pipeline recuperou a documentação técnica relacionada e construiu um
contexto estruturado para geração da recomendação.

STATUS DA INTEGRAÇÃO

- System Prompt recebido;
- User Prompt recebido;
- Regras contra alucinação aplicadas;
- Contextos documentais incluídos;
- Camada de LLM executada corretamente.

LIMITAÇÃO DESTE TESTE

Esta resposta foi produzida pelo provider simulado. Ela valida a
arquitetura, mas não representa uma recomendação gerada por uma
LLM real.

A decisão final deve ser validada por um profissional responsável.
""".strip()

        input_characters = (
            len(request.system_prompt)
            + len(request.user_prompt)
        )

        return LLMResponse(
            content=content,
            provider_name=self.provider_name,
            model_name=self.model_name,
            was_generated=True,
            input_characters=input_characters,
            output_characters=len(content),
        )


class OllamaProvider:
    """
    Provider local baseado no Ollama.

    Envia o System Prompt e o User Prompt
    para a API local do Ollama.
    """

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float = 300.0,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv(
                "OLLAMA_BASE_URL",
                "http://127.0.0.1:11434",
            )
        ).rstrip("/")

        self.model_name = (
            model_name
            or os.getenv(
                "OLLAMA_MODEL",
                "phi3:mini",
            )
        )

        self.timeout_seconds = (
            timeout_seconds
        )

    def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """
        Gera uma resposta real utilizando
        o modelo executado localmente.
        """

        BaseProviderValidator.validate_request(
            request
        )

        input_characters = (
            len(request.system_prompt)
            + len(request.user_prompt)
        )

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        request.system_prompt
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        request.user_prompt
                    ),
                },
            ],
            "stream": False,
            "options": {
                # Menor criatividade e menor risco
                # de inventar informações.
                "temperature": (
                    request.temperature
                ),

                # Limita o conjunto de palavras
                # consideradas durante a geração.
                "top_p": 0.85,

                # Reduz repetições de frases
                # e informações.
                "repeat_penalty": 1.15,

                # Quantidade máxima de tokens
                # produzidos na resposta.
                "num_predict": (
                    request.max_tokens
                ),

                # Tamanho máximo do contexto
                # processado pelo modelo.
                "num_ctx": 4096,
            },
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )

            if response.status_code >= 400:
                raise RuntimeError(
                    "O Ollama retornou erro HTTP "
                    f"{response.status_code}: "
                    f"{response.text}"
                )

            response_data = response.json()

        except requests.ConnectionError as error:
            raise RuntimeError(
                "Não foi possível conectar ao Ollama. "
                "Confirme se ele está aberto e executando "
                f"em {self.base_url}."
            ) from error

        except requests.Timeout as error:
            raise RuntimeError(
                "O Ollama demorou mais que o limite "
                "permitido para gerar a resposta."
            ) from error

        except requests.RequestException as error:
            raise RuntimeError(
                "Ocorreu uma falha durante a "
                "comunicação com o Ollama."
            ) from error

        try:
            response_data = response.json()

        except ValueError as error:
            raise RuntimeError(
                "O Ollama retornou uma resposta "
                "que não está em formato JSON válido."
            ) from error

        message = response_data.get(
            "message",
            {},
        )

        content = str(
            message.get(
                "content",
                "",
            )
        ).strip()

        if not content:
            raise RuntimeError(
                "O Ollama retornou uma resposta vazia."
            )

        return LLMResponse(
            content=content,
            provider_name=self.provider_name,
            model_name=self.model_name,
            was_generated=True,
            input_characters=input_characters,
            output_characters=len(content),
        )


class OpenAIProvider:
    """
    Provider real baseado na API da OpenAI.
    """

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float = 90.0,
    ) -> None:
        resolved_api_key = (
            api_key
            or os.getenv("OPENAI_API_KEY")
        )

        if not resolved_api_key:
            raise ValueError(
                "OPENAI_API_KEY não foi configurada."
            )

        self.model_name = (
            model_name
            or os.getenv(
                "OPENAI_MODEL",
                "gpt-5.5",
            )
        )

        self.client = OpenAI(
            api_key=resolved_api_key,
            timeout=timeout_seconds,
            max_retries=2,
        )

    def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        BaseProviderValidator.validate_request(
            request
        )

        input_characters = (
            len(request.system_prompt)
            + len(request.user_prompt)
        )

        try:
            response = self.client.responses.create(
                model=self.model_name,
                instructions=request.system_prompt,
                input=request.user_prompt,
                max_output_tokens=request.max_tokens,
                store=False,
            )

            content = (
                response.output_text
                or ""
            ).strip()

            if not content:
                raise RuntimeError(
                    "A OpenAI retornou uma resposta vazia."
                )

            return LLMResponse(
                content=content,
                provider_name=self.provider_name,
                model_name=self.model_name,
                was_generated=True,
                input_characters=input_characters,
                output_characters=len(content),
            )

        except openai.AuthenticationError as error:
            raise RuntimeError(
                "Falha de autenticação na OpenAI."
            ) from error

        except openai.PermissionDeniedError as error:
            raise RuntimeError(
                "Sua conta não possui permissão "
                f"para usar '{self.model_name}'."
            ) from error

        except openai.NotFoundError as error:
            raise RuntimeError(
                f"O modelo '{self.model_name}' "
                "não foi encontrado."
            ) from error

        except openai.RateLimitError as error:
            raise RuntimeError(
                "A API da OpenAI atingiu o limite "
                "ou não possui créditos."
            ) from error

        except openai.APITimeoutError as error:
            raise RuntimeError(
                "A requisição para a OpenAI "
                "excedeu o tempo limite."
            ) from error

        except openai.APIConnectionError as error:
            raise RuntimeError(
                "Não foi possível conectar à OpenAI."
            ) from error

        except openai.APIStatusError as error:
            raise RuntimeError(
                "A OpenAI retornou erro HTTP "
                f"{error.status_code}. "
                f"Request ID: {error.request_id}"
            ) from error


def create_llm_provider() -> LLMProvider:
    """
    Cria automaticamente o provider
    definido na variável LLM_PROVIDER.
    """

    provider_name = os.getenv(
        "LLM_PROVIDER",
        "mock",
    ).strip().lower()

    if provider_name == "mock":
        return MockLLMProvider()

    if provider_name == "ollama":
        return OllamaProvider()

    if provider_name == "openai":
        return OpenAIProvider()

    raise ValueError(
        "LLM_PROVIDER inválido. "
        "Utilize 'mock', 'ollama' ou 'openai'."
    )