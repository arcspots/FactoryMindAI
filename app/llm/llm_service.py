from __future__ import annotations

from app.llm.models import (
    LLMRequest,
    LLMResponse,
)
from app.llm.providers import LLMProvider
from app.rag.generator import GeneratedPrompt


class LLMService:
    """
    Coordena o envio dos prompts
    para um provider de linguagem.

    LLM Service = ponte entre o Generator
    e o modelo de linguagem.
    """

    def __init__(
        self,
        provider: LLMProvider,
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> None:
        if not 0.0 <= temperature <= 2.0:
            raise ValueError(
                "A temperature deve estar entre 0 e 2."
            )

        if max_tokens <= 0:
            raise ValueError(
                "max_tokens deve ser maior que zero."
            )

        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens

    def answer(
        self,
        generated_prompt: GeneratedPrompt,
    ) -> LLMResponse:
        """
        Gera a resposta final do sistema.
        """

        if not generated_prompt.can_generate_answer:
            return self._build_fallback_response(
                generated_prompt
            )

        request = LLMRequest(
            system_prompt=(
                generated_prompt.system_prompt
            ),
            user_prompt=(
                generated_prompt.user_prompt
            ),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        return self.provider.generate(
            request
        )

    def _build_fallback_response(
        self,
        generated_prompt: GeneratedPrompt,
    ) -> LLMResponse:
        """
        Retorna diretamente o fallback quando
        não existe documentação suficiente.

        A LLM nem sequer é chamada.
        """

        content = (
            generated_prompt.fallback_message
            or (
                "Não existe contexto documental "
                "suficiente para gerar uma recomendação."
            )
        )

        return LLMResponse(
            content=content,
            provider_name="factorymind-fallback",
            model_name="no-model-required",
            was_generated=False,
            input_characters=0,
            output_characters=len(content),
        )