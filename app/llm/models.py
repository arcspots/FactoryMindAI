from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LLMRequest:
    """
    Representa a requisição enviada
    para um modelo de linguagem.
    """

    system_prompt: str
    user_prompt: str
    temperature: float = 0.1
    max_tokens: int = 1200


@dataclass(frozen=True)
class LLMResponse:
    """
    Representa a resposta produzida
    pelo modelo de linguagem.
    """

    content: str
    provider_name: str
    model_name: str
    was_generated: bool
    input_characters: int
    output_characters: int