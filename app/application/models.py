from __future__ import annotations

from dataclasses import dataclass

from app.llm.models import LLMResponse
from app.rag.generator import GeneratedPrompt
from app.rag.retriever import RetrievalResult


@dataclass(frozen=True)
class PrescriptiveRequest:
    """
    Representa uma consulta de manutenção
    enviada ao FactoryMind AI.
    """

    fault: str
    question: str
    top_k: int = 5
    minimum_score: float | None = 0.20


@dataclass(frozen=True)
class PrescriptiveResponse:
    """
    Resultado completo da análise prescritiva.
    """

    fault: str
    question: str
    retrieval: RetrievalResult
    generated_prompt: GeneratedPrompt
    llm_response: LLMResponse
    has_documentation: bool
    answer_generated: bool