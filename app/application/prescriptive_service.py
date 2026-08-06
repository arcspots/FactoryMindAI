from __future__ import annotations

from app.application.models import (
    PrescriptiveRequest,
    PrescriptiveResponse,
)
from app.llm.llm_service import LLMService
from app.rag.generator import PromptGenerator
from app.rag.retriever import DocumentRetriever


class PrescriptiveService:
    """
    Orquestra o fluxo principal de manutenção
    prescritiva do FactoryMind AI.

    Fluxo:

    falha + pergunta
        ↓
    Retriever
        ↓
    Prompt Generator
        ↓
    LLM Service
        ↓
    resposta técnica
    """

    def __init__(
        self,
        retriever: DocumentRetriever,
        prompt_generator: PromptGenerator,
        llm_service: LLMService,
    ) -> None:
        self.retriever = retriever
        self.prompt_generator = prompt_generator
        self.llm_service = llm_service

    def analyze(
        self,
        request: PrescriptiveRequest,
    ) -> PrescriptiveResponse:
        """
        Executa toda a análise prescritiva.
        """

        self._validate_request(request)

        normalized_fault = (
            request.fault
            .strip()
            .lower()
        )

        cleaned_question = (
            request.question
            .strip()
        )

        retrieval_result = (
            self.retriever.retrieve(
                fault=normalized_fault,
                query=cleaned_question,
                top_k=request.top_k,
                minimum_score=request.minimum_score,
            )
        )

        generated_prompt = (
            self.prompt_generator.generate(
                retrieval_result
            )
        )

        llm_response = (
            self.llm_service.answer(
                generated_prompt
            )
        )

        return PrescriptiveResponse(
            fault=normalized_fault,
            question=cleaned_question,
            retrieval=retrieval_result,
            generated_prompt=generated_prompt,
            llm_response=llm_response,
            has_documentation=(
                retrieval_result.has_documentation
            ),
            answer_generated=(
                llm_response.was_generated
            ),
        )

    @staticmethod
    def _validate_request(
        request: PrescriptiveRequest,
    ) -> None:
        """
        Valida a consulta antes de executar
        o pipeline.
        """

        if not request.fault.strip():
            raise ValueError(
                "A falha não pode estar vazia."
            )

        if not request.question.strip():
            raise ValueError(
                "A pergunta não pode estar vazia."
            )

        if request.top_k <= 0:
            raise ValueError(
                "top_k deve ser maior que zero."
            )

        if (
            request.minimum_score is not None
            and not -1.0
            <= request.minimum_score
            <= 1.0
        ):
            raise ValueError(
                "minimum_score deve estar "
                "entre -1 e 1."
            )