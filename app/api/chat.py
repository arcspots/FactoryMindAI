from __future__ import annotations

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    status,
)

from app.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    SourceResponse,
)
from app.application.models import (
    PrescriptiveRequest,
)
from app.bootstrap.factory import (
    FactoryMindApplication,
)


router = APIRouter(
    prefix="/chat",
    tags=["Prescriptive AI"],
)


def _get_application(
    request: Request,
) -> FactoryMindApplication:
    """
    Recupera a instância compartilhada
    do FactoryMind AI.
    """

    application = getattr(
        request.app.state,
        "factorymind",
        None,
    )

    if application is None:
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail=(
                "O FactoryMind AI ainda não "
                "foi inicializado."
            ),
        )

    return application


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_200_OK,
    summary="Gerar análise prescritiva",
)
def analyze(
    payload: AnalyzeRequest,
    request: Request,
) -> AnalyzeResponse:
    """
    Recupera conhecimento documental e gera
    uma resposta técnica para a condição informada.
    """

    application = _get_application(
        request
    )

    try:
        result = (
            application
            .prescriptive_service
            .analyze(
                PrescriptiveRequest(
                    fault=payload.fault,
                    question=payload.question,
                    top_k=payload.top_k,
                    minimum_score=(
                        payload.minimum_score
                    ),
                )
            )
        )

    except ValueError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_422_UNPROCESSABLE_ENTITY
            ),
            detail=str(error),
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail=str(error),
        ) from error

    sources = [
        SourceResponse(
            document_id=context.document_id,
            document_title=(
                context.document_title
            ),
            source_path=context.source_path,
            page=context.page_number,
            chunk=context.chunk_id,
            similarity=context.score,
        )
        for context in result.retrieval.contexts
    ]

    return AnalyzeResponse(
        fault=result.fault,
        question=result.question,
        has_documentation=(
            result.has_documentation
        ),
        answer_generated=(
            result.answer_generated
        ),
        answer=(
            result.llm_response.content
        ),
        provider=(
            result
            .llm_response
            .provider_name
        ),
        model=(
            result
            .llm_response
            .model_name
        ),
        contexts_retrieved=len(
            result.retrieval.contexts
        ),
        sources=sources,
    )