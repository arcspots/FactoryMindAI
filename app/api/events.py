from __future__ import annotations

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    status,
)

from app.api.schemas import (
    EventAnalyzeRequest,
    EventAnalyzeResponse,
    SourceResponse,
)
from app.application.models import (
    PrescriptiveRequest,
)


router = APIRouter(
    prefix="/events",
    tags=["Industrial Events"],
)


@router.post(
    "/analyze",
    response_model=EventAnalyzeResponse,
    status_code=status.HTTP_200_OK,
    summary="Analisar evento industrial",
)
def analyze_event(
    payload: EventAnalyzeRequest,
    request: Request,
) -> EventAnalyzeResponse:
    """
    Recebe um evento industrial e executa
    a análise prescritiva da condição informada.

    A integração automática entre os sensores
    e a Similarity Engine será adicionada
    na próxima evolução do pipeline.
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

    return EventAnalyzeResponse(
        event_id=payload.event_id,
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