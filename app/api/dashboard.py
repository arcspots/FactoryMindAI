from __future__ import annotations

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    status,
)

from app.api.schemas import StatisticsResponse
from app.bootstrap.factory import FactoryMindApplication


router = APIRouter(
    prefix="/dashboard",
    tags=["Dashboard"],
)


def _get_application(
    request: Request,
) -> FactoryMindApplication:
    """
    Recupera a aplicação inicializada
    durante o startup da API.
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


@router.get(
    "/statistics",
    response_model=StatisticsResponse,
    summary="Consultar estatísticas da aplicação",
)
def get_statistics(
    request: Request,
) -> StatisticsResponse:
    """
    Retorna informações da base documental,
    dos vetores e do provider de LLM.
    """

    application = _get_application(
        request
    )

    statistics = application.statistics()

    return StatisticsResponse(
        indexed_faults=statistics[
            "indexed_faults"
        ],
        total_chunks=statistics[
            "total_chunks"
        ],
        total_vectors=statistics[
            "total_vectors"
        ],
        vector_dimension=statistics[
            "vector_dimension"
        ],
        total_documents=statistics[
            "total_documents"
        ],
        document_ids=statistics[
            "document_ids"
        ],
        llm_provider=statistics[
            "llm_provider"
        ],
        llm_model=statistics[
            "llm_model"
        ],
    )