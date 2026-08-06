from __future__ import annotations

from fastapi import (
    APIRouter,
    Request,
    status,
)

from app.api.schemas import HealthResponse


router = APIRouter(
    prefix="/health",
    tags=["Health"],
)


@router.get(
    "",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Verificar estado da aplicação",
)
def get_health(
    request: Request,
) -> HealthResponse:
    """
    Confirma que a API e a aplicação
    foram inicializadas corretamente.
    """

    application_ready = hasattr(
        request.app.state,
        "factorymind",
    )

    return HealthResponse(
        status=(
            "healthy"
            if application_ready
            else "starting"
        ),
        service="FactoryMind AI",
        version="1.0.0",
        application_ready=application_ready,
    )