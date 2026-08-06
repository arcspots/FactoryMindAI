from __future__ import annotations

from fastapi import (
    APIRouter,
    Request,
)

from app.api.schemas import (
    DocumentResponse,
    DocumentsResponse,
)
from app.rag.document_catalog import (
    DOCUMENT_CATALOG,
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


@router.get(
    "",
    response_model=DocumentsResponse,
    summary="Listar documentos técnicos",
)
def list_documents(
    request: Request,
) -> DocumentsResponse:
    """
    Lista os documentos técnicos,
    seus arquivos e as falhas suportadas.
    """

    application = (
        request.app.state.factorymind
    )

    documents: list[DocumentResponse] = []

    for definition in DOCUMENT_CATALOG:
        path = definition.get_path(
            application
            .router
            .documents_directory
        )

        documents.append(
            DocumentResponse(
                document_id=(
                    definition.document_id
                ),
                title=definition.title,
                filename=definition.filename,
                description=(
                    definition.description
                ),
                supported_faults=list(
                    definition.supported_faults
                ),
                exists=path.exists(),
            )
        )

    return DocumentsResponse(
        total_documents=len(documents),
        supported_faults=(
            application
            .router
            .supported_faults()
        ),
        documents=documents,
    )


@router.get(
    "/supported-faults",
    response_model=list[str],
    summary="Listar falhas com documentação",
)
def list_supported_faults(
    request: Request,
) -> list[str]:
    """
    Retorna apenas as condições que possuem
    documentação técnica cadastrada.
    """

    application = (
        request.app.state.factorymind
    )

    return (
        application
        .router
        .supported_faults()
    )