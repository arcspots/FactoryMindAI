from __future__ import annotations

from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class AnalyzeRequest(BaseModel):
    """
    Dados enviados para uma consulta
    prescritiva ao FactoryMind AI.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    fault: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description=(
            "Falha ou condição identificada "
            "para consulta documental."
        ),
        examples=["desalinhamento"],
    )

    question: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description=(
            "Pergunta realizada pelo técnico "
            "de manutenção."
        ),
        examples=[
            (
                "Quais inspeções, cuidados de segurança "
                "e ações corretivas devem ser realizados?"
            )
        ],
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description=(
            "Quantidade máxima de trechos "
            "documentais recuperados."
        ),
    )

    minimum_score: float | None = Field(
        default=0.20,
        ge=-1.0,
        le=1.0,
        description=(
            "Similaridade mínima aceita na "
            "recuperação vetorial."
        ),
    )


class SourceResponse(BaseModel):
    """
    Fonte documental utilizada na resposta.
    """

    document_id: str
    document_title: str
    source_path: str
    page: int
    chunk: str
    similarity: float


class AnalyzeResponse(BaseModel):
    """
    Resposta completa da análise prescritiva.
    """

    fault: str
    question: str

    has_documentation: bool
    answer_generated: bool

    answer: str

    provider: str
    model: str

    contexts_retrieved: int
    sources: list[SourceResponse]


class HealthResponse(BaseModel):
    """
    Estado atual da API.
    """

    status: str
    service: str
    version: str
    application_ready: bool


class StatisticsResponse(BaseModel):
    """
    Estatísticas da aplicação inicializada.
    """

    indexed_faults: list[str]

    total_chunks: int
    total_vectors: int
    vector_dimension: int
    total_documents: int

    document_ids: list[str]

    llm_provider: str
    llm_model: str


class DocumentResponse(BaseModel):
    """
    Documento técnico cadastrado.
    """

    document_id: str
    title: str
    filename: str
    description: str
    supported_faults: list[str]
    exists: bool


class DocumentsResponse(BaseModel):
    """
    Catálogo documental da aplicação.
    """

    total_documents: int
    supported_faults: list[str]
    documents: list[DocumentResponse]


class EventAnalyzeRequest(BaseModel):
    """
    Evento enviado por uma integração industrial.

    Nesta etapa, a condição já identificada
    é enviada juntamente com a pergunta.
    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="allow",
    )

    event_id: int | str | None = Field(
        default=None,
        description="Identificador do evento industrial.",
    )

    fault: str = Field(
        ...,
        min_length=2,
        max_length=100,
        examples=["cocked_rotor"],
    )

    question: str = Field(
        default=(
            "Quais inspeções, ações corretivas "
            "e cuidados de segurança são recomendados?"
        ),
        min_length=5,
        max_length=1000,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    minimum_score: float | None = Field(
        default=0.20,
        ge=-1.0,
        le=1.0,
    )

    sensor_data: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Métricas adicionais recebidas do "
            "equipamento industrial."
        ),
    )


class EventAnalyzeResponse(BaseModel):
    """
    Resposta gerada para um evento industrial.
    """

    event_id: int | str | None

    fault: str
    question: str

    has_documentation: bool
    answer_generated: bool

    answer: str

    provider: str
    model: str

    contexts_retrieved: int
    sources: list[SourceResponse]