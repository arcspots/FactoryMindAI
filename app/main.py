from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import (
    CORSMiddleware,
)

from app.api import (
    analytics,
    chat,
    dashboard,
    documents,
    events,
    health,
)
from app.bootstrap.factory import (
    FactoryMindApplication,
)


@asynccontextmanager
async def lifespan(
    app: FastAPI,
) -> AsyncIterator[None]:
    """
    Inicializa o FactoryMind AI uma única vez.

    O modelo de embeddings e o Vector Store
    não são reconstruídos a cada requisição.

    O provider da LLM é definido pelo arquivo .env.
    """

    print("=" * 70)
    print("INICIALIZANDO FACTORYMIND AI")
    print("=" * 70)

    # A Factory lê automaticamente:
    # LLM_PROVIDER=mock
    # LLM_PROVIDER=ollama
    # LLM_PROVIDER=openai
    app.state.factorymind = (
        FactoryMindApplication()
    )

    statistics = (
        app.state
        .factorymind
        .statistics()
    )

    print(
        f"Chunks indexados.........: "
        f"{statistics['total_chunks']}"
    )

    print(
        f"Vetores armazenados......: "
        f"{statistics['total_vectors']}"
    )

    print(
        f"Dimensão dos vetores.....: "
        f"{statistics['vector_dimension']}"
    )

    print(
        f"Documentos indexados.....: "
        f"{statistics['total_documents']}"
    )

    print(
        f"Provider de LLM..........: "
        f"{statistics['llm_provider']}"
    )

    print(
        f"Modelo de LLM............: "
        f"{statistics['llm_model']}"
    )

    print("=" * 70)
    print("FACTORYMIND AI PRONTO")
    print("=" * 70)

    yield

    print("=" * 70)
    print("ENCERRANDO FACTORYMIND AI")
    print("=" * 70)

    if hasattr(
        app.state,
        "factorymind",
    ):
        del app.state.factorymind


app = FastAPI(
    title="FactoryMind AI API",
    description=(
        "API de manutenção prescritiva que combina "
        "dados industriais, busca por similaridade, "
        "documentação técnica, embeddings, RAG "
        "e modelos de linguagem."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(
    health.router
)

app.include_router(
    dashboard.router
)

app.include_router(
    documents.router
)

app.include_router(
    chat.router
)

app.include_router(
    events.router
)

app.include_router(
    analytics.router
)


@app.get(
    "/",
    tags=["Root"],
    summary="Informações da API",
)
def root() -> dict[str, str]:
    """
    Endpoint inicial da aplicação.
    """

    return {
        "service": "FactoryMind AI API",
        "version": "1.0.0",
        "status": "online",
        "documentation": "/docs",
    }