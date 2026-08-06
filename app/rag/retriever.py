from __future__ import annotations

from dataclasses import dataclass

from app.rag.document_router import (
    DocumentRouter,
    RoutedDocument,
)
from app.rag.embeddings import EmbeddingService
from app.rag.vector_store import (
    InMemoryVectorStore,
    VectorSearchResult,
)


@dataclass(frozen=True)
class RetrievedContext:
    """
    Representa um trecho recuperado
    para compor o contexto da LLM.
    """

    rank: int
    document_id: str
    document_title: str
    source_path: str
    page_number: int
    chunk_id: str
    text: str
    score: float


@dataclass(frozen=True)
class RetrievalResult:
    """
    Resultado completo da recuperação documental.
    """

    fault: str
    query: str
    has_documentation: bool
    contexts: tuple[RetrievedContext, ...]
    routed_documents: tuple[RoutedDocument, ...]
    message: str


class DocumentRetriever:
    """
    Coordena o Document Router,
    o serviço de embeddings e o Vector Store.

    Retriever = busca os trechos mais relevantes
    dentro dos documentos permitidos.
    """

    def __init__(
        self,
        router: DocumentRouter,
        embedding_service: EmbeddingService,
        vector_store: InMemoryVectorStore,
    ) -> None:
        self.router = router
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(
        self,
        fault: str,
        query: str,
        top_k: int = 5,
        minimum_score: float | None = None,
    ) -> RetrievalResult:
        """
        Recupera os melhores trechos
        para uma falha e uma pergunta.
        """

        normalized_fault = str(fault).strip().lower()
        cleaned_query = str(query).strip()

        if not normalized_fault:
            raise ValueError(
                "A falha não pode estar vazia."
            )

        if not cleaned_query:
            raise ValueError(
                "A pergunta não pode estar vazia."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k deve ser maior que zero."
            )

        routing_result = self.router.route(
            normalized_fault
        )

        if not routing_result.has_documentation:
            return RetrievalResult(
                fault=normalized_fault,
                query=cleaned_query,
                has_documentation=False,
                contexts=(),
                routed_documents=(
                    routing_result.documents
                ),
                message=routing_result.message,
            )

        document_ids = {
            document.document_id
            for document
            in routing_result.documents
        }

        query_vector = (
            self.embedding_service
            .encode_query(cleaned_query)
        )

        search_results = (
            self.vector_store.search(
                query_vector=query_vector,
                top_k=top_k,
                document_ids=document_ids,
                minimum_score=minimum_score,
            )
        )

        contexts = self._build_contexts(
            search_results
        )

        if not contexts:
            return RetrievalResult(
                fault=normalized_fault,
                query=cleaned_query,
                has_documentation=True,
                contexts=(),
                routed_documents=(
                    routing_result.documents
                ),
                message=(
                    "Existe documentação para a falha, "
                    "mas nenhum trecho relevante foi "
                    "encontrado para a pergunta."
                ),
            )

        return RetrievalResult(
            fault=normalized_fault,
            query=cleaned_query,
            has_documentation=True,
            contexts=contexts,
            routed_documents=(
                routing_result.documents
            ),
            message=(
                f"Foram recuperados {len(contexts)} "
                f"trecho(s) técnicos para a falha "
                f"'{normalized_fault}'."
            ),
        )

    @staticmethod
    def _build_contexts(
        search_results: tuple[
            VectorSearchResult,
            ...
        ],
    ) -> tuple[RetrievedContext, ...]:
        """
        Converte os resultados vetoriais
        em contextos prontos para a LLM.
        """

        return tuple(
            RetrievedContext(
                rank=result.rank,
                document_id=(
                    result.chunk.document_id
                ),
                document_title=(
                    result.chunk.document_title
                ),
                source_path=str(
                    result.chunk.source_path
                ),
                page_number=(
                    result.chunk.page_number
                ),
                chunk_id=(
                    result.chunk.chunk_id
                ),
                text=result.chunk.text,
                score=result.score,
            )
            for result in search_results
        )