from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.rag.chunker import DocumentChunk
from app.rag.embeddings import EmbeddingResult


@dataclass(frozen=True)
class VectorSearchResult:
    """
    Representa um resultado da busca vetorial.

    score:
        similaridade de cosseno entre
        a pergunta e o chunk encontrado.
    """

    rank: int
    chunk: DocumentChunk
    score: float


class InMemoryVectorStore:
    """
    Armazena embeddings em memória e realiza
    busca semântica por similaridade de cosseno.

    In-memory = dados mantidos na memória
    enquanto a aplicação estiver executando.
    """

    def __init__(self) -> None:
        self._vectors: np.ndarray | None = None
        self._chunks: tuple[DocumentChunk, ...] = ()
        self._vector_dimension: int | None = None
        self._is_ready = False

    def build(
        self,
        embedding_result: EmbeddingResult,
    ) -> None:
        """
        Constrói o índice vetorial com os
        embeddings dos documentos.
        """

        self._validate_embedding_result(
            embedding_result
        )

        vectors = np.asarray(
            embedding_result.vectors,
            dtype=np.float32,
        )

        chunks = tuple(
            embedded_chunk.chunk
            for embedded_chunk
            in embedding_result.embedded_chunks
        )

        self._vectors = vectors.copy()
        self._chunks = chunks
        self._vector_dimension = int(
            vectors.shape[1]
        )
        self._is_ready = True

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        document_ids: set[str] | None = None,
        minimum_score: float | None = None,
    ) -> tuple[VectorSearchResult, ...]:
        """
        Pesquisa os chunks semanticamente
        mais próximos da pergunta.

        document_ids:
            restringe a busca aos documentos
            selecionados pelo Document Router.

        minimum_score:
            descarta resultados abaixo
            da similaridade mínima.
        """

        self._validate_ready_state()

        if top_k <= 0:
            raise ValueError(
                "top_k deve ser maior que zero."
            )

        if (
            minimum_score is not None
            and not -1.0 <= minimum_score <= 1.0
        ):
            raise ValueError(
                "minimum_score deve estar entre -1 e 1."
            )

        assert self._vectors is not None
        assert self._vector_dimension is not None

        normalized_query = self._prepare_query_vector(
            query_vector
        )

        candidate_indices = self._get_candidate_indices(
            document_ids
        )

        if not candidate_indices:
            return ()

        candidate_vectors = self._vectors[
            candidate_indices
        ]

        scores = candidate_vectors @ normalized_query

        ranked_positions = np.argsort(
            scores
        )[::-1]

        results: list[VectorSearchResult] = []

        for position in ranked_positions:
            score = float(scores[position])

            if (
                minimum_score is not None
                and score < minimum_score
            ):
                continue

            original_index = candidate_indices[
                int(position)
            ]

            results.append(
                VectorSearchResult(
                    rank=len(results) + 1,
                    chunk=self._chunks[original_index],
                    score=round(score, 4),
                )
            )

            if len(results) >= top_k:
                break

        return tuple(results)

    def statistics(self) -> dict:
        """
        Retorna informações do índice vetorial.
        """

        self._validate_ready_state()

        document_ids = {
            chunk.document_id
            for chunk in self._chunks
        }

        return {
            "total_vectors": len(self._chunks),
            "vector_dimension": self._vector_dimension,
            "total_documents": len(document_ids),
            "document_ids": sorted(document_ids),
        }

    def document_chunk_count(
        self,
    ) -> dict[str, int]:
        """
        Retorna a quantidade de chunks
        armazenados por documento.
        """

        self._validate_ready_state()

        counts: dict[str, int] = {}

        for chunk in self._chunks:
            counts[chunk.document_id] = (
                counts.get(
                    chunk.document_id,
                    0,
                )
                + 1
            )

        return dict(
            sorted(counts.items())
        )

    def _get_candidate_indices(
        self,
        document_ids: set[str] | None,
    ) -> list[int]:
        """
        Retorna os índices permitidos
        para a pesquisa.
        """

        if document_ids is None:
            return list(
                range(len(self._chunks))
            )

        normalized_document_ids = {
            str(document_id).strip().lower()
            for document_id in document_ids
        }

        return [
            index
            for index, chunk in enumerate(
                self._chunks
            )
            if chunk.document_id.lower()
            in normalized_document_ids
        ]

    def _prepare_query_vector(
        self,
        query_vector: np.ndarray,
    ) -> np.ndarray:
        """
        Valida e normaliza o vetor da pergunta.
        """

        assert self._vector_dimension is not None

        vector = np.asarray(
            query_vector,
            dtype=np.float32,
        ).reshape(-1)

        if vector.size != self._vector_dimension:
            raise ValueError(
                "A dimensão do vetor da pergunta "
                f"deve ser {self._vector_dimension}, "
                f"mas foi recebido {vector.size}."
            )

        vector_norm = float(
            np.linalg.norm(vector)
        )

        if vector_norm == 0.0:
            raise ValueError(
                "O vetor da pergunta não pode ser zero."
            )

        return vector / vector_norm

    @staticmethod
    def _validate_embedding_result(
        embedding_result: EmbeddingResult,
    ) -> None:
        """
        Valida o resultado recebido
        pelo serviço de embeddings.
        """

        vectors = np.asarray(
            embedding_result.vectors
        )

        if vectors.ndim != 2:
            raise ValueError(
                "A matriz de embeddings "
                "deve possuir duas dimensões."
            )

        if vectors.shape[0] == 0:
            raise ValueError(
                "Nenhum vetor foi informado."
            )

        if (
            vectors.shape[0]
            != len(
                embedding_result.embedded_chunks
            )
        ):
            raise ValueError(
                "A quantidade de vetores é diferente "
                "da quantidade de chunks."
            )

    def _validate_ready_state(
        self,
    ) -> None:
        """
        Confirma que o índice já foi construído.
        """

        if not self._is_ready:
            raise RuntimeError(
                "O Vector Store ainda não foi construído. "
                "Execute build() antes da pesquisa."
            )