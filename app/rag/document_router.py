from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.rag.document_catalog import (
    DOCUMENT_CATALOG,
    DocumentDefinition,
)


@dataclass(frozen=True)
class RoutedDocument:
    """
    Documento selecionado para uma falha.
    """

    document_id: str
    title: str
    path: Path
    description: str
    exists: bool


@dataclass(frozen=True)
class DocumentRoutingResult:
    """
    Resultado do roteamento documental.
    """

    fault: str
    has_documentation: bool
    documents: tuple[RoutedDocument, ...]
    message: str


class DocumentRouter:
    """
    Seleciona os documentos relacionados
    à falha identificada pelo sistema.

    Document Router = escolhe quais documentos
    devem ser consultados pelo RAG.
    """

    def __init__(
        self,
        documents_directory: str | Path = "data/documents",
    ) -> None:
        self.documents_directory = Path(
            documents_directory
        )

    def route(
        self,
        fault: str,
    ) -> DocumentRoutingResult:
        """
        Retorna os documentos associados à falha.
        """

        normalized_fault = (
            str(fault)
            .strip()
            .lower()
        )

        definitions = self._find_documents(
            normalized_fault
        )

        if not definitions:
            return DocumentRoutingResult(
                fault=normalized_fault,
                has_documentation=False,
                documents=(),
                message=(
                    "Não existe documentação técnica "
                    f"cadastrada para a falha "
                    f"'{normalized_fault}'. "
                    "Recomenda-se registrar um novo "
                    "documento técnico para esse defeito."
                ),
            )

        routed_documents = tuple(
            self._build_routed_document(
                definition
            )
            for definition in definitions
        )

        existing_documents = tuple(
            document
            for document in routed_documents
            if document.exists
        )

        if not existing_documents:
            return DocumentRoutingResult(
                fault=normalized_fault,
                has_documentation=False,
                documents=routed_documents,
                message=(
                    "A falha possui documentos cadastrados, "
                    "mas os arquivos não foram encontrados "
                    "na pasta data/documents."
                ),
            )

        return DocumentRoutingResult(
            fault=normalized_fault,
            has_documentation=True,
            documents=existing_documents,
            message=(
                f"Foram encontrados "
                f"{len(existing_documents)} documento(s) "
                f"para a falha '{normalized_fault}'."
            ),
        )

    def supported_faults(
        self,
    ) -> list[str]:
        """
        Retorna todas as falhas que possuem
        documentação cadastrada.
        """

        faults = {
            fault
            for definition in DOCUMENT_CATALOG
            for fault in definition.supported_faults
        }

        return sorted(faults)

    def unsupported_faults(
        self,
        known_faults: list[str],
    ) -> list[str]:
        """
        Recebe todas as falhas conhecidas no dataset
        e retorna aquelas que não possuem documentos.
        """

        supported = set(
            self.supported_faults()
        )

        return sorted(
            {
                str(fault).strip().lower()
                for fault in known_faults
            }
            - supported
        )

    @staticmethod
    def _find_documents(
        fault: str,
    ) -> tuple[DocumentDefinition, ...]:
        """
        Localiza os documentos compatíveis
        com uma falha.
        """

        return tuple(
            definition
            for definition in DOCUMENT_CATALOG
            if fault in definition.supported_faults
        )

    def _build_routed_document(
        self,
        definition: DocumentDefinition,
    ) -> RoutedDocument:
        """
        Converte a definição do catálogo
        em um documento roteado.
        """

        path = definition.get_path(
            self.documents_directory
        )

        return RoutedDocument(
            document_id=definition.document_id,
            title=definition.title,
            path=path,
            description=definition.description,
            exists=path.exists(),
        )