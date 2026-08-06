from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from app.rag.document_router import RoutedDocument


@dataclass(frozen=True)
class LoadedPage:
    """
    Representa uma parte textual extraída de um documento.
    """

    document_id: str
    document_title: str
    source_path: Path
    page_number: int
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    """
    Representa um documento técnico carregado.
    """

    document_id: str
    title: str
    source_path: Path
    pages: tuple[LoadedPage, ...]
    total_pages: int
    total_characters: int


class DocumentLoader:
    """
    Carrega documentos técnicos e extrai texto.

    Formatos suportados:
    - PDF com texto pesquisável;
    - TXT.
    """

    SUPPORTED_EXTENSIONS = {
        ".pdf",
        ".txt",
    }

    def load(
        self,
        document: RoutedDocument,
    ) -> LoadedDocument:
        """
        Carrega um documento de acordo com sua extensão.
        """

        self._validate_document(document)

        extension = (
            document.path
            .suffix
            .lower()
        )

        if extension == ".pdf":
            return self._load_pdf(document)

        if extension == ".txt":
            return self._load_txt(document)

        raise ValueError(
            f"Formato não suportado: {extension}"
        )

    def load_many(
        self,
        documents: tuple[RoutedDocument, ...],
    ) -> tuple[LoadedDocument, ...]:
        """
        Carrega vários documentos.
        """

        return tuple(
            self.load(document)
            for document in documents
        )

    def _load_pdf(
        self,
        document: RoutedDocument,
    ) -> LoadedDocument:
        """
        Extrai texto página por página de um PDF.
        """

        reader = PdfReader(
            str(document.path)
        )

        loaded_pages: list[LoadedPage] = []

        for page_index, page in enumerate(
            reader.pages,
            start=1,
        ):
            extracted_text = (
                page.extract_text() or ""
            )

            cleaned_text = self._clean_text(
                extracted_text
            )

            if not cleaned_text:
                continue

            loaded_pages.append(
                LoadedPage(
                    document_id=document.document_id,
                    document_title=document.title,
                    source_path=document.path,
                    page_number=page_index,
                    text=cleaned_text,
                )
            )

        pages = tuple(
            loaded_pages
        )

        total_characters = sum(
            len(page.text)
            for page in pages
        )

        return LoadedDocument(
            document_id=document.document_id,
            title=document.title,
            source_path=document.path,
            pages=pages,
            total_pages=len(reader.pages),
            total_characters=total_characters,
        )

    def _load_txt(
        self,
        document: RoutedDocument,
    ) -> LoadedDocument:
        """
        Carrega um arquivo TXT.
        """

        try:
            raw_text = document.path.read_text(
                encoding="utf-8"
            )
        except UnicodeDecodeError:
            raw_text = document.path.read_text(
                encoding="latin-1"
            )

        cleaned_text = self._clean_text(
            raw_text
        )

        if cleaned_text:
            pages = (
                LoadedPage(
                    document_id=document.document_id,
                    document_title=document.title,
                    source_path=document.path,
                    page_number=1,
                    text=cleaned_text,
                ),
            )
        else:
            pages = ()

        return LoadedDocument(
            document_id=document.document_id,
            title=document.title,
            source_path=document.path,
            pages=pages,
            total_pages=1,
            total_characters=len(cleaned_text),
        )

    @staticmethod
    def _clean_text(
        text: str,
    ) -> str:
        """
        Limpa espaços e linhas excessivas.
        """

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        return "\n".join(
            lines
        )

    def _validate_document(
        self,
        document: RoutedDocument,
    ) -> None:
        """
        Valida se o documento pode ser carregado.
        """

        if not document.exists:
            raise FileNotFoundError(
                "O documento informado não existe: "
                f"{document.path}"
            )

        suffix = (
            document.path
            .suffix
            .lower()
        )

        if suffix not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                "Formato de documento não suportado: "
                f"{suffix}"
            )