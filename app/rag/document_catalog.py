from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DocumentDefinition:
    """
    Representa um documento técnico conhecido pelo sistema.
    """

    document_id: str
    title: str
    filename: str
    supported_faults: tuple[str, ...]
    description: str

    def get_path(
        self,
        documents_directory: Path,
    ) -> Path:
        """
        Retorna o caminho completo do documento.
        """

        return documents_directory / self.filename


DOCUMENT_CATALOG: tuple[DocumentDefinition, ...] = (
    DocumentDefinition(
        document_id="rolamentos",
        title=(
            "Procedimento para Diagnóstico e "
            "Correção de Problemas em Rolamentos"
        ),
        filename="rolamentos.txt",
        supported_faults=(
            "rolamento_inner",
            "rolamento_outer",
            "rolamento_ball",
            "rolamento_combination",
        ),
        description=(
            "Diagnóstico, inspeção e correção de "
            "falhas em rolamentos, pistas, elementos "
            "rolantes, gaiola e lubrificação."
        ),
    ),
    DocumentDefinition(
        document_id="desalinhamento",
        title=(
            "Procedimento para Correção de "
            "Desalinhamento em Motor Elétrico"
        ),
        filename="desalinhamento.pdf",
        supported_faults=(
            "desalinhamento",
        ),
        description=(
            "Procedimento de diagnóstico e correção "
            "de desalinhamento paralelo, angular "
            "e combinado."
        ),
    ),
    DocumentDefinition(
        document_id="desbalanceamento",
        title=(
            "Procedimento para Correção de "
            "Desbalanceamento em Máquinas Rotativas"
        ),
        filename="desbalanceamento.pdf",
        supported_faults=(
            "desbalanceamento",
            "ventoinha",
        ),
        description=(
            "Análise, correção e validação de "
            "desbalanceamento em rotores, motores, "
            "ventiladores, polias e máquinas rotativas."
        ),
    ),
    DocumentDefinition(
        document_id="correias",
        title=(
            "Procedimento para Diagnóstico e Correção "
            "de Problemas em Sistemas de Transmissão "
            "por Correias"
        ),
        filename="correias.pdf",
        supported_faults=(
            "correia",
        ),
        description=(
            "Diagnóstico de tensão inadequada, desgaste, "
            "desalinhamento, escorregamento e falhas "
            "em sistemas de transmissão por correias."
        ),
    ),
    DocumentDefinition(
        document_id="polias",
        title=(
            "Procedimento para Diagnóstico e "
            "Correção de Problemas em Polias"
        ),
        filename="polias.pdf",
        supported_faults=(
            "polia",
            "eccentric_rotor",
        ),
        description=(
            "Diagnóstico de excentricidade, "
            "desbalanceamento, desalinhamento, "
            "desgaste e folgas em polias."
        ),
    ),
    DocumentDefinition(
        document_id="rotor_inclinado",
        title=(
            "Procedimento para Diagnóstico e "
            "Correção de Rotor Inclinado"
        ),
        filename="rotor_inclinado.pdf",
        supported_faults=(
            "cocked_rotor",
        ),
        description=(
            "Diagnóstico, inspeção e correção da "
            "condição de rotor inclinado."
        ),
    ),
)