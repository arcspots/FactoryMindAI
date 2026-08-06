from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.ml.eda import EDAAnalyzer
from app.ml.preprocessing import DataPreprocessor


class AnalyticsService:
    """
    Carrega e prepara os dados históricos
    utilizados pelo dashboard analítico.

    Analytics Service = transforma os resultados
    da EDA em estruturas prontas para API e gráficos.
    """

    def __init__(
        self,
        dataset_path: str | Path = "data/raw/banner.csv",
    ) -> None:
        self.dataset_path = Path(dataset_path)

        self.preprocessor = DataPreprocessor()
        self.eda = EDAAnalyzer()

        self.raw_dataframe: pd.DataFrame | None = None
        self.processed_dataframe: pd.DataFrame | None = None

        self._load_and_process()

    def _load_and_process(
        self,
    ) -> None:
        """
        Carrega o CSV e executa
        o pré-processamento uma única vez.
        """

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                "O dataset não foi encontrado: "
                f"{self.dataset_path}"
            )

        self.raw_dataframe = pd.read_csv(
            self.dataset_path
        )

        self.processed_dataframe = (
            self.preprocessor.preprocess(
                self.raw_dataframe
            )
        )

    def overview(
        self,
    ) -> dict[str, Any]:
        """
        Retorna os principais indicadores
        do dataset industrial.
        """

        dataframe = self._get_dataframe()

        dataset_overview = (
            self.eda.dataset_overview(
                dataframe
            )
        )

        preprocessing_summary = (
            self.preprocessor.summary(
                dataframe
            )
        )

        rpm_statistics = (
            self.eda.rpm_statistics(
                dataframe
            )
        )

        temperature_statistics = (
            self.eda.temperature_statistics(
                dataframe
            )
        )

        return {
            "total_records": dataset_overview[
                "rows"
            ],
            "total_columns": dataset_overview[
                "columns"
            ],
            "duplicates": dataset_overview[
                "duplicates"
            ],
            "null_values": dataset_overview[
                "null_values"
            ],
            "start_date": self._serialize_datetime(
                dataset_overview[
                    "start_date"
                ]
            ),
            "end_date": self._serialize_datetime(
                dataset_overview[
                    "end_date"
                ]
            ),
            "original_labels": dataset_overview[
                "original_labels"
            ],
            "normalized_labels": dataset_overview[
                "normalized_labels"
            ],
            "fault_records": (
                preprocessing_summary.get(
                    "faults",
                    0,
                )
            ),
            "operational_records": (
                preprocessing_summary.get(
                    "operational_states",
                    0,
                )
            ),
            "unmapped_records": (
                preprocessing_summary.get(
                    "unmapped",
                    0,
                )
            ),
            "fault_types": self.eda.fault_count(
                dataframe
            ),
            "operational_state_types": (
                self.eda.operational_state_count(
                    dataframe
                )
            ),
            "rpm": rpm_statistics,
            "temperature": (
                temperature_statistics
            ),
        }

    def category_distribution(
        self,
    ) -> list[dict[str, Any]]:
        """
        Retorna falhas, estados operacionais
        e registros não mapeados.
        """

        dataframe = self._get_dataframe()

        distribution = (
            self.eda.category_summary(
                dataframe
            )
        )

        return self._records(
            distribution
        )

    def fault_distribution(
        self,
    ) -> list[dict[str, Any]]:
        """
        Retorna somente a distribuição
        das falhas reais.
        """

        dataframe = self._get_dataframe()

        distribution = (
            self.eda.real_fault_distribution(
                dataframe
            )
        )

        return self._records(
            distribution
        )

    def operational_distribution(
        self,
    ) -> list[dict[str, Any]]:
        """
        Retorna a distribuição dos
        estados operacionais.
        """

        dataframe = self._get_dataframe()

        distribution = (
            self.eda.operational_state_distribution(
                dataframe
            )
        )

        return self._records(
            distribution
        )

    def events_over_time(
        self,
        frequency: str = "D",
    ) -> list[dict[str, Any]]:
        """
        Agrupa os eventos ao longo do tempo.

        D = diário
        h = horário
        W = semanal
        ME = mensal
        """

        dataframe = self._get_dataframe()

        valid_frequencies = {
            "h",
            "D",
            "W",
            "ME",
        }

        if frequency not in valid_frequencies:
            raise ValueError(
                "Frequência inválida. "
                "Utilize 'h', 'D', 'W' ou 'ME'."
            )

        timeline_dataframe = dataframe[
            dataframe["created_at"].notna()
        ].copy()

        timeline_dataframe["period"] = (
            timeline_dataframe[
                "created_at"
            ]
            .dt.tz_convert(None)
            .dt.to_period(frequency)
            .dt.start_time
        )

        grouped = (
            timeline_dataframe
            .groupby(
                [
                    "period",
                    "fault_category",
                ],
                dropna=False,
            )
            .size()
            .reset_index(
                name="count"
            )
            .sort_values(
                by="period"
            )
        )

        grouped["period"] = (
            grouped["period"]
            .astype(str)
        )

        return self._records(
            grouped
        )

    def average_metrics_by_fault(
        self,
    ) -> list[dict[str, Any]]:
        """
        Calcula RPM e temperatura médios
        para cada condição normalizada.
        """

        dataframe = self._get_dataframe()

        grouped = (
            dataframe
            .groupby(
                [
                    "fault_normalized",
                    "fault_category",
                ],
                dropna=False,
            )
            .agg(
                records=(
                    "id",
                    "count",
                ),
                average_rpm=(
                    "rpm",
                    "mean",
                ),
                average_temperature_c=(
                    "temperature_c",
                    "mean",
                ),
            )
            .reset_index()
            .sort_values(
                by="records",
                ascending=False,
            )
        )

        grouped[
            "average_rpm"
        ] = (
            grouped[
                "average_rpm"
            ]
            .round(2)
        )

        grouped[
            "average_temperature_c"
        ] = (
            grouped[
                "average_temperature_c"
            ]
            .round(2)
        )

        return self._records(
            grouped
        )

    def recent_events(
        self,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """
        Retorna os eventos mais recentes
        para exibição no dashboard.
        """

        if limit <= 0:
            raise ValueError(
                "limit deve ser maior que zero."
            )

        if limit > 500:
            raise ValueError(
                "limit não pode ser maior que 500."
            )

        dataframe = self._get_dataframe()

        columns = [
            "id",
            "created_at",
            "fault_original",
            "fault_normalized",
            "fault_category",
            "rpm",
            "temperature_c",
        ]

        recent_dataframe = (
            dataframe[
                columns
            ]
            .sort_values(
                by="created_at",
                ascending=False,
            )
            .head(limit)
            .copy()
        )

        recent_dataframe[
            "created_at"
        ] = (
            recent_dataframe[
                "created_at"
            ]
            .astype(str)
        )

        return self._records(
            recent_dataframe
        )

    def complete_dashboard(
        self,
    ) -> dict[str, Any]:
        """
        Retorna todos os dados necessários
        para a página analítica.
        """

        return {
            "overview": self.overview(),
            "category_distribution": (
                self.category_distribution()
            ),
            "fault_distribution": (
                self.fault_distribution()
            ),
            "operational_distribution": (
                self.operational_distribution()
            ),
            "events_over_time": (
                self.events_over_time(
                    frequency="D"
                )
            ),
            "metrics_by_fault": (
                self.average_metrics_by_fault()
            ),
            "recent_events": (
                self.recent_events(
                    limit=20
                )
            ),
        }

    def _get_dataframe(
        self,
    ) -> pd.DataFrame:
        """
        Retorna o DataFrame processado
        ou interrompe a execução.
        """

        if self.processed_dataframe is None:
            raise RuntimeError(
                "O dataset ainda não foi processado."
            )

        return self.processed_dataframe

    @staticmethod
    def _serialize_datetime(
        value: Any,
    ) -> str | None:
        """
        Converte datas do Pandas em texto.
        """

        if value is None:
            return None

        if pd.isna(value):
            return None

        return str(value)

    @staticmethod
    def _records(
        dataframe: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        """
        Converte um DataFrame para uma lista
        compatível com respostas JSON.

        Também garante que todas as chaves
        dos dicionários sejam strings.
        """

        if dataframe.empty:
            return []

        safe_dataframe = dataframe.copy()

        safe_dataframe = safe_dataframe.where(
            pd.notna(
                safe_dataframe
            ),
            None,
        )

        raw_records = safe_dataframe.to_dict(
            orient="records"
        )

        return [
            {
                str(key): value
                for key, value in record.items()
            }
            for record in raw_records
        ]