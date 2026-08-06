from __future__ import annotations

import pandas as pd


class EDAAnalyzer:
    """
    Responsável pela análise exploratória do dataset industrial.

    EDA = análise exploratória dos dados.
    Este módulo deve receber o DataFrame já processado
    pelo DataPreprocessor.
    """

    REQUIRED_COLUMNS = {
        "created_at",
        "fault_original",
        "fault_normalized",
        "fault_category",
        "rpm",
        "temperature_c",
    }

    def dataset_overview(
        self,
        df: pd.DataFrame,
    ) -> dict:
        """
        Retorna uma visão geral do dataset processado.
        """

        self._validate_processed_dataframe(df)

        return {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "duplicates": int(df.duplicated().sum()),
            "null_values": int(df.isnull().sum().sum()),
            "start_date": df["created_at"].min(),
            "end_date": df["created_at"].max(),
            "normalized_labels": int(
                df["fault_normalized"].nunique()
            ),
            "original_labels": int(
                df["fault_original"].nunique()
            ),
        }

    def fault_distribution(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna a distribuição das categorias normalizadas.

        Exemplo:
        rolamento_outer_2 e rolamento_outer_carga
        aparecem agrupados como rolamento_outer.
        """

        self._validate_processed_dataframe(df)

        distribution = (
            df.groupby(
                [
                    "fault_normalized",
                    "fault_category",
                ],
                dropna=False,
            )
            .size()
            .reset_index(name="count")
            .sort_values(
                by="count",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        distribution["percentage"] = (
            distribution["count"].astype(float)
            / float(len(df))
            * 100
        ).round(2)

        return distribution[
            [
                "fault_normalized",
                "fault_category",
                "count",
                "percentage",
            ]
        ]

    def real_fault_distribution(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna somente as falhas reais normalizadas.
        """

        self._validate_processed_dataframe(df)

        faults_df = df[
            df["fault_category"] == "falha"
        ].copy()

        if faults_df.empty:
            return pd.DataFrame(
                columns=[
                    "fault_normalized",
                    "count",
                    "percentage",
                ]
            )

        distribution = (
            faults_df["fault_normalized"]
            .value_counts()
            .rename_axis("fault_normalized")
            .reset_index(name="count")
        )

        distribution["percentage"] = (
            distribution["count"].astype(float)
            / float(len(faults_df))
            * 100
        ).round(2)

        return distribution

    def operational_state_distribution(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna somente os estados operacionais.
        """

        self._validate_processed_dataframe(df)

        operational_df = df[
            df["fault_category"]
            == "estado_operacional"
        ].copy()

        if operational_df.empty:
            return pd.DataFrame(
                columns=[
                    "fault_normalized",
                    "count",
                    "percentage",
                ]
            )

        distribution = (
            operational_df["fault_normalized"]
            .value_counts()
            .rename_axis("fault_normalized")
            .reset_index(name="count")
        )

        distribution["percentage"] = (
            distribution["count"].astype(float)
            / float(len(operational_df))
            * 100
        ).round(2)

        return distribution

    def original_to_normalized_report(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Mostra como os rótulos originais foram normalizados.

        Isso ajuda a explicar a limpeza realizada.
        """

        self._validate_processed_dataframe(df)

        report = (
            df.groupby(
                [
                    "fault_original",
                    "fault_normalized",
                    "fault_category",
                ],
                dropna=False,
            )
            .size()
            .reset_index(name="count")
            .sort_values(
                by=[
                    "fault_normalized",
                    "count",
                ],
                ascending=[
                    True,
                    False,
                ],
            )
            .reset_index(drop=True)
        )

        return report

    def category_summary(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna o total por categoria geral.

        Categorias:
        - falha;
        - estado_operacional;
        - nao_mapeado.
        """

        self._validate_processed_dataframe(df)

        summary = (
            df["fault_category"]
            .value_counts()
            .rename_axis("category")
            .reset_index(name="count")
        )

        summary["percentage"] = (
            summary["count"].astype(float)
            / float(len(df))
            * 100
        ).round(2)

        return summary

    def numeric_statistics(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna estatísticas das colunas numéricas.

        Inclui:
        - média;
        - desvio padrão;
        - mínimo;
        - máximo;
        - quartis.
        """

        numeric_df = df.select_dtypes(
            include=["number"]
        )

        if numeric_df.empty:
            return pd.DataFrame()

        return numeric_df.describe().transpose()

    def null_report(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna quantidade e percentual
        de valores nulos por coluna.
        """

        if df.empty:
            return pd.DataFrame(
                columns=[
                    "column",
                    "null_count",
                    "null_percentage",
                ]
            )

        null_count = df.isnull().sum()

        report = pd.DataFrame(
            {
                "column": (
                    null_count.index.astype(str)
                ),
                "null_count": (
                    null_count
                    .astype(int)
                    .to_numpy()
                ),
                "null_percentage": (
                    null_count.astype(float)
                    / float(len(df))
                    * 100
                )
                .round(2)
                .to_numpy(),
            }
        )

        return report.sort_values(
            by="null_count",
            ascending=False,
        ).reset_index(drop=True)

    def unique_values_report(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna a quantidade de valores únicos
        em cada coluna.
        """

        report = pd.DataFrame(
            {
                "column": df.columns.astype(str),
                "unique_values": [
                    int(
                        df[column].nunique(
                            dropna=False
                        )
                    )
                    for column in df.columns
                ],
            }
        )

        return report.sort_values(
            by="unique_values",
            ascending=True,
        ).reset_index(drop=True)

    def constant_columns(
        self,
        df: pd.DataFrame,
    ) -> list[str]:
        """
        Identifica colunas constantes.

        Coluna constante = possui apenas um valor.
        """

        return [
            str(column)
            for column in df.columns
            if df[column].nunique(
                dropna=False
            ) <= 1
        ]

    def correlation_matrix(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calcula a correlação entre
        as colunas numéricas.

        Correlação = relação estatística
        entre duas variáveis.
        """

        numeric_df = df.select_dtypes(
            include=["number"]
        )

        if numeric_df.empty:
            return pd.DataFrame()

        return numeric_df.corr()

    def rpm_statistics(
        self,
        df: pd.DataFrame,
    ) -> dict:
        """
        Retorna informações sobre RPM.
        """

        self._validate_processed_dataframe(df)

        rpm_series = pd.to_numeric(
            df["rpm"],
            errors="coerce",
        )

        valid_rpm = rpm_series.dropna()

        if valid_rpm.empty:
            return {
                "minimum": None,
                "maximum": None,
                "mean": None,
                "median": None,
                "unique_values": 0,
                "zero_rpm_records": 0,
            }

        return {
            "minimum": float(
                valid_rpm.min()
            ),
            "maximum": float(
                valid_rpm.max()
            ),
            "mean": float(
                valid_rpm.mean()
            ),
            "median": float(
                valid_rpm.median()
            ),
            "unique_values": int(
                valid_rpm.nunique()
            ),
            "zero_rpm_records": int(
                (valid_rpm == 0).sum()
            ),
        }

    def temperature_statistics(
        self,
        df: pd.DataFrame,
    ) -> dict:
        """
        Retorna informações sobre temperatura.
        """

        self._validate_processed_dataframe(df)

        temperature_series = pd.to_numeric(
            df["temperature_c"],
            errors="coerce",
        )

        valid_temperature = (
            temperature_series.dropna()
        )

        if valid_temperature.empty:
            return {
                "minimum_c": None,
                "maximum_c": None,
                "mean_c": None,
                "median_c": None,
            }

        return {
            "minimum_c": float(
                valid_temperature.min()
            ),
            "maximum_c": float(
                valid_temperature.max()
            ),
            "mean_c": float(
                valid_temperature.mean()
            ),
            "median_c": float(
                valid_temperature.median()
            ),
        }

    def fault_count(
        self,
        df: pd.DataFrame,
    ) -> int:
        """
        Retorna a quantidade de falhas
        normalizadas diferentes.
        """

        self._validate_processed_dataframe(df)

        return int(
            df.loc[
                df["fault_category"] == "falha",
                "fault_normalized",
            ].nunique()
        )

    def operational_state_count(
        self,
        df: pd.DataFrame,
    ) -> int:
        """
        Retorna a quantidade de estados
        operacionais diferentes.
        """

        self._validate_processed_dataframe(df)

        return int(
            df.loc[
                df["fault_category"]
                == "estado_operacional",
                "fault_normalized",
            ].nunique()
        )

    def unmapped_count(
        self,
        df: pd.DataFrame,
    ) -> int:
        """
        Retorna a quantidade de registros
        que não foram mapeados.
        """

        self._validate_processed_dataframe(df)

        return int(
            (
                df["fault_category"]
                == "nao_mapeado"
            ).sum()
        )

    def _validate_processed_dataframe(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Confirma que o DataFrame já passou
        pelo DataPreprocessor.
        """

        missing_columns = (
            self.REQUIRED_COLUMNS
            - set(df.columns)
        )

        if missing_columns:
            missing_text = ", ".join(
                sorted(missing_columns)
            )

            raise ValueError(
                "O DataFrame ainda não possui "
                "as colunas processadas necessárias: "
                f"{missing_text}"
            )