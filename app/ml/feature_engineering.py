from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FeatureSet:
    """
    Resultado da preparação das features.

    Features = atributos numéricos usados
    para comparar eventos industriais.
    """

    values: pd.DataFrame
    metadata: pd.DataFrame
    feature_names: list[str]


class FeatureEngineer:
    """
    Seleciona e prepara as variáveis usadas
    pela busca por similaridade.
    """

    METADATA_COLUMNS = [
        "id",
        "created_at",
        "fault_original",
        "fault_normalized",
        "fault_category",
    ]

    FEATURE_COLUMNS = [
        "temperature_c",
        "rpm",
        "z_rms_velocity_mm_s",
        "x_rms_velocity_mm_s",
        "z_peak_acceleration_g",
        "x_peak_acceleration_g",
        "z_peak_vel_comp_freq_hz",
        "x_peak_vel_comp_freq_hz",
        "z_rms_acceleration_g",
        "x_rms_acceleration_g",
        "z_kurtosis",
        "x_kurtosis",
        "z_crest_factor",
        "x_crest_factor",
        "z_high_freq_rms_accel_g",
        "x_high_freq_rms_accel_g",
    ]

    def build(
        self,
        df: pd.DataFrame,
        include_operational_states: bool = True,
    ) -> FeatureSet:
        """
        Cria o conjunto de atributos usados
        pela Similarity Engine.

        include_operational_states:
        - True: inclui falhas e estados normais;
        - False: inclui somente falhas reais.
        """

        self._validate_processed_dataframe(df)

        working_df = df.copy()

        if not include_operational_states:
            working_df = working_df[
                working_df["fault_category"] == "falha"
            ].copy()

        self._validate_feature_columns(working_df)

        feature_values = (
            working_df[self.FEATURE_COLUMNS]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .copy()
        )

        metadata = (
            working_df[self.METADATA_COLUMNS]
            .copy()
        )

        valid_rows = ~feature_values.isnull().any(axis=1)

        feature_values = (
            feature_values.loc[valid_rows]
            .reset_index(drop=True)
        )

        metadata = (
            metadata.loc[valid_rows]
            .reset_index(drop=True)
        )

        return FeatureSet(
            values=feature_values,
            metadata=metadata,
            feature_names=list(self.FEATURE_COLUMNS),
        )

    def feature_summary(
        self,
        feature_set: FeatureSet,
    ) -> pd.DataFrame:
        """
        Retorna um resumo estatístico
        das features selecionadas.
        """

        if feature_set.values.empty:
            return pd.DataFrame()

        summary = (
            feature_set.values
            .describe()
            .transpose()
            .reset_index()
            .rename(
                columns={
                    "index": "feature",
                }
            )
        )

        return summary

    def variance_report(
        self,
        feature_set: FeatureSet,
    ) -> pd.DataFrame:
        """
        Retorna a variância de cada feature.

        Variância = quanto os valores mudam.
        Features com variância zero não ajudam
        a diferenciar eventos.
        """

        if feature_set.values.empty:
            return pd.DataFrame(
                columns=[
                    "feature",
                    "variance",
                ]
            )

        variance = (
            feature_set.values
            .var()
            .sort_values(
                ascending=False
            )
        )

        return pd.DataFrame(
            {
                "feature": variance.index.astype(str),
                "variance": variance.to_numpy(
                    dtype=float
                ),
            }
        ).reset_index(drop=True)

    def zero_variance_features(
        self,
        feature_set: FeatureSet,
    ) -> list[str]:
        """
        Identifica features sem variação.
        """

        if feature_set.values.empty:
            return []

        variance = feature_set.values.var()

        return [
            str(feature)
            for feature in variance.index
            if float(variance.loc[feature]) == 0.0
        ]

    def correlation_report(
        self,
        feature_set: FeatureSet,
        threshold: float = 0.95,
    ) -> pd.DataFrame:
        """
        Identifica pares de features
        altamente correlacionadas.

        Correlação alta = duas variáveis
        carregam informações muito parecidas.
        """

        if not 0 <= threshold <= 1:
            raise ValueError(
                "O threshold deve estar entre 0 e 1."
            )

        if feature_set.values.empty:
            return pd.DataFrame(
                columns=[
                    "feature_a",
                    "feature_b",
                    "correlation",
                ]
            )

        correlation_matrix = (
            feature_set.values
            .corr()
            .abs()
        )

        correlation_values = (
            correlation_matrix.to_numpy(
                dtype=float
            )
        )

        columns = (
            correlation_matrix
            .columns
            .astype(str)
            .tolist()
        )

        pairs: list[dict[str, str | float]] = []

        for row_index in range(len(columns)):
            for column_index in range(
                row_index + 1,
                len(columns),
            ):
                correlation = float(
                    correlation_values[
                        row_index,
                        column_index,
                    ]
                )

                if correlation >= threshold:
                    pairs.append(
                        {
                            "feature_a": columns[row_index],
                            "feature_b": columns[column_index],
                            "correlation": round(
                                correlation,
                                4,
                            ),
                        }
                    )

        if not pairs:
            return pd.DataFrame(
                columns=[
                    "feature_a",
                    "feature_b",
                    "correlation",
                ]
            )

        return (
            pd.DataFrame(pairs)
            .sort_values(
                by="correlation",
                ascending=False,
            )
            .reset_index(drop=True)
        )

    def build_single_event(
        self,
        event_data: dict,
    ) -> pd.DataFrame:
        """
        Prepara um único evento novo
        para consulta de similaridade.

        A ordem das colunas deve ser
        exatamente igual à usada no histórico.
        """

        missing_features = [
            feature
            for feature in self.FEATURE_COLUMNS
            if feature not in event_data
        ]

        if missing_features:
            missing_text = ", ".join(
                missing_features
            )

            raise ValueError(
                "O evento não possui todas as features "
                f"necessárias: {missing_text}"
            )

        event_df = pd.DataFrame(
            [
                {
                    feature: event_data[feature]
                    for feature in self.FEATURE_COLUMNS
                }
            ]
        )

        event_df = event_df.apply(
            pd.to_numeric,
            errors="coerce",
        )

        null_features = (
            event_df.columns[
                event_df.isnull().any()
            ]
            .astype(str)
            .tolist()
        )

        if null_features:
            null_text = ", ".join(
                null_features
            )

            raise ValueError(
                "O evento possui valores inválidos "
                f"nas features: {null_text}"
            )

        return event_df

    def _validate_processed_dataframe(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Confirma que o DataFrame passou
        pelo DataPreprocessor.
        """

        required_columns = {
            "fault_original",
            "fault_normalized",
            "fault_category",
        }

        missing_columns = (
            required_columns
            - set(df.columns)
        )

        if missing_columns:
            missing_text = ", ".join(
                sorted(missing_columns)
            )

            raise ValueError(
                "O DataFrame ainda não foi "
                "pré-processado. Colunas ausentes: "
                f"{missing_text}"
            )

    def _validate_feature_columns(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Valida as colunas de sensores.
        """

        missing_columns = (
            set(self.FEATURE_COLUMNS)
            - set(df.columns)
        )

        if missing_columns:
            missing_text = ", ".join(
                sorted(missing_columns)
            )

            raise ValueError(
                "Features obrigatórias ausentes: "
                f"{missing_text}"
            )