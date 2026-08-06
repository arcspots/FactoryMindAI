from __future__ import annotations

import re
import unicodedata

import pandas as pd


class DataPreprocessor:
    """
    Responsável pela preparação e normalização do dataset industrial.

    Preprocessing = preparação dos dados antes da análise,
    busca por similaridade e uso pelos demais módulos.
    """

    REQUIRED_COLUMNS = {
        "id",
        "created_at",
        "fault",
        "rpm",
        "temperature_c",
    }

    NORMAL_STATES = {
        "normal",
        "baseline",
        "teste",
        "acelerando",
        "motor_desligado",
    }

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executa o pipeline completo de pré-processamento.
        """

        self._validate_required_columns(df)

        processed_df = df.copy()

        processed_df = self._normalize_column_names(processed_df)
        processed_df = self._convert_created_at(processed_df)
        processed_df = self._convert_numeric_columns(processed_df)
        processed_df = self._clean_fault_text(processed_df)
        processed_df = self._remove_duplicates(processed_df)
        processed_df = self._normalize_fault_labels(processed_df)
        processed_df = self._create_fault_category(processed_df)

        return processed_df.reset_index(drop=True)

    def _normalize_column_names(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Padroniza os nomes das colunas.
        """

        df = df.copy()

        df.columns = (
            df.columns
            .astype(str)
            .str.strip()
            .str.lower()
        )

        return df

    def _convert_created_at(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Converte created_at para datetime.
        """

        df = df.copy()

        df["created_at"] = pd.to_datetime(
            df["created_at"],
            errors="coerce",
            utc=True,
        )

        return df

    def _convert_numeric_columns(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Converte todas as colunas de sensores para valores numéricos.
        """

        df = df.copy()

        ignored_columns = {
            "created_at",
            "fault",
        }

        numeric_columns = [
            column
            for column in df.columns
            if column not in ignored_columns
        ]

        for column in numeric_columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        return df

    def _clean_fault_text(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Limpa o texto original da coluna fault.
        """

        df = df.copy()

        df["fault"] = (
            df["fault"]
            .fillna("sem_identificacao")
            .astype(str)
            .str.strip()
            .str.lower()
            .apply(self._remove_accents)
            .str.replace(" ", "_", regex=False)
            .str.replace("-", "_", regex=False)
            .str.replace(r"_+", "_", regex=True)
            .str.strip("_")
        )

        return df

    def _remove_duplicates(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Remove registros totalmente duplicados.
        """

        return df.drop_duplicates().copy()

    def _normalize_fault_labels(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Cria fault_normalized com categorias padronizadas.

        Label normalization = unificar nomes equivalentes.
        """

        df = df.copy()

        df["fault_original"] = df["fault"]

        df["fault_normalized"] = df["fault"].apply(
            self.normalize_fault_label
        )

        return df

    def normalize_fault_label(
        self,
        fault: str,
    ) -> str:
        """
        Converte diferentes variações de fault
        para uma categoria principal.
        """

        normalized = self._sanitize_label(fault)

        # Estados operacionais

        if "motor_desligado" in normalized:
            return "motor_desligado"

        if "mortor_desligado" in normalized:
            return "motor_desligado"

        if "baseline" in normalized:
            return "baseline"

        if "acelerando" in normalized:
            return "acelerando"

        if "teste" in normalized or normalized == "new_tes":
            return "teste"

        if (
            "normal" in normalized
            or "normla" in normalized
        ):
            return "normal"

        # Falhas de rolamento

        if (
            "rolamento_combination" in normalized
            or "rolamento_comb" in normalized
        ):
            return "rolamento_combination"

        if "rolamento_inner" in normalized:
            return "rolamento_inner"

        if "rolamento_outer" in normalized:
            return "rolamento_outer"

        if "rolamento_ball" in normalized:
            return "rolamento_ball"

        # Rotor inclinado

        if (
            "cocked_rotor" in normalized
            or "cocked" in normalized
            or "cockecocked" in normalized
        ):
            return "cocked_rotor"

        # Rotor excêntrico

        if (
            "eccentric_rotor" in normalized
            or "eccentric" in normalized
        ):
            return "eccentric_rotor"

        # Desalinhamento

        if "desalinhado" in normalized:
            return "desalinhamento"

        # Desbalanceamento e erros de digitação

        desbalanceamento_patterns = {
            "desbalanceado",
            "desbalanceamento",
            "desabalanceado",
            "desabanceado",
            "desbanlanceado",
            "ddesbalanceado",
            "dedesbalanceado",
        }

        if any(
            pattern in normalized
            for pattern in desbalanceamento_patterns
        ):
            return "desbalanceamento"

        # Outros problemas

        if "correia" in normalized:
            return "correia"

        if "polia" in normalized:
            return "polia"

        if "ventoinha" in normalized:
            return "ventoinha"

        if "falta_fase" in normalized:
            return "falta_fase"

        return "nao_mapeado"

    def _create_fault_category(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Cria a coluna fault_category.

        fault_category:
        - estado_operacional;
        - falha;
        - nao_mapeado.
        """

        df = df.copy()

        def classify(label: str) -> str:
            if label in self.NORMAL_STATES:
                return "estado_operacional"

            if label == "nao_mapeado":
                return "nao_mapeado"

            return "falha"

        df["fault_category"] = (
            df["fault_normalized"]
            .apply(classify)
        )

        return df

    def get_faults(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna apenas falhas reais.
        """

        self._validate_processed_columns(df)

        return df[
            df["fault_category"] == "falha"
        ].copy()

    def get_normal_states(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna apenas estados operacionais.
        """

        self._validate_processed_columns(df)

        return df[
            df["fault_category"]
            == "estado_operacional"
        ].copy()

    def get_unmapped_labels(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna rótulos ainda não reconhecidos.

        Isso ajuda a descobrir novas variações
        ou erros de digitação.
        """

        self._validate_processed_columns(df)

        unmapped_df = df[
            df["fault_normalized"]
            == "nao_mapeado"
        ]

        if unmapped_df.empty:
            return pd.DataFrame(
                columns=[
                    "fault_original",
                    "count",
                ]
            )

        return (
            unmapped_df["fault_original"]
            .value_counts()
            .rename_axis("fault_original")
            .reset_index(name="count")
        )

    def normalized_fault_distribution(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna a distribuição das categorias normalizadas.
        """

        self._validate_processed_columns(df)

        distribution = (
            df["fault_normalized"]
            .value_counts()
            .rename_axis("fault_normalized")
            .reset_index(name="count")
        )

        distribution["percentage"] = (
            distribution["count"].astype(float)
            / float(len(df))
            * 100
        ).round(2)

        return distribution

    def get_null_report(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna valores nulos por coluna.
        """

        null_count = df.isnull().sum()

        report = pd.DataFrame(
            {
                "column": null_count.index.astype(str),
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

    def get_dtype_report(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Retorna os tipos das colunas.
        """

        return pd.DataFrame(
            {
                "column": df.dtypes.index.astype(str),
                "dtype": df.dtypes.astype(str).to_numpy(),
            }
        )

    def summary(
        self,
        df: pd.DataFrame,
    ) -> dict:
        """
        Retorna um resumo do dataset processado.
        """

        summary_data = {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "duplicates": int(
                df.duplicated().sum()
            ),
            "null_values": int(
                df.isnull().sum().sum()
            ),
        }

        if "fault_category" in df.columns:
            summary_data.update(
                {
                    "operational_states": int(
                        (
                            df["fault_category"]
                            == "estado_operacional"
                        ).sum()
                    ),
                    "faults": int(
                        (
                            df["fault_category"]
                            == "falha"
                        ).sum()
                    ),
                    "unmapped": int(
                        (
                            df["fault_category"]
                            == "nao_mapeado"
                        ).sum()
                    ),
                }
            )

        return summary_data

    def _sanitize_label(
        self,
        value: str,
    ) -> str:
        """
        Limpa um rótulo individual.
        """

        cleaned = self._remove_accents(
            str(value)
            .strip()
            .lower()
        )

        cleaned = cleaned.replace(
            "-",
            "_",
        )

        cleaned = cleaned.replace(
            " ",
            "_",
        )

        cleaned = re.sub(
            r"_+",
            "_",
            cleaned,
        )

        return cleaned.strip("_")

    @staticmethod
    def _remove_accents(
        value: str,
    ) -> str:
        """
        Remove acentos de textos.
        """

        normalized = unicodedata.normalize(
            "NFKD",
            value,
        )

        return "".join(
            character
            for character in normalized
            if not unicodedata.combining(
                character
            )
        )

    def _validate_required_columns(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Valida as colunas necessárias do dataset bruto.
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
                "Colunas obrigatórias ausentes: "
                f"{missing_text}"
            )

    @staticmethod
    def _validate_processed_columns(
        df: pd.DataFrame,
    ) -> None:
        """
        Valida se o DataFrame já passou
        pelo pré-processamento.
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
            raise ValueError(
                "O DataFrame ainda não passou pelo "
                "pré-processamento completo."
            )