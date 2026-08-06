from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from app.ml.feature_engineering import FeatureSet


@dataclass(frozen=True)
class SimilarityResult:
    """
    Resultado de uma consulta de similaridade.

    neighbors:
        Eventos históricos mais próximos.

    fault_summary:
        Resumo das falhas encontradas entre
        os eventos semelhantes.

    predicted_fault:
        Falha predominante entre os vizinhos.

    confidence:
        Percentual dos vizinhos pertencentes
        à falha predominante.
    """

    neighbors: pd.DataFrame
    fault_summary: pd.DataFrame
    predicted_fault: str
    confidence: float


class SimilarityEngine:
    """
    Encontra eventos industriais semelhantes
    usando distância matemática.

    StandardScaler:
        padroniza as escalas das features.

    NearestNeighbors:
        localiza os registros históricos
        mais próximos do novo evento.
    """

    def __init__(
        self,
        metric: str = "euclidean",
    ) -> None:
        self.metric = metric

        self.scaler = StandardScaler()

        self.model: NearestNeighbors | None = None

        self.feature_names: list[str] = []

        self.metadata: pd.DataFrame | None = None

        self.scaled_history: np.ndarray | None = None

        self._is_fitted = False

    def fit(
        self,
        feature_set: FeatureSet,
    ) -> None:
        """
        Treina o mecanismo de busca usando
        o histórico industrial.

        Fit = preparar o algoritmo com
        os dados históricos.
        """

        self._validate_feature_set(feature_set)

        self.feature_names = list(
            feature_set.feature_names
        )

        self.metadata = (
            feature_set.metadata
            .reset_index(drop=True)
            .copy()
        )

        history_values = (
            feature_set.values[
                self.feature_names
            ]
            .to_numpy(dtype=float)
        )

        self.scaled_history = (
            self.scaler.fit_transform(
                history_values
            )
        )

        self.model = NearestNeighbors(
            metric=self.metric,
            algorithm="auto",
        )

        self.model.fit(
            self.scaled_history
        )

        self._is_fitted = True

    def search(
        self,
        event: pd.DataFrame,
        number_of_neighbors: int = 5,
    ) -> SimilarityResult:
        """
        Busca os eventos históricos mais
        semelhantes ao evento informado.
        """

        self._validate_fitted_state()

        self._validate_event(event)

        if number_of_neighbors <= 0:
            raise ValueError(
                "O número de vizinhos deve ser maior que zero."
            )

        assert self.model is not None
        assert self.metadata is not None

        available_records = len(
            self.metadata
        )

        effective_neighbors = min(
            number_of_neighbors,
            available_records,
        )

        ordered_event = event[
            self.feature_names
        ]

        event_values = (
            ordered_event
            .to_numpy(dtype=float)
        )

        scaled_event = (
            self.scaler.transform(
                event_values
            )
        )

        distances, indices = (
            self.model.kneighbors(
                scaled_event,
                n_neighbors=effective_neighbors,
            )
        )

        neighbor_indices = indices[0]
        neighbor_distances = distances[0]

        neighbors = (
            self.metadata
            .iloc[neighbor_indices]
            .copy()
            .reset_index(drop=True)
        )

        neighbors.insert(
            0,
            "rank",
            range(
                1,
                len(neighbors) + 1,
            ),
        )

        neighbors["distance"] = (
            neighbor_distances
        )

        neighbors["similarity_score"] = (
            self._distance_to_similarity(
                neighbor_distances
            )
        )

        fault_summary = (
            self._build_fault_summary(
                neighbors
            )
        )

        predicted_fault = (
            self._get_predicted_fault(
                fault_summary
            )
        )

        confidence = (
            self._get_confidence(
                fault_summary
            )
        )

        return SimilarityResult(
            neighbors=neighbors,
            fault_summary=fault_summary,
            predicted_fault=predicted_fault,
            confidence=confidence,
        )

    def scaler_statistics(
        self,
    ) -> pd.DataFrame:
        """
        Mostra média e desvio padrão usados
        pelo StandardScaler.
        """

        self._validate_fitted_state()

        means = np.asarray(
            self.scaler.mean_,
            dtype=float,
        )

        scales = np.asarray(
            self.scaler.scale_,
            dtype=float,
        )

        return pd.DataFrame(
            {
                "feature": self.feature_names,
                "mean": means,
                "scale": scales,
            }
        )

    def _build_fault_summary(
        self,
        neighbors: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Resume quais falhas apareceram
        entre os vizinhos encontrados.
        """

        if neighbors.empty:
            return pd.DataFrame(
                columns=[
                    "fault_normalized",
                    "count",
                    "percentage",
                ]
            )

        summary = (
            neighbors["fault_normalized"]
            .value_counts()
            .rename_axis("fault_normalized")
            .reset_index(name="count")
        )

        summary["percentage"] = (
            summary["count"].astype(float)
            / float(len(neighbors))
            * 100
        ).round(2)

        return summary

    @staticmethod
    def _get_predicted_fault(
        fault_summary: pd.DataFrame,
    ) -> str:
        """
        Retorna a falha predominante
        entre os vizinhos.
        """

        if fault_summary.empty:
            return "nao_identificado"

        return str(
            fault_summary.iloc[0][
                "fault_normalized"
            ]
        )

    @staticmethod
    def _get_confidence(
        fault_summary: pd.DataFrame,
    ) -> float:
        """
        Retorna a proporção da falha
        predominante entre os vizinhos.

        Exemplo:
        4 de 5 vizinhos iguais = 80%.
        """

        if fault_summary.empty:
            return 0.0

        return float(
            fault_summary.iloc[0][
                "percentage"
            ]
        )

    @staticmethod
    def _distance_to_similarity(
        distances: np.ndarray,
    ) -> np.ndarray:
        """
        Converte distância em uma pontuação
        intuitiva entre 0 e 100.

        Quanto menor a distância,
        maior a similaridade.
        """

        numeric_distances = np.asarray(
            distances,
            dtype=float,
        )

        similarities = (
            1.0
            / (
                1.0
                + numeric_distances
            )
            * 100.0
        )

        return np.round(
            similarities,
            2,
        )

    @staticmethod
    def _validate_feature_set(
        feature_set: FeatureSet,
    ) -> None:
        """
        Valida o conjunto histórico.
        """

        if feature_set.values.empty:
            raise ValueError(
                "O conjunto de features está vazio."
            )

        if feature_set.metadata.empty:
            raise ValueError(
                "O conjunto de metadados está vazio."
            )

        if (
            len(feature_set.values)
            != len(feature_set.metadata)
        ):
            raise ValueError(
                "Features e metadados possuem "
                "quantidades diferentes de registros."
            )

        if not feature_set.feature_names:
            raise ValueError(
                "Nenhuma feature foi informada."
            )

    def _validate_event(
        self,
        event: pd.DataFrame,
    ) -> None:
        """
        Valida um novo evento.
        """

        if event.empty:
            raise ValueError(
                "O evento informado está vazio."
            )

        if len(event) != 1:
            raise ValueError(
                "A consulta deve receber exatamente um evento."
            )

        missing_features = (
            set(self.feature_names)
            - set(event.columns)
        )

        if missing_features:
            missing_text = ", ".join(
                sorted(missing_features)
            )

            raise ValueError(
                "O evento não possui as features: "
                f"{missing_text}"
            )

        selected_event = event[
            self.feature_names
        ]

        if selected_event.isnull().any().any():
            raise ValueError(
                "O evento possui valores nulos."
            )

    def _validate_fitted_state(
        self,
    ) -> None:
        """
        Confirma que o motor já recebeu
        os dados históricos.
        """

        if not self._is_fitted:
            raise RuntimeError(
                "A SimilarityEngine ainda não foi treinada. "
                "Execute fit() antes de search()."
            )