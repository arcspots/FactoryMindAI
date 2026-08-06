from pathlib import Path

import pandas as pd


class DataLoader:
    """
    Responsável por carregar e validar o dataset principal.
    """

    REQUIRED_COLUMNS = {
        "id",
        "created_at",
        "fault",
        "rpm",
    }

    def __init__(self, data_path: str = "data/raw/banner.csv"):
        self.data_path = Path(data_path)

    def load(self) -> pd.DataFrame:
        """
        Carrega o dataset.
        """
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Arquivo não encontrado: {self.data_path}"
            )

        df = pd.read_csv(self.data_path)

        self._validate_columns(df)

        return df

    def _validate_columns(self, df: pd.DataFrame):

        missing = self.REQUIRED_COLUMNS - set(df.columns)

        if missing:
            raise ValueError(
                f"Colunas obrigatórias ausentes: {missing}"
            )