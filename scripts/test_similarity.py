from app.ingestion.loader import DataLoader
from app.ml.feature_engineering import FeatureEngineer
from app.ml.preprocessing import DataPreprocessor
from app.ml.similarity import SimilarityEngine


loader = DataLoader()
preprocessor = DataPreprocessor()
feature_engineer = FeatureEngineer()
similarity_engine = SimilarityEngine()

# Carrega e prepara o histórico
raw_df = loader.load()

processed_df = preprocessor.preprocess(
    raw_df
)

feature_set = feature_engineer.build(
    processed_df,
    include_operational_states=True,
)

# Prepara o mecanismo de similaridade
similarity_engine.fit(
    feature_set
)

# Escolhemos um registro conhecido do histórico
# para validar se o mecanismo encontra eventos
# da mesma condição.
query_index = 50_000

query_event = (
    feature_set.values
    .iloc[[query_index]]
    .copy()
)

query_metadata = (
    feature_set.metadata
    .iloc[query_index]
)

result = similarity_engine.search(
    event=query_event,
    number_of_neighbors=6,
)

print("=" * 70)
print("FACTORYMIND AI - SIMILARITY ENGINE REPORT")
print("=" * 70)

print("\nEVENTO CONSULTADO")
print(
    f"ID.......................: "
    f"{query_metadata['id']}"
)
print(
    f"Data.....................: "
    f"{query_metadata['created_at']}"
)
print(
    f"Rótulo original..........: "
    f"{query_metadata['fault_original']}"
)
print(
    f"Rótulo normalizado.......: "
    f"{query_metadata['fault_normalized']}"
)
print(
    f"Categoria................: "
    f"{query_metadata['fault_category']}"
)

print("\nRESULTADO DA ANÁLISE")
print(
    f"Falha predominante.......: "
    f"{result.predicted_fault}"
)
print(
    f"Confiança dos vizinhos...: "
    f"{result.confidence:.2f}%"
)

print("\nEVENTOS MAIS SEMELHANTES")

columns_to_show = [
    "rank",
    "id",
    "created_at",
    "fault_original",
    "fault_normalized",
    "fault_category",
    "distance",
    "similarity_score",
]

print(
    result.neighbors[
        columns_to_show
    ].to_string(
        index=False
    )
)

print("\nRESUMO DAS CONDIÇÕES ENCONTRADAS")

print(
    result.fault_summary.to_string(
        index=False
    )
)

print("\nESTATÍSTICAS DO SCALER")

print(
    similarity_engine
    .scaler_statistics()
    .to_string(
        index=False
    )
)

print("\n" + "=" * 70)
print("BUSCA POR SIMILARIDADE CONCLUÍDA")
print("=" * 70)