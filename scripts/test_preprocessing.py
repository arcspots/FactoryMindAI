from app.ingestion.loader import DataLoader
from app.ml.preprocessing import DataPreprocessor


loader = DataLoader()
preprocessor = DataPreprocessor()

raw_df = loader.load()
df = preprocessor.preprocess(raw_df)

summary = preprocessor.summary(df)
distribution = (
    preprocessor
    .normalized_fault_distribution(df)
)
unmapped_labels = (
    preprocessor
    .get_unmapped_labels(df)
)

print("=" * 70)
print("FACTORYMIND AI - PREPROCESSING REPORT")
print("=" * 70)

print("\nRESUMO")
print(f"Linhas................: {summary['rows']}")
print(f"Colunas...............: {summary['columns']}")
print(f"Duplicados............: {summary['duplicates']}")
print(f"Valores nulos.........: {summary['null_values']}")
print(
    "Estados operacionais.: "
    f"{summary['operational_states']}"
)
print(f"Falhas................: {summary['faults']}")
print(
    "Não mapeados.........: "
    f"{summary['unmapped']}"
)

print("\nDISTRIBUIÇÃO NORMALIZADA")
print(
    distribution.to_string(
        index=False
    )
)

print("\nRÓTULOS NÃO MAPEADOS")

if unmapped_labels.empty:
    print("Nenhum rótulo não mapeado.")
else:
    print(
        unmapped_labels.to_string(
            index=False
        )
    )

print("\nEXEMPLO DO DATASET PROCESSADO")

columns_to_show = [
    "id",
    "created_at",
    "fault_original",
    "fault_normalized",
    "fault_category",
    "rpm",
    "temperature_c",
]

print(
    df[columns_to_show]
    .head(10)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("PREPROCESSAMENTO CONCLUÍDO")
print("=" * 70)