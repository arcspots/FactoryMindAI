from app.ingestion.loader import DataLoader
from app.ml.eda import EDAAnalyzer
from app.ml.preprocessing import DataPreprocessor


loader = DataLoader()
preprocessor = DataPreprocessor()
eda = EDAAnalyzer()

raw_df = loader.load()
df = preprocessor.preprocess(raw_df)

overview = eda.dataset_overview(df)
fault_distribution = eda.fault_distribution(df)
real_fault_distribution = (
    eda.real_fault_distribution(df)
)
operational_distribution = (
    eda.operational_state_distribution(df)
)
category_summary = eda.category_summary(df)
rpm_statistics = eda.rpm_statistics(df)
temperature_statistics = (
    eda.temperature_statistics(df)
)
constant_columns = eda.constant_columns(df)

print("=" * 70)
print("FACTORYMIND AI - NORMALIZED EDA REPORT")
print("=" * 70)

print("\nVISÃO GERAL")
print(
    f"Linhas.....................: "
    f"{overview['rows']}"
)
print(
    f"Colunas....................: "
    f"{overview['columns']}"
)
print(
    f"Duplicados.................: "
    f"{overview['duplicates']}"
)
print(
    f"Valores nulos..............: "
    f"{overview['null_values']}"
)
print(
    f"Data inicial...............: "
    f"{overview['start_date']}"
)
print(
    f"Data final.................: "
    f"{overview['end_date']}"
)
print(
    f"Rótulos originais..........: "
    f"{overview['original_labels']}"
)
print(
    f"Rótulos normalizados.......: "
    f"{overview['normalized_labels']}"
)

print("\nRESUMO POR CATEGORIA")
print(
    category_summary.to_string(
        index=False
    )
)

print("\nDISTRIBUIÇÃO NORMALIZADA COMPLETA")
print(
    fault_distribution.to_string(
        index=False
    )
)

print("\nDISTRIBUIÇÃO DAS FALHAS REAIS")
print(
    real_fault_distribution.to_string(
        index=False
    )
)

print("\nDISTRIBUIÇÃO DOS ESTADOS OPERACIONAIS")
print(
    operational_distribution.to_string(
        index=False
    )
)

print("\nESTATÍSTICAS DE RPM")
print(
    f"RPM mínimo.................: "
    f"{rpm_statistics['minimum']}"
)
print(
    f"RPM máximo.................: "
    f"{rpm_statistics['maximum']}"
)
print(
    f"RPM médio..................: "
    f"{rpm_statistics['mean']:.2f}"
)
print(
    f"RPM mediano................: "
    f"{rpm_statistics['median']:.2f}"
)
print(
    f"Valores únicos.............: "
    f"{rpm_statistics['unique_values']}"
)
print(
    f"Registros com RPM zero.....: "
    f"{rpm_statistics['zero_rpm_records']}"
)

print("\nESTATÍSTICAS DE TEMPERATURA")
print(
    f"Temperatura mínima.........: "
    f"{temperature_statistics['minimum_c']:.2f} °C"
)
print(
    f"Temperatura máxima.........: "
    f"{temperature_statistics['maximum_c']:.2f} °C"
)
print(
    f"Temperatura média..........: "
    f"{temperature_statistics['mean_c']:.2f} °C"
)
print(
    f"Temperatura mediana........: "
    f"{temperature_statistics['median_c']:.2f} °C"
)

print("\nCOLUNAS CONSTANTES")

if constant_columns:
    for column in constant_columns:
        print(f"- {column}")
else:
    print("Nenhuma coluna constante encontrada.")

print("\nVALORES NULOS POR COLUNA")

null_report = eda.null_report(df)
null_report = null_report[
    null_report["null_count"] > 0
]

if null_report.empty:
    print("Nenhum valor nulo encontrado.")
else:
    print(
        null_report.to_string(
            index=False
        )
    )

print("\nRESUMO FINAL")
print(
    f"Tipos de falha.............: "
    f"{eda.fault_count(df)}"
)
print(
    f"Estados operacionais.......: "
    f"{eda.operational_state_count(df)}"
)
print(
    f"Registros não mapeados.....: "
    f"{eda.unmapped_count(df)}"
)

print("\n" + "=" * 70)
print("EDA NORMALIZADA CONCLUÍDA")
print("=" * 70)