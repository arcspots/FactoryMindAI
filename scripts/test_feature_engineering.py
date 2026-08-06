from app.ingestion.loader import DataLoader
from app.ml.feature_engineering import FeatureEngineer
from app.ml.preprocessing import DataPreprocessor


loader = DataLoader()
preprocessor = DataPreprocessor()
feature_engineer = FeatureEngineer()

raw_df = loader.load()
processed_df = preprocessor.preprocess(raw_df)

feature_set = feature_engineer.build(
    processed_df,
    include_operational_states=True,
)

fault_feature_set = feature_engineer.build(
    processed_df,
    include_operational_states=False,
)

variance_report = (
    feature_engineer
    .variance_report(feature_set)
)

zero_variance = (
    feature_engineer
    .zero_variance_features(feature_set)
)

high_correlations = (
    feature_engineer
    .correlation_report(
        feature_set,
        threshold=0.95,
    )
)

print("=" * 70)
print("FACTORYMIND AI - FEATURE ENGINEERING REPORT")
print("=" * 70)

print("\nCONJUNTO COMPLETO")
print(
    f"Registros.................: "
    f"{len(feature_set.values)}"
)
print(
    f"Features..................: "
    f"{len(feature_set.feature_names)}"
)

print("\nSOMENTE FALHAS")
print(
    f"Registros.................: "
    f"{len(fault_feature_set.values)}"
)
print(
    f"Features..................: "
    f"{len(fault_feature_set.feature_names)}"
)

print("\nFEATURES SELECIONADAS")

for feature in feature_set.feature_names:
    print(f"- {feature}")

print("\nFEATURES COM VARIÂNCIA ZERO")

if zero_variance:
    for feature in zero_variance:
        print(f"- {feature}")
else:
    print("Nenhuma feature com variância zero.")

print("\nMAIORES VARIÂNCIAS")
print(
    variance_report
    .head(10)
    .to_string(index=False)
)

print("\nCORRELAÇÕES ACIMA DE 0.95")

if high_correlations.empty:
    print("Nenhuma correlação elevada encontrada.")
else:
    print(
        high_correlations
        .to_string(index=False)
    )

print("\nEXEMPLO DAS FEATURES")
print(
    feature_set.values
    .head(5)
    .to_string(index=False)
)

print("\nEXEMPLO DOS METADADOS")
print(
    feature_set.metadata
    .head(5)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("FEATURE ENGINEERING CONCLUÍDA")
print("=" * 70)