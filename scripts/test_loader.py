from app.ingestion.loader import DataLoader

loader = DataLoader()

df = loader.load()

print(df.head())

print()

print(df.shape)

print()

print(df.columns.tolist())