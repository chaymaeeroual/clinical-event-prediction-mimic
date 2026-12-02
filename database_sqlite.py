from pathlib import Path
import sqlite3
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = (
    BASE_DIR
    / "data"
    / "model_ready"
    / "train_classical.csv"
)

DB_DIR = (
    BASE_DIR
    / "data"
    / "database"
)

DB_PATH = DB_DIR / "pfaproject.db"

TABLE_NAME = "clinical_data"

print("=" * 70)
print("CSV → SQLITE")
print("=" * 70)

print(f"\nBASE DIR : {BASE_DIR}")
print(f"CSV      : {CSV_PATH}")
print(f"DB       : {DB_PATH}")


if not CSV_PATH.exists():
    print("\n❌ ERREUR : fichier CSV introuvable")
    print(f"Chemin recherché : {CSV_PATH}")
    raise FileNotFoundError(
        f"Fichier introuvable : {CSV_PATH}"
    )


print("\n" + "=" * 70)
print("CHARGEMENT DU CSV")
print("=" * 70)

df = pd.read_csv(CSV_PATH)

print("\n✓ CSV chargé")
print(f"Shape      : {df.shape}")
print(f"Lignes     : {len(df)}")
print(f"Colonnes   : {len(df.columns)}")


print("\n" + "=" * 70)
print("COLONNES")
print("=" * 70)

for i, column in enumerate(df.columns):
    print(f"{i:03d} : {column}")

DB_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("\n✓ Dossier database vérifié")

print("\n" + "=" * 70)
print("CONNEXION SQLITE")
print("=" * 70)

conn = sqlite3.connect(DB_PATH)

print("✓ Connexion SQLite réussie")

print("\n" + "=" * 70)
print("IMPORTATION")
print("=" * 70)

df.to_sql(
    TABLE_NAME,
    conn,
    if_exists="replace",
    index=False
)

print(f"✓ Table créée : {TABLE_NAME}")

cursor = conn.cursor()

cursor.execute(
    f"SELECT COUNT(*) FROM {TABLE_NAME}"
)

nb_rows = cursor.fetchone()[0]

print(f"✓ Nombre de lignes dans SQLite : {nb_rows}")

cursor.execute(
    f"PRAGMA table_info({TABLE_NAME})"
)

columns = cursor.fetchall()

print(f"✓ Nombre de colonnes dans SQLite : {len(columns)}")
print("\n" + "=" * 70)
print("APERÇU DES DONNÉES")
print("=" * 70)

preview = pd.read_sql_query(
    f"""
    SELECT *
    FROM {TABLE_NAME}
    LIMIT 5
    """,
    conn
)

print(preview.to_string(index=False))

print("\n" + "=" * 70)
print("VERIFICATION FINALE")
print("=" * 70)

cursor.execute(
    f"SELECT COUNT(*) FROM {TABLE_NAME}"
)

final_count = cursor.fetchone()[0]

if final_count == len(df):
    print("✓ Toutes les lignes ont été importées")
else:
    print("⚠ Attention : nombre de lignes différent")

print(f"CSV    : {len(df)} lignes")
print(f"SQLite : {final_count} lignes")

conn.close()

print("\n✓ Connexion SQLite fermée")

print("\n" + "=" * 70)
print("IMPORT TERMINÉ AVEC SUCCÈS")
print("=" * 70)

print(f"\nBase SQLite :")
print(DB_PATH)

print(f"\nTable :")
print(TABLE_NAME)