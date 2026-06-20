import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/kg.csv")
REPORT_PATH = Path("2-construction/reports/primekg_schema_summary.txt")

def main():
    print("Loading PrimeKG...")
    df = pd.read_csv(RAW_PATH, low_memory=False)

    lines = []

    lines.append(f"Rows / edges: {len(df):,}")
    lines.append(f"Columns: {list(df.columns)}")
    lines.append("")

    lines.append("Node types on x side:")
    lines.append(str(df["x_type"].value_counts()))
    lines.append("")

    lines.append("Node types on y side:")
    lines.append(str(df["y_type"].value_counts()))
    lines.append("")

    lines.append("Relations:")
    lines.append(str(df["display_relation"].value_counts()))
    lines.append("")

    lines.append("Relation + node-type schema:")
    schema = (
        df.groupby(["x_type", "display_relation", "y_type"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    lines.append(str(schema.head(100)))
    lines.append("")

    drug_disease = df[
        ((df["x_type"].str.lower() == "drug") & (df["y_type"].str.lower() == "disease")) |
        ((df["x_type"].str.lower() == "disease") & (df["y_type"].str.lower() == "drug"))
    ]

    lines.append(f"Drug-disease edges: {len(drug_disease):,}")
    lines.append("")
    lines.append("Drug-disease relations:")
    lines.append(str(drug_disease["display_relation"].value_counts()))
    lines.append("")

    lines.append("Example drug-disease edges:")
    cols = ["x_name", "x_type", "display_relation", "y_name", "y_type"]
    lines.append(str(drug_disease[cols].head(30)))

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved report to {REPORT_PATH}")

if __name__ == "__main__":
    main()
