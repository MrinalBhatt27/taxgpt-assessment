"""Load and process CSV financial data for vector and graph indexing."""

import pandas as pd
from pathlib import Path
from typing import Iterator

from .models import Chunk, DocumentMetadata


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load tax data CSV and return a cleaned DataFrame."""
    df = pd.read_csv(path)
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
    return df.dropna(subset=["Taxpayer Type", "Income", "Tax Owed"])


def row_to_text(row: pd.Series) -> str:
    """Convert a CSV row into a natural language description for embedding."""
    return (
        f"{row['Taxpayer Type']} taxpayer in {row['State']} with "
        f"{row['Income Source']} income and {row['Deduction Type']} deduction. "
        f"Tax year {int(row['Tax Year'])}: Income ${row['Income']:,.2f}, "
        f"Deductions ${row['Deductions']:,.2f}, Taxable Income ${row['Taxable Income']:,.2f}, "
        f"Tax Rate {row['Tax Rate']*100:.2f}%, Tax Owed ${row['Tax Owed']:,.2f}."
    )


def csv_to_chunks(
    path: str | Path = None,
    df: "pd.DataFrame" = None,
    chunk_size: int = 10,
) -> Iterator[Chunk]:
    """
    Convert CSV rows into chunks for vector indexing.
    Groups rows to reduce total chunks while preserving context.
    Pass either path or df.
    """
    if df is None:
        df = load_csv(path)
    source = Path(path).name if path else "tax_data.csv"

    for i in range(0, len(df), chunk_size):
        batch = df.iloc[i : i + chunk_size]
        texts = [row_to_text(row) for _, row in batch.iterrows()]
        combined = " ".join(texts)

        yield Chunk(
            content=combined,
            metadata=DocumentMetadata(
                source=source,
                source_type="csv",
                page=None,
                doc_id=f"csv_{i}",
            ),
        )
