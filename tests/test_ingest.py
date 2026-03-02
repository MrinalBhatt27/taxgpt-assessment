"""Tests for data ingestion."""

import os
import pytest
from pathlib import Path

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest.csv_loader import load_csv, csv_to_chunks, row_to_text
from src.ingest.models import Chunk


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CSV_PATH = DATA_DIR / "tax_data.csv"


@pytest.fixture
def csv_path():
    if not CSV_PATH.exists():
        pytest.skip("tax_data.csv not found in data/")
    return CSV_PATH


def test_load_csv(csv_path):
    df = load_csv(csv_path)
    assert len(df) > 0
    assert "Taxpayer Type" in df.columns
    assert "Income" in df.columns
    assert "Tax Owed" in df.columns


def test_csv_to_chunks(csv_path):
    chunks = list(csv_to_chunks(csv_path, chunk_size=5))
    assert len(chunks) > 0
    for c in chunks:
        assert isinstance(c, Chunk)
        assert len(c.content) > 0
        assert c.metadata.source_type == "csv"


def test_row_to_text(csv_path):
    df = load_csv(csv_path)
    row = df.iloc[0]
    text = row_to_text(row)
    assert "taxpayer" in text.lower()
    assert "$" in text or "Income" in text
