"""Tests for graph builder."""

import pandas as pd
import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graph.builder import TaxGraph


@pytest.fixture
def sample_df():
    return pd.DataFrame([
        {"Taxpayer Type": "Individual", "Income Source": "Salary", "Deduction Type": "Charitable Contributions", "State": "CA", "Tax Year": 2022, "Income": 100000, "Tax Owed": 20000, "Tax Rate": 0.2},
        {"Taxpayer Type": "Corporation", "Income Source": "Business Income", "Deduction Type": "Business Expenses", "State": "NY", "Tax Year": 2022, "Income": 500000, "Tax Owed": 100000, "Tax Rate": 0.2},
    ])


def test_graph_build(sample_df):
    tg = TaxGraph()
    tg.build(sample_df)
    assert tg.g.number_of_nodes() > 0
    assert tg.g.number_of_edges() > 0


def test_extract_entities():
    tg = TaxGraph()
    entities = tg.extract_entities("What is the tax rate for individuals in California?")
    assert "individual" in str(entities).lower() or "california" in str(entities).lower() or "ca" in str(entities).lower()
