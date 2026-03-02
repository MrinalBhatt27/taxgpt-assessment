"""Build and query a knowledge graph from CSV tax data."""

import pandas as pd
import networkx as nx
from typing import Optional
import re


class TaxGraph:
    """
    Knowledge graph of tax entities and relationships from CSV data.
    Nodes: Taxpayer Type, Income Source, Deduction Type, State, Tax Year
    Edges: Co-occurrence in records, with aggregate stats as attributes.
    """

    def __init__(self):
        self.g = nx.Graph()
        self._entity_keywords = {
            "taxpayer_type": [
                "individual", "corporation", "partnership", "trust", "non-profit",
                "nonprofit", "sole proprietorship",
            ],
            "income_source": [
                "salary", "investment", "business income", "capital gains",
                "royalties", "rental", "wages",
            ],
            "deduction_type": [
                "charitable", "mortgage interest", "education", "medical",
                "business expenses", "charitable contributions",
            ],
            "state": [
                "ca", "california", "ny", "new york", "tx", "texas", "fl", "florida",
                "il", "illinois", "pa", "pennsylvania", "oh", "ohio", "ga", "georgia",
                "nc", "north carolina", "mi", "michigan",
            ],
        }

    def build(self, df: pd.DataFrame) -> None:
        """Build graph from CSV DataFrame."""
        if df.empty:
            return

        for _, row in df.iterrows():
            ttype = str(row.get("Taxpayer Type", "")).strip()
            isrc = str(row.get("Income Source", "")).strip()
            dtype = str(row.get("Deduction Type", "")).strip()
            state = str(row.get("State", "")).strip()
            year = int(row.get("Tax Year", 0)) if pd.notna(row.get("Tax Year")) else 0
            income = float(row.get("Income", 0) or 0)
            tax_owed = float(row.get("Tax Owed", 0) or 0)
            tax_rate = float(row.get("Tax Rate", 0) or 0)

            if not ttype or not isrc:
                continue

            self._add_node("TaxpayerType", ttype)
            self._add_node("IncomeSource", isrc)
            self._add_node("DeductionType", dtype)
            self._add_node("State", state)
            self._add_node("TaxYear", str(year))

            self._add_edge("TaxpayerType", ttype, "IncomeSource", isrc, income, tax_owed, tax_rate)
            self._add_edge("TaxpayerType", ttype, "DeductionType", dtype, income, tax_owed, tax_rate)
            self._add_edge("State", state, "DeductionType", dtype, income, tax_owed, tax_rate)
            self._add_edge("IncomeSource", isrc, "DeductionType", dtype, income, tax_owed, tax_rate)
            self._add_edge("TaxYear", str(year), "TaxpayerType", ttype, income, tax_owed, tax_rate)

    def _add_node(self, kind: str, name: str) -> None:
        key = f"{kind}:{name}"
        if not self.g.has_node(key):
            self.g.add_node(key, kind=kind, name=name)

    def _add_edge(self, k1: str, n1: str, k2: str, n2: str, income: float, tax_owed: float, tax_rate: float) -> None:
        a, b = f"{k1}:{n1}", f"{k2}:{n2}"
        if a == b or not a or not b:
            return
        if self.g.has_edge(a, b):
            e = self.g.edges[a, b]
            e["count"] = e.get("count", 0) + 1
            e["total_income"] = e.get("total_income", 0) + income
            e["total_tax"] = e.get("total_tax", 0) + tax_owed
            rates = e.get("tax_rates", [])
            rates.append(tax_rate)
            e["tax_rates"] = rates[-1000:]
        else:
            self.g.add_edge(a, b, count=1, total_income=income, total_tax=tax_owed, tax_rates=[tax_rate])

    def extract_entities(self, query: str) -> dict[str, list[str]]:
        """Extract entity values mentioned in the query."""
        q = query.lower()
        found = {}

        for kind, keywords in self._entity_keywords.items():
            matches = []
            for kw in keywords:
                if kw in q:
                    matches.append(kw)
            if matches:
                found[kind] = matches

        # Map keywords to canonical CSV values
        mapping = {
            "individual": "Individual",
            "corporation": "Corporation",
            "corporations": "Corporation",
            "partnership": "Partnership",
            "partnerships": "Partnership",
            "trust": "Trust",
            "trusts": "Trust",
            "non-profit": "Non-Profit",
            "nonprofit": "Non-Profit",
            "salary": "Salary",
            "investment": "Investment",
            "investments": "Investment",
            "business income": "Business Income",
            "capital gains": "Capital Gains",
            "royalties": "Royalties",
            "rental": "Rental",
            "charitable": "Charitable Contributions",
            "charitable contributions": "Charitable Contributions",
            "mortgage interest": "Mortgage Interest",
            "education": "Education Expenses",
            "education expenses": "Education Expenses",
            "medical": "Medical Expenses",
            "medical expenses": "Medical Expenses",
            "business expenses": "Business Expenses",
            "ca": "CA",
            "california": "CA",
            "ny": "NY",
            "new york": "NY",
            "tx": "TX",
            "texas": "TX",
        }

        # State codes
        for code in ["CA", "NY", "TX", "FL", "IL", "PA", "OH", "GA", "NC", "MI"]:
            if code.lower() in q:
                found.setdefault("state", []).append(code)

        return found

    def query(self, query: str) -> Optional[str]:
        """
        Query the graph based on extracted entities.
        Returns a natural language summary of relevant stats.
        """
        entities = self.extract_entities(query)
        if not entities or self.g.number_of_nodes() == 0:
            return None

        parts = []

        # Resolve taxpayer types
        ttypes = []
        if "individual" in str(entities.get("taxpayer_type", [])).lower():
            ttypes.append("Individual")
        if "corporation" in str(entities.get("taxpayer_type", [])).lower():
            ttypes.append("Corporation")
        if "partnership" in str(entities.get("taxpayer_type", [])).lower():
            ttypes.append("Partnership")
        if "trust" in str(entities.get("taxpayer_type", [])).lower():
            ttypes.append("Trust")
        if "non-profit" in str(entities.get("taxpayer_type", [])).lower() or "nonprofit" in str(entities.get("taxpayer_type", [])).lower():
            ttypes.append("Non-Profit")
        if not ttypes and entities.get("taxpayer_type"):
            ttypes = ["Individual", "Corporation", "Partnership", "Trust", "Non-Profit"]

        # Resolve states
        states = entities.get("state", [])
        if not states:
            states = list(set(n.split(":")[1] for n in self.g.nodes() if n.startswith("State:")))

        for ttype in ttypes[:2]:
            for state in states[:2]:
                key = f"TaxpayerType:{ttype}"
                skey = f"State:{state}"
                if not self.g.has_node(key) or not self.g.has_node(skey):
                    continue
                try:
                    for neighbor in self.g.neighbors(key):
                        if neighbor.startswith("DeductionType:"):
                            e = self.g.edges[key, neighbor]
                            total_tax = e.get("total_tax", 0)
                            count = e.get("count", 0)
                            avg_rate = sum(e.get("tax_rates", [0])) / max(1, len(e.get("tax_rates", [])))
                            parts.append(
                                f"For {ttype}s in {state} with {neighbor.replace('DeductionType:', '')} deduction: "
                                f"{count} records, total tax ${total_tax:,.2f}, avg rate {avg_rate*100:.2f}%."
                            )
                except Exception:
                    pass

        # Aggregation by taxpayer type
        for ttype in ttypes[:2]:
            key = f"TaxpayerType:{ttype}"
            if not self.g.has_node(key):
                continue
            total_tax = 0
            total_income = 0
            count = 0
            for a, b, d in self.g.edges(key, data=True):
                total_tax += d.get("total_tax", 0)
                total_income += d.get("total_income", 0)
                count += d.get("count", 0)
            if count > 0:
                parts.append(
                    f"{ttype} aggregate: {count} records, total income ${total_income:,.2f}, total tax ${total_tax:,.2f}."
                )

        if not parts:
            return None
        return " ".join(parts[:5])
