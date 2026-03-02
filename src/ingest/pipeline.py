"""Orchestrates ingestion of all data sources."""

import logging
from pathlib import Path
from typing import Iterator

from .models import Chunk
from .csv_loader import load_csv, csv_to_chunks
from .pdf_loader import load_pdf
from .ppt_loader import load_ppt

logger = logging.getLogger(__name__)


def run_ingestion(data_dir: str | Path) -> tuple[Iterator[Chunk], "pd.DataFrame"]:
    """
    Run full ingestion pipeline.
    Returns:
        - Iterator of chunks for vector indexing
        - DataFrame of CSV data for graph building
    """
    import pandas as pd

    data_dir = Path(data_dir)
    csv_df = pd.DataFrame()
    csv_path = data_dir / "tax_data.csv"
    if csv_path.exists():
        csv_df = load_csv(csv_path)

    def chunk_generator():
        # CSV
        if csv_path.exists():
            for chunk in csv_to_chunks(df=csv_df, path=csv_path):
                yield chunk

        # PDFs
        for name in ["i1040gi.pdf", "usc26@118-78.pdf"]:
            pdf_path = data_dir / name
            if pdf_path.exists():
                for chunk in load_pdf(pdf_path):
                    yield chunk
            else:
                logger.warning("%s not found", name)

        # PPT
        for pattern in ["*.pptx", "*.ppt"]:
            for ppt_path in data_dir.glob(pattern):
                try:
                    for chunk in load_ppt(ppt_path):
                        yield chunk
                except Exception as e:
                    logger.warning("Failed to load %s: %s", ppt_path.name, e)

    return chunk_generator(), csv_df
