#!/usr/bin/env python3
"""Load the sample corpus into the vector database."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from app.ingestor import ingest_document, init_db
from app.models import AccessLevel

CORPUS_DIR = Path(__file__).parent.parent / "data" / "sample_corpus"
CORPUS = [
    ("acme_product_faq", "Acme Product FAQ", AccessLevel.PUBLIC),
    ("acme_employee_handbook", "Acme Employee Handbook", AccessLevel.INTERNAL),
    ("acme_supplier_code_of_conduct", "Acme Supplier Code of Conduct", AccessLevel.INTERNAL),
    ("acme_it_security_policy", "Acme IT Security Policy", AccessLevel.RESTRICTED),
    ("acme_board_minutes_q4_2025", "Board Minutes Q4 2025", AccessLevel.CONFIDENTIAL),
]


def ingest_sample_corpus() -> None:
    init_db()
    for doc_id, title, level in CORPUS:
        count = ingest_document(str(CORPUS_DIR / f"{doc_id}.txt"), doc_id, title, level)
        print(f"{title}: {count} chunks, {level.value}")


if __name__ == "__main__":
    ingest_sample_corpus()
