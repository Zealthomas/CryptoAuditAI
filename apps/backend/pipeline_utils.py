"""Performance and pipeline enhancements for CryptoAuditAI.

This module provides shared async/report helpers used by the backend.
It intentionally contains no external service dependencies.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional


async def write_report_files(
    report_data: Mapping[str, Any],
    json_path: Path,
    pdf_builder,
    pdf_path: Path,
) -> None:
    """Write JSON and generate PDF outside the FastAPI event-loop thread."""

    def write_files() -> None:
        json_path.write_text(
            json.dumps(report_data, indent=2, default=str),
            encoding="utf-8",
        )
        pdf_builder(report_data, str(pdf_path))

    await asyncio.to_thread(write_files)


def clamp_top_k(top_k: int, maximum: int = 100) -> int:
    """Normalize untrusted retrieval limits."""
    return max(1, min(top_k, maximum))


def normalize_transaction_text(row: Any) -> str:
    """Create stable text for transaction embeddings."""
    return (
        f"source={getattr(row, 'source', '')} "
        f"hash={getattr(row, 'hash', '')} "
        f"amount={getattr(row, 'amount', getattr(row, 'value', ''))} "
        f"risk={getattr(row, 'risk_level', '')} "
        f"anomaly={getattr(row, 'anomaly_detected', False)}"
    )
