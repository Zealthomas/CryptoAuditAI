"""Runtime performance helpers for CryptoAuditAI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping


async def write_report_artifacts(
    report_data: Mapping[str, Any],
    json_path: Path,
    pdf_path: Path,
    pdf_builder: Callable[[Mapping[str, Any], str], None],
) -> None:
    """Offload synchronous JSON and PDF work from the FastAPI event loop."""
    def build() -> None:
        json_path.write_text(
            json.dumps(report_data, indent=2, default=str),
            encoding="utf-8",
        )
        pdf_builder(report_data, str(pdf_path))

    await asyncio.to_thread(build)
