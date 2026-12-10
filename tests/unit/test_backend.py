"""Unit tests for reusable performance helpers."""

import asyncio
import json
from pathlib import Path

from apps.backend.pipeline_utils import clamp_top_k, normalize_transaction_text, write_report_files


def test_clamp_top_k_bounds_values():
    assert clamp_top_k(-4) == 1
    assert clamp_top_k(5) == 5
    assert clamp_top_k(500) == 100


def test_clamp_top_k_supports_custom_maximum():
    assert clamp_top_k(9, maximum=7) == 7


def test_normalize_transaction_text_includes_searchable_fields():
    class TransactionRow:
        source = "ethereum"
        hash = "0xabc"
        amount = 12.5
        risk_level = "high"
        anomaly_detected = True

    text = normalize_transaction_text(TransactionRow())
    assert "source=ethereum" in text
    assert "hash=0xabc" in text
    assert "amount=12.5" in text
    assert "risk=high" in text
    assert "anomaly=True" in text


def test_normalize_transaction_text_supports_legacy_value_field():
    class LegacyRow:
        source = "exchange"
        hash = "trade-1"
        value = "42"
        risk_level = "low"
        anomaly_detected = False

    assert "amount=42" in normalize_transaction_text(LegacyRow())


def test_write_report_files_writes_json_and_pdf(tmp_path: Path):
    json_path = tmp_path / "report.json"
    pdf_path = tmp_path / "report.pdf"
    report_data = {"success": True, "count": 2}

    def build_pdf(data, output_path):
        Path(output_path).write_text(f"PDF for {data['count']}", encoding="utf-8")

    asyncio.run(write_report_files(report_data, json_path, build_pdf, pdf_path))

    assert json.loads(json_path.read_text(encoding="utf-8")) == report_data
    assert pdf_path.read_text(encoding="utf-8") == "PDF for 2"


def test_write_report_files_propagates_pdf_builder_errors(tmp_path: Path):
    def fail_pdf(_data, _path):
        raise RuntimeError("PDF generation failed")

    try:
        asyncio.run(
            write_report_files({"ok": True}, tmp_path / "report.json", fail_pdf, tmp_path / "report.pdf")
        )
    except RuntimeError as error:
        assert str(error) == "PDF generation failed"
    else:
        raise AssertionError("Expected the PDF builder error to propagate")
