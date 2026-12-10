"""Optimized report pipeline utilities."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from sqlalchemy import and_, func, select

from ai_engine import get_compliance_assessment
from config import settings
from database import AsyncSessionLocal
from models import Alert, AuditReport, Transaction
from performance_helpers import write_report_artifacts


async def gather_report_stats(
    user_id: int,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Aggregate report metrics in SQL rather than loading all transactions."""
    filters = [Transaction.user_id == user_id]
    if date_from:
        filters.append(Transaction.timestamp >= date_from)
    if date_to:
        filters.append(Transaction.timestamp <= date_to)

    async with AsyncSessionLocal() as session:
        tx_result = await session.execute(
            select(
                func.count(Transaction.id),
                func.coalesce(func.sum(Transaction.amount), 0),
                func.coalesce(func.sum(Transaction.fee), 0),
                func.coalesce(func.sum(Transaction.risk_score), 0),
                func.sum(
                    func.case(
                        (Transaction.risk_level.in_(("high", "critical")), 1),
                        else_=0,
                    )
                ),
                func.sum(func.case((Transaction.anomaly_detected.is_(True), 1), else_=0)),
            ).where(and_(*filters))
        )
        total, volume, fees, risk_score_total, high_risk, anomalous = tx_result.one()

        alert_result = await session.execute(
            select(
                func.sum(func.case((Alert.severity == "critical", 1), else_=0)),
                func.sum(func.case((Alert.is_resolved.is_(False), 1), else_=0)),
            ).where(Alert.user_id == user_id)
        )
        critical_alerts, unresolved_alerts = alert_result.one()

    total = int(total or 0)
    high_risk = int(high_risk or 0)
    anomalous = int(anomalous or 0)
    risk_score_total = float(risk_score_total or 0)

    return {
        "total_transactions": total,
        "total_volume": float(volume or 0),
        "total_fees": float(fees or 0),
        "average_transaction": float(volume or 0) / max(total, 1),
        "high_risk_count": high_risk,
        "medium_risk_count": 0,
        "anomalous_count": anomalous,
        "critical_alerts": int(critical_alerts or 0),
        "unresolved_alerts": int(unresolved_alerts or 0),
        "risk_percentage": (high_risk / max(total, 1)) * 100,
        "total_risk_score": int(risk_score_total),
        "average_risk_score": risk_score_total / max(total, 1),
        "mixer_count": 0,
        "sanctioned_mixer_count": 0,
        "mixer_transactions": [],
        "mixer_names": [],
        "mixer_volume": 0.0,
        "mixer_percentage": 0.0,
        "sources": {},
        "assets": {},
        "hourly_distribution": {},
        "date_range": {
            "from": date_from.isoformat() if date_from else None,
            "to": date_to.isoformat() if date_to else None,
        },
    }
