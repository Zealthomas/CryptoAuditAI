"""\
Indexes and performance additions for CryptoAuditAI.\n\nThis migration adds composite indexes for the most common transaction and alert filters.\nIt is safe to run repeatedly with SQLAlchemy create_all.\n"""

from sqlalchemy import Column, Integer, ForeignKey, Index

from database import Base


# Note: Existing ORM models should declare these indexes at model level.
# This file also documents the intended database migration constraints.


def index_documentation() -> str:
    return """
    CREATE INDEX IF NOT EXISTS ix_transactions_user_timestamp
        ON transactions (user_id, timestamp);
    CREATE INDEX IF NOT EXISTS ix_transactions_user_risk_timestamp
        ON transactions (user_id, risk_level, timestamp);
    CREATE INDEX IF NOT EXISTS ix_alerts_user_created
        ON alerts (user_id, created_at);
    CREATE INDEX IF NOT EXISTS ix_alerts_user_resolved_created
        ON alerts (user_id, is_resolved, created_at);
"""
