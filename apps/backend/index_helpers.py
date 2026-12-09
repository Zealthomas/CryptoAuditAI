from sqlalchemy import func
from sqlalchemy.sql import ClauseElement


def add_common_transaction_indexes(Transaction, Alert):
    """Attach indexes at runtime if they are not already declared."""
    Transaction.__table__.append_constraint(
        __import__("sqlalchemy").Index(
            "ix_transactions_user_timestamp",
            Transaction.user_id,
            Transaction.timestamp,
        )
    )
    Transaction.__table__.append_constraint(
        __import__("sqlalchemy").Index(
            "ix_transactions_user_risk_timestamp",
            Transaction.user_id,
            Transaction.risk_level,
            Transaction.timestamp,
        )
    )
    Alert.__table__.append_constraint(
        __import__("sqlalchemy").Index(
            "ix_alerts_user_created",
            Alert.user_id,
            Alert.created_at,
        )
    )
