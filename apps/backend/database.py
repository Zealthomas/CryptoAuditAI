"""Database setup and performance migrations for CryptoAuditAI."""

import logging
import base64
import time
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import declarative_base
from sqlalchemy import text
from cryptography.fernet import Fernet, InvalidToken
from config import settings

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

Base = declarative_base()

engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,
    future=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
    class_=AsyncSession,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception as exc:
            await session.rollback()
            logger.error("Database session rollback due to: %s", exc)
            raise
        finally:
            await session.close()


def get_cipher() -> Fernet:
    key = settings.ENCRYPTION_KEY.get_secret_value()
    if len(key) != 32:
        raise ValueError("ENCRYPTION_KEY must be 32 bytes long")
    key_b64 = base64.urlsafe_b64encode(key.encode())
    return Fernet(key_b64)


def encrypt_api_key(api_key: str) -> str:
    return get_cipher().encrypt(api_key.encode()).decode()


def decrypt_api_key(encrypted_key: str) -> str:
    try:
        return get_cipher().decrypt(encrypted_key.encode()).decode()
    except InvalidToken:
        raise ValueError("Invalid encryption key or corrupted data")


async def init_db():
    from models import User, Wallet, Exchange, Transaction, AuditReport, Alert

    start = time.time()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_transactions_user_timestamp ON transactions (user_id, timestamp)"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_transactions_user_risk_timestamp ON transactions (user_id, risk_level, timestamp)"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_alerts_user_created ON alerts (user_id, created_at)"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_alerts_user_resolved_created ON alerts (user_id, is_resolved, created_at)"))
    logger.info("Database initialized and performance indexes created in %.2fs", time.time() - start)


async def test_connection() -> bool:
    try:
        async with engine.begin() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.error("Database connection failed: %s", exc)
        return False


async def reset_database():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await init_db()


async def create_table_dynamically(table_class):
    async with engine.begin() as conn:
        await conn.run_sync(table_class.metadata.create_all)
