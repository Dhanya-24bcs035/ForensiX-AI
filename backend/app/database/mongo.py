from __future__ import annotations

from motor.motor_asyncio import AsyncIOMotorClient

from app.core.config import Settings


def connect(s: Settings):
    client = AsyncIOMotorClient(s.MONGODB_URI, serverSelectionTimeoutMS=4000)
    return client, client[s.MONGODB_DB]


async def ensure_indexes(db):
    await db.users.create_index("email", unique=True)
    await db.analyses.create_index([("user_id", 1), ("created_at", -1)])
    await db.reports.create_index([("user_id", 1), ("created_at", -1)])
