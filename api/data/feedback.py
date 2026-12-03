from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class FeedbackRecord(BaseModel):
    feedback_id: str
    request_id: str
    user_id: str
    rating: str  # "up" or "down"
    comment: str = ""
    created_at: str
    version: str = ""  # git_sha or app version


class FeedbackStore(Protocol):
    async def save(self, record: FeedbackRecord) -> None: ...


class InMemoryFeedbackStore:
    def __init__(self) -> None:
        self._records: list[FeedbackRecord] = []

    async def save(self, record: FeedbackRecord) -> None:
        self._records.append(record)


class DynamoDBFeedbackStore:
    def __init__(self, table_name: str, region: str = "ap-south-1") -> None:
        import boto3

        self._table = boto3.Session(region_name=region).resource("dynamodb").Table(table_name)

    def _sync_save(self, record: FeedbackRecord) -> None:
        self._table.put_item(
            Item={
                "request_id": record.request_id,
                "feedback_id": record.feedback_id,
                "user_id": record.user_id,
                "rating": record.rating,
                "comment": record.comment,
                "created_at": record.created_at,
                "version": record.version,
            }
        )

    async def save(self, record: FeedbackRecord) -> None:
        await asyncio.to_thread(self._sync_save, record)
