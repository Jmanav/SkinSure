from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class HistoryRecord(BaseModel):
    record_id: str
    user_id: str
    created_at: str  # ISO 8601
    condition: str
    severity: str
    confidence: float
    degraded: bool = False
    image_key: str | None = None


class HistoryStore(Protocol):
    async def save(self, record: HistoryRecord, image_bytes: bytes | None = None) -> None: ...
    async def list_records(self, user_id: str, limit: int = 50) -> list[HistoryRecord]: ...
    async def delete_user_data(self, user_id: str) -> int: ...


class InMemoryHistoryStore:
    """Dict-backed store for tests — no AWS deps needed."""

    def __init__(self) -> None:
        self._records: dict[str, list[HistoryRecord]] = {}
        self._images: dict[str, bytes] = {}

    async def save(self, record: HistoryRecord, image_bytes: bytes | None = None) -> None:
        self._records.setdefault(record.user_id, []).insert(0, record)
        if image_bytes is not None:
            self._images[f"{record.user_id}/{record.record_id}.jpg"] = image_bytes

    async def list_records(self, user_id: str, limit: int = 50) -> list[HistoryRecord]:
        return self._records.get(user_id, [])[:limit]

    async def delete_user_data(self, user_id: str) -> int:
        records = self._records.pop(user_id, [])
        for r in records:
            self._images.pop(f"{r.user_id}/{r.record_id}.jpg", None)
        return len(records)


class DynamoDBHistoryStore:
    """Production store backed by DynamoDB (metadata) + S3 (images)."""

    def __init__(self, table_name: str, bucket_name: str, region: str = "ap-south-1") -> None:
        import boto3

        self._table_name = table_name
        self._bucket_name = bucket_name
        session = boto3.Session(region_name=region)
        self._ddb = session.resource("dynamodb").Table(table_name)
        self._s3 = session.client("s3")

    def _to_item(self, record: HistoryRecord) -> dict:
        item: dict = {
            "user_id": record.user_id,
            "sk": f"{record.created_at}#{record.record_id}",
            "record_id": record.record_id,
            "created_at": record.created_at,
            "condition": record.condition,
            "severity": record.severity,
            "confidence": str(record.confidence),
            "degraded": record.degraded,
        }
        if record.image_key:
            item["image_key"] = record.image_key
        return item

    def _from_item(self, item: dict) -> HistoryRecord:
        return HistoryRecord(
            record_id=item["record_id"],
            user_id=item["user_id"],
            created_at=item["created_at"],
            condition=item["condition"],
            severity=item["severity"],
            confidence=float(item["confidence"]),
            degraded=item.get("degraded", False),
            image_key=item.get("image_key"),
        )

    def _sync_save(self, record: HistoryRecord, image_bytes: bytes | None) -> None:
        self._ddb.put_item(Item=self._to_item(record))
        if image_bytes is not None:
            key = f"{record.user_id}/{record.record_id}.jpg"
            self._s3.put_object(
                Bucket=self._bucket_name,
                Key=key,
                Body=image_bytes,
                ContentType="image/jpeg",
                ServerSideEncryption="AES256",
            )

    async def save(self, record: HistoryRecord, image_bytes: bytes | None = None) -> None:
        await asyncio.to_thread(self._sync_save, record, image_bytes)

    def _sync_list(self, user_id: str, limit: int) -> list[HistoryRecord]:
        resp = self._ddb.query(
            KeyConditionExpression="user_id = :uid",
            ExpressionAttributeValues={":uid": user_id},
            ScanIndexForward=False,
            Limit=limit,
        )
        return [self._from_item(item) for item in resp.get("Items", [])]

    async def list_records(self, user_id: str, limit: int = 50) -> list[HistoryRecord]:
        return await asyncio.to_thread(self._sync_list, user_id, limit)

    def _sync_delete(self, user_id: str) -> int:
        records: list[dict] = []
        kwargs: dict = {
            "KeyConditionExpression": "user_id = :uid",
            "ExpressionAttributeValues": {":uid": user_id},
            "ProjectionExpression": "user_id, sk, record_id",
        }
        while True:
            resp = self._ddb.query(**kwargs)
            records.extend(resp.get("Items", []))
            if "LastEvaluatedKey" not in resp:
                break
            kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]

        if not records:
            return 0

        # Delete DynamoDB items in batches of 25
        ddb_resource = self._ddb.meta.client
        for i in range(0, len(records), 25):
            batch = records[i : i + 25]
            ddb_resource.batch_write_item(
                RequestItems={
                    self._table_name: [
                        {"DeleteRequest": {"Key": {"user_id": r["user_id"], "sk": r["sk"]}}}
                        for r in batch
                    ]
                }
            )

        # Delete S3 objects
        s3_keys = [{"Key": f"{user_id}/{r['record_id']}.jpg"} for r in records]
        if s3_keys:
            self._s3.delete_objects(
                Bucket=self._bucket_name,
                Delete={"Objects": s3_keys, "Quiet": True},
            )

        return len(records)

    async def delete_user_data(self, user_id: str) -> int:
        return await asyncio.to_thread(self._sync_delete, user_id)
