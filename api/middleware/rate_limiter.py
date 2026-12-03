from __future__ import annotations

import abc
import logging
from datetime import date, timezone, datetime
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_CONFIG_PATH = "configs/app.yaml"


def _load_limits() -> dict[str, int]:
    with open(_CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    limits = cfg.get("rate_limits", {})
    return {
        "screenings_per_user_per_day": limits.get("screenings_per_user_per_day", 5),
        "claude_calls_per_day": limits.get("claude_calls_per_day", 200),
    }


class RateLimiter(abc.ABC):
    """Interface for rate limiting."""

    def __init__(self) -> None:
        self.limits = _load_limits()

    @abc.abstractmethod
    async def check_user_limit(self, user_id: str) -> bool:
        """Return True if the user is under the daily screening limit."""

    @abc.abstractmethod
    async def check_global_claude_limit(self) -> bool:
        """Return True if under the daily Claude call limit."""

    @abc.abstractmethod
    async def increment_user(self, user_id: str) -> None:
        """Increment the user's daily screening count."""

    @abc.abstractmethod
    async def increment_claude(self) -> None:
        """Increment the global daily Claude call count."""


class InMemoryRateLimiter(RateLimiter):
    """Dict-backed rate limiter that resets daily. Suitable for single-instance and tests."""

    def __init__(self) -> None:
        super().__init__()
        self._user_counts: dict[str, int] = {}
        self._claude_count: int = 0
        self._current_date: str = self._today()

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _maybe_reset(self) -> None:
        today = self._today()
        if today != self._current_date:
            self._user_counts.clear()
            self._claude_count = 0
            self._current_date = today

    def _user_key(self, user_id: str) -> str:
        return user_id

    async def check_user_limit(self, user_id: str) -> bool:
        self._maybe_reset()
        return self._user_counts.get(self._user_key(user_id), 0) < self.limits["screenings_per_user_per_day"]

    async def check_global_claude_limit(self) -> bool:
        self._maybe_reset()
        return self._claude_count < self.limits["claude_calls_per_day"]

    async def increment_user(self, user_id: str) -> None:
        self._maybe_reset()
        key = self._user_key(user_id)
        self._user_counts[key] = self._user_counts.get(key, 0) + 1

    async def increment_claude(self) -> None:
        self._maybe_reset()
        self._claude_count += 1


class DynamoDBRateLimiter(RateLimiter):
    """DynamoDB-backed rate limiter with TTL-based daily reset."""

    def __init__(self, table_name: str = "skinsure-rate-limits", *, boto3_resource: Any = None) -> None:
        super().__init__()
        if boto3_resource is not None:
            self._table = boto3_resource.Table(table_name)
        else:
            import boto3
            dynamodb = boto3.resource("dynamodb", region_name="ap-south-1")
            self._table = dynamodb.Table(table_name)

    def _today(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _ttl(self) -> int:
        """Midnight tomorrow UTC + 1 hour buffer."""
        from datetime import timedelta
        tomorrow = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1, hours=1)
        return int(tomorrow.timestamp())

    async def _get_count(self, pk: str) -> int:
        import asyncio
        resp = await asyncio.to_thread(
            self._table.get_item,
            Key={"pk": pk},
        )
        item = resp.get("Item")
        return int(item["count"]) if item else 0

    async def _increment(self, pk: str) -> int:
        import asyncio
        resp = await asyncio.to_thread(
            self._table.update_item,
            Key={"pk": pk},
            UpdateExpression="SET #c = if_not_exists(#c, :zero) + :one, #ttl = :ttl",
            ExpressionAttributeNames={"#c": "count", "#ttl": "ttl"},
            ExpressionAttributeValues={":zero": 0, ":one": 1, ":ttl": self._ttl()},
            ReturnValues="UPDATED_NEW",
        )
        return int(resp["Attributes"]["count"])

    async def check_user_limit(self, user_id: str) -> bool:
        count = await self._get_count(f"user#{user_id}#date#{self._today()}")
        return count < self.limits["screenings_per_user_per_day"]

    async def check_global_claude_limit(self) -> bool:
        count = await self._get_count(f"global#claude#date#{self._today()}")
        return count < self.limits["claude_calls_per_day"]

    async def increment_user(self, user_id: str) -> None:
        await self._increment(f"user#{user_id}#date#{self._today()}")

    async def increment_claude(self) -> None:
        await self._increment(f"global#claude#date#{self._today()}")
