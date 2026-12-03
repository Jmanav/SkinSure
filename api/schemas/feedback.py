from __future__ import annotations

from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., description="The X-Request-ID of the screening to give feedback on")
    rating: str = Field(..., pattern="^(up|down)$", description="Thumbs up or down")
    comment: str = Field("", max_length=1000, description="Optional comment")


class FeedbackResponse(BaseModel):
    stored: bool = True
    request_id: str
