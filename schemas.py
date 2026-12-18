"""Pydantic 모델과 LLM 에 넘길 JSON 스키마."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# 분류 라벨. 나중에 값을 추가하면 된다(Group.label 의 Literal 도 함께 수정).
LABELS: list[str] = ["schedule"]


class ChatMessage(BaseModel):
    id: str
    sender: str
    ts: str
    text: str
    original_text: str | None = None
    translated_text: str | None = None
    target_lang: str | None = None


# ---------------------------------------------------------------- PC1 분류


class Group(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: Literal["schedule"]
    message_ids: list[str] = Field(min_length=1)
    evidence: str = ""


class ClassifyResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    has_event: bool
    groups: list[Group] = Field(default_factory=list)


def classify_schema(message_ids: list[str]) -> dict:
    """context + messages 의 실제 ID 를 enum 으로 넣은 동적 스키마."""
    return {
        "type": "object",
        "properties": {
            "has_event": {"type": "boolean"},
            "groups": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "enum": list(LABELS)},
                        "message_ids": {
                            "type": "array",
                            "items": {"type": "string", "enum": list(message_ids)},
                            "minItems": 1,
                        },
                        "evidence": {"type": "string"},
                    },
                    "required": ["label", "message_ids", "evidence"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["has_event", "groups"],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------- PC2 추출


class ExtractResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    is_event: bool
    title: str | None = None
    date: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    location: str | None = None
    raw_time_text: str | None = None


_NULLABLE_STR = {"type": ["string", "null"]}

EXTRACT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "is_event": {"type": "boolean"},
        "title": _NULLABLE_STR,
        "date": _NULLABLE_STR,
        "start_time": _NULLABLE_STR,
        "end_time": _NULLABLE_STR,
        "location": _NULLABLE_STR,
        "raw_time_text": _NULLABLE_STR,
    },
    "required": [
        "is_event",
        "title",
        "date",
        "start_time",
        "end_time",
        "location",
        "raw_time_text",
    ],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- PC2 비일정(task/decision/issue) 2차 검증


class VerifyActionResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    is_valid: bool
    label: Literal["chat", "task", "decision", "issue"]
    reason: str = ""


VERIFY_ACTION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "is_valid": {"type": "boolean"},
        "label": {"type": "string", "enum": ["chat", "task", "decision", "issue"]},
        "reason": {"type": "string"},
    },
    "required": ["is_valid", "label", "reason"],
    "additionalProperties": False,
}
