from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, EmailStr, Field


class RegisterIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(max_length=128)


class UserOut(BaseModel):
    id: str
    name: str
    email: EmailStr


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class AnalysisOut(BaseModel):
    id: str
    filename: str
    result: str  # authentic | forged
    forged_probability: float
    confidence: float
    category: Optional[str] = None
    category_probs: dict[str, float]
    forged_area_pct: float
    processing_ms: float
    created_at: datetime
    image: dict
    model: dict
    files: list[str]
    disclaimer: str
    category_note: str


class ReportOut(BaseModel):
    id: str
    analysis_id: str
    created_at: datetime
