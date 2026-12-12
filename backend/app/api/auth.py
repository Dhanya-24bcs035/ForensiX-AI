from __future__ import annotations

from datetime import datetime, timezone
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from app.core.config import Settings, get_settings
from app.core.security import LoginLimiter, create_token, get_current_user, hash_password, verify_password
from app.schemas.schemas import LoginIn, RegisterIn, TokenOut, UserOut

router = APIRouter(prefix="/api/auth", tags=["auth"])
limiter = LoginLimiter()


def _user_out(u) -> UserOut:
    return UserOut(id=u["_id"], name=u["name"], email=u["email"])


@router.post("/register", response_model=TokenOut, status_code=201)
async def register(body: RegisterIn, request: Request, s: Settings = Depends(get_settings)):
    db = request.app.state.db
    email = body.email.lower()
    if await db.users.find_one({"email": email}):
        raise HTTPException(409, "An account with this email already exists.")
    user = {"_id": uuid.uuid4().hex, "name": body.name.strip(), "email": email,
            "password_hash": hash_password(body.password), "created_at": datetime.now(timezone.utc)}
    await db.users.insert_one(user)
    return TokenOut(access_token=create_token(user["_id"], s), user=_user_out(user))


@router.post("/login", response_model=TokenOut)
async def login(request: Request, s: Settings = Depends(get_settings)):
    """Accepts JSON {email,password} or an OAuth2 form (so Swagger's Authorize button works)."""
    ctype = request.headers.get("content-type", "")
    if "json" in ctype:
        body = LoginIn(**await request.json())
        email, password = body.email.lower(), body.password
    else:
        form = await request.form()
        email, password = str(form.get("username", "")).lower(), str(form.get("password", ""))
    key = f"{request.client.host if request.client else '?'}|{email}"
    limiter.check(key)
    user = await request.app.state.db.users.find_one({"email": email})
    if not user or not verify_password(password, user["password_hash"]):
        limiter.fail(key)
        raise HTTPException(401, "Incorrect email or password.")
    limiter.reset(key)
    return TokenOut(access_token=create_token(user["_id"], s), user=_user_out(user))


@router.get("/me", response_model=UserOut)
async def me(user=Depends(get_current_user)):
    return _user_out(user)
