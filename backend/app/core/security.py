from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext

from app.core.config import Settings, get_settings

pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2 = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


def hash_password(p: str) -> str:
    return pwd_ctx.hash(p)


def verify_password(p: str, h: str) -> bool:
    return pwd_ctx.verify(p, h)


def create_token(user_id: str, s: Settings) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=s.ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode({"sub": user_id, "exp": exp}, s.JWT_SECRET, algorithm=s.JWT_ALGORITHM)


async def get_current_user(request: Request, token: str = Depends(oauth2), s: Settings = Depends(get_settings)):
    err = HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token", headers={"WWW-Authenticate": "Bearer"})
    try:
        uid = jwt.decode(token, s.JWT_SECRET, algorithms=[s.JWT_ALGORITHM]).get("sub")
    except JWTError:
        raise err
    user = await request.app.state.db.users.find_one({"_id": uid}) if uid else None
    if not user:
        raise err
    return user


class LoginLimiter:
    """In-memory brute-force guard: max `limit` failures per key per `window` seconds.
    (Single-process only. Use Redis or a gateway rate limiter in a multi-instance deployment.)"""

    def __init__(self, limit=5, window=300):
        self.limit, self.window, self.fails = limit, window, {}

    def _prune(self, key):
        now = time.time()
        self.fails[key] = [t for t in self.fails.get(key, []) if now - t < self.window]
        return self.fails[key]

    def check(self, key):
        if len(self._prune(key)) >= self.limit:
            raise HTTPException(429, "Too many failed attempts. Try again in a few minutes.")

    def fail(self, key):
        self._prune(key).append(time.time())

    def reset(self, key):
        self.fails.pop(key, None)
