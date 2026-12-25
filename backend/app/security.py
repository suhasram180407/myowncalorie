"""Security-sensitive auth utilities. Configure JWT_SECRET before deployment."""
import hashlib
import hmac
import ipaddress
import os
import secrets
import socket
from functools import lru_cache
from datetime import datetime, timedelta, timezone
import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session
from .db import session
from .models import AuthRateEvent, User, RefreshToken

password_hasher = PasswordHash.recommended()
bearer = HTTPBearer(auto_error=False)
_SECRET = os.getenv("JWT_SECRET")
if not _SECRET:
    _SECRET = secrets.token_urlsafe(48)  # development only; restart invalidates tokens

def issue(user_id: int, kind: str, minutes: int = 30):
    jti = secrets.token_urlsafe(24)
    expiry = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    encoded = jwt.encode({"sub": str(user_id), "type": kind, "jti": jti, "exp": expiry}, _SECRET, algorithm="HS256")
    return encoded, jti, expiry

def decode(token: str, kind: str):
    try:
        data = jwt.decode(token, _SECRET, algorithms=["HS256"], options={"require": ["sub", "exp", "type", "jti"]})
        if data["type"] != kind:
            raise ValueError("wrong token type")
        return data
    except (jwt.PyJWTError, ValueError) as exc:
        raise HTTPException(401, "Invalid or expired token") from exc

def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(session)) -> User:
    if credentials is None:
        raise HTTPException(401, "Authentication required")
    data = decode(credentials.credentials, "access")
    user = db.get(User, int(data["sub"]))
    if user is None:
        raise HTTPException(401, "Unknown user")
    return user

def token_pair(db: Session, user: User):
    access, _, _ = issue(user.id, "access")
    refresh, jti, expiry = issue(user.id, "refresh", minutes=60 * 24 * 14)
    db.add(RefreshToken(user_id=user.id, jti=jti, expires_at=expiry))
    db.commit()
    return {"access_token": access, "refresh_token": refresh, "token_type": "bearer"}

@lru_cache(maxsize=1)
def trusted_proxy_ips() -> frozenset[str]:
    """Trust an explicitly configured reverse proxy, never arbitrary forwarded headers."""
    host = os.getenv("TRUSTED_PROXY_HOST", "").strip()
    if not host:
        return frozenset()
    try:
        return frozenset(info[4][0] for info in socket.getaddrinfo(host, None))
    except OSError:
        return frozenset()

def remote_identity(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if peer in trusted_proxy_ips():
        candidate = request.headers.get("x-real-ip", "")
        try:
            return str(ipaddress.ip_address(candidate))
        except ValueError:
            pass
    return peer

def rate_limit(db: Session, request: Request, kind: str, identity: str | None = None):
    """Persistent per-peer auth throttle; API errors contain no IP/email details.

    This is a best-effort single-transaction counter, not an atomic distributed
    abuse-control guarantee under concurrent PostgreSQL requests.
    """
    peer = remote_identity(request)
    limits = {
        "register": [("peer", peer, 30, 3600)],
        "login": [("peer", peer, 40, 900), ("account_peer", f"{identity or ''}:{peer}", 6, 900)],
        "refresh": [("peer", peer, 40, 900)],
    }
    if kind not in limits:
        raise ValueError("Unsupported rate-limit action")
    now = datetime.now(timezone.utc)
    # Expired rows carry no authentication history worth retaining.
    db.execute(delete(AuthRateEvent).where(AuthRateEvent.created_at < now - timedelta(hours=25)))
    keys: list[str] = []
    for scope, value, threshold, seconds in limits[kind]:
        raw = f"{kind}:{scope}:{value}".encode("utf-8")
        key = hmac.new(_SECRET.encode("utf-8"), raw, hashlib.sha256).hexdigest()
        count = db.scalar(select(func.count(AuthRateEvent.id)).where(AuthRateEvent.key_hash == key, AuthRateEvent.created_at >= now - timedelta(seconds=seconds)))
        if count >= threshold:
            db.commit()
            raise HTTPException(429, "Too many authentication requests; try again later", headers={"Retry-After": str(seconds)})
        keys.append(key)
    for key in keys:
        db.add(AuthRateEvent(key_hash=key, created_at=now))
    db.commit()
