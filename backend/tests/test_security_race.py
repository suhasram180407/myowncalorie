"""Stale-read token claim regression on SQLite; PostgreSQL concurrency still untested."""
from datetime import datetime, timedelta, timezone
from sqlalchemy import create_engine, update
from sqlalchemy.orm import Session
from backend.app.db import Base
from backend.app.models import RefreshToken, User


def test_atomic_conditional_refresh_claim_rejects_stale_reader(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'refresh_claim.sqlite').as_posix()}")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = User(email='stale@example.test', password_hash='synthetic-test-only')
        db.add(user)
        db.flush()
        token = RefreshToken(user_id=user.id, jti='synthetic-one-time-token',
                             expires_at=datetime.now(timezone.utc) + timedelta(days=1))
        db.add(token)
        db.commit()
        token_id = token.id
    with Session(engine) as first, Session(engine) as second:
        stale = second.get(RefreshToken, token_id)
        assert stale.revoked is False
        claimed = first.execute(update(RefreshToken).where(RefreshToken.id == token_id,
                            RefreshToken.revoked.is_(False)).values(revoked=True))
        assert claimed.rowcount == 1
        first.commit()
        # The second Session retains an old ORM object. Its conditional database
        # UPDATE must still see the persisted revocation and never claim twice.
        rejected = second.execute(update(RefreshToken).where(RefreshToken.id == token_id,
                             RefreshToken.revoked.is_(False)).values(revoked=True))
        assert rejected.rowcount == 0
        second.rollback()
    engine.dispose()
