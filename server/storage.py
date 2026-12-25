"""The data key lives outside Postgres. Use different keys per environment."""

from sqlalchemy.orm import deferred

import hashlib, hmac, os, secrets, time, uuid
from sqlalchemy import (
    Column,
    String,
    LargeBinary,
    Integer,
    ForeignKey,
    BigInteger,
    create_engine,
    event,
    delete,
    select,
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.engine import make_url
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import HTTPException

LOCAL = os.getenv("RR_MODE") == "local"
ORIGIN = os.environ["APP_ORIGIN"].rstrip("/")
EDGE = os.environ["EDGE_SECRET"]
DATA = bytes.fromhex(os.environ["DATA_KEY"])
PEPPER = bytes.fromhex(os.environ["AUTH_KEY"])
if (
    len(DATA) != 32
    or len(PEPPER) != 32
    or DATA == PEPPER
    or len(EDGE) < 32
    or EDGE.lower() in (DATA.hex(), PEPPER.hex())
):
    raise RuntimeError("Supply independent 32-byte keys and an edge secret")
url = make_url(os.environ["DATABASE_URL"])
if url.get_backend_name() in ("postgresql", "postgres"):
    url = url.set(drivername="postgresql+psycopg")
elif not LOCAL or url.get_backend_name() != "sqlite":
    raise RuntimeError("PostgreSQL required outside local development")
if not LOCAL and (
    not ORIGIN.startswith("https://") or url.query.get("sslmode") != "verify-full"
):
    raise RuntimeError("Use HTTPS and sslmode=verify-full with sslrootcert=system")
if LOCAL and ORIGIN != "http://localhost:8787":
    raise RuntimeError("Local mode must use localhost:8787")
engine = create_engine(
    url,
    pool_pre_ping=True,
    hide_parameters=True,
    **(
        {"connect_args": {"check_same_thread": False}}
        if LOCAL and url.drivername == "sqlite"
        else {"pool_size": 4, "max_overflow": 2, "pool_timeout": 10}
    ),
)
if engine.dialect.name == "sqlite":

    @event.listens_for(engine, "connect")
    def enable_fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")


Session = sessionmaker(engine, expire_on_commit=False)


def now():
    return int(time.time())


def uid():
    return str(uuid.uuid4())


def mac(kind, value):
    return hmac.new(PEPPER, (kind + "\0" + value).encode(), hashlib.sha256).hexdigest()


def encrypt(data, label):
    iv = secrets.token_bytes(12)
    return iv + AESGCM(DATA).encrypt(iv, data, label.encode())


def decrypt(data, label):
    return AESGCM(DATA).decrypt(data[:12], data[12:], label.encode())


class Base(DeclarativeBase):
    pass


class Account(Base):
    __tablename__ = "rr_accounts"
    id = Column(String, primary_key=True, default=uid)
    # Keep the original SQL column for upgrades. HMAC namespaces separate identities.
    identity_id = Column("email_id", String, unique=True, nullable=False)
    alias = Column(LargeBinary, nullable=False)
    credential = Column(String, unique=True)
    public_key = Column(LargeBinary)
    counter = Column(Integer, default=0)
    created = Column(BigInteger, default=now)


class Authenticator(Base):
    """Additive table, so older accounts are never matched by a new username."""

    __tablename__ = "rr_authenticators"
    owner = Column(
        String, ForeignKey("rr_accounts.id", ondelete="CASCADE"), primary_key=True
    )
    password_hash = Column(String, nullable=False)
    seed = Column(LargeBinary, nullable=False)
    last_step = Column(BigInteger, nullable=False)
    recovery = Column(String, nullable=False)


class Flow(Base):
    __tablename__ = "rr_auth_flows"
    id = Column(String, primary_key=True)
    # Keep the original SQL column for upgrades. HMAC namespaces separate identities.
    identity_id = Column("email_id", String, unique=True, nullable=False)
    alias = Column(LargeBinary, nullable=False)
    proof = Column(String)
    challenge = Column(LargeBinary)
    attempts = Column(Integer, nullable=False, default=0)
    expires = Column(BigInteger, index=True, nullable=False)


class Login(Base):
    __tablename__ = "rr_sessions"
    id = Column(String, primary_key=True)
    owner = Column(
        String,
        ForeignKey("rr_accounts.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    created = Column(BigInteger, default=now)
    expires = Column(BigInteger, index=True, nullable=False)
    challenge = Column(LargeBinary)
    operation = Column(String)
    until = Column(BigInteger)


class Limit(Base):
    __tablename__ = "rr_limits"
    id = Column(String, primary_key=True)
    count = Column(Integer, nullable=False)
    expires = Column(BigInteger, nullable=False, index=True)


class Resume(Base):
    __tablename__ = "rr_resumes"
    id = Column(String, primary_key=True)
    owner = Column(
        String,
        ForeignKey("rr_accounts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    label = Column(LargeBinary, nullable=False)
    text = deferred(Column(LargeBinary, nullable=False))
    original = deferred(Column(LargeBinary, nullable=False))
    size = Column(Integer, nullable=False)
    created = Column(BigInteger, default=now)
    expires = Column(BigInteger, index=True, nullable=False)


def clean(db):
    for model in (Flow, Login, Limit, Resume):
        db.execute(
            delete(model)
            .where(
                model.id.in_(select(model.id).where(model.expires <= now()).limit(200))
            )
            .execution_options(synchronize_session=False)
        )


def throttle(key, maximum, window):
    """Count attempts in a separate atomic transaction, including failed attempts."""
    from sqlalchemy.dialects.postgresql import insert

    if engine.dialect.name == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    bucket = now() // window
    with Session.begin() as db:
        q = insert(Limit).values(
            id=mac("limit", f"{key}:{window}:{bucket}"),
            count=1,
            expires=(bucket + 1) * window,
        )
        value = db.scalar(
            q.on_conflict_do_update(
                index_elements=[Limit.id], set_={"count": Limit.count + 1}
            ).returning(Limit.count)
        )
    if value > maximum:
        raise HTTPException(429, "Too many requests. Please wait before trying again.")
