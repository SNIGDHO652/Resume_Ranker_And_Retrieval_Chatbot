"""Owner-scoped encrypted originals, derived text and evidence queries."""

import base64, binascii, os, re
from uuid import UUID
from fastapi import APIRouter, Request, HTTPException, Response
from sqlalchemy import select, delete, func
from sqlalchemy.orm import undefer
from pydantic import BaseModel, Field, FiniteFloat
from .storage import Session, Resume, encrypt, decrypt, now, uid, throttle
from .auth import authenticated
from .agent import passages, score, answer

router = APIRouter()
MB = 1024 * 1024
DAYS = int(os.getenv("RETENTION_DAYS", "30"))
if not 1 <= DAYS <= 365:
    raise ValueError("Invalid retention")


def label(r, part):
    return f"{r.owner}:{r.id}:{part}"


def owned(user):
    return (Resume.owner == user.id, Resume.expires > now())


def meta(r):
    return dict(
        id=r.id,
        name=decrypt(r.label, label(r, "name")).decode(),
        size=r.size,
        expires=r.expires,
    )


def contents(r):
    return decrypt(r.text, label(r, "text")).decode()


class Upload(BaseModel):
    name: str = Field(min_length=1, max_length=240)
    text: str = Field(min_length=1, max_length=100000)
    data: str = Field(max_length=11184812)
    pdf: bool


@router.post("/resumes")
def save(body: Upload, request: Request):
    with Session.begin() as db:
        _, user = authenticated(request, db)
        if request.headers.get("x-review-owner") != user.id:
            raise HTTPException(409, "Account changed. Reopen the review.")
        try:
            raw = base64.b64decode(body.data, validate=True)
        except binascii.Error:
            raise HTTPException(400, "Invalid file.")
        if (
            not raw
            or len(raw) > 8 * MB
            or (body.pdf and not raw.startswith(b"%PDF-"))
            or (not body.pdf and b"\x00" in raw)
        ):
            raise HTTPException(400, "Choose a text PDF or TXT file under 8 MB.")
        if (
            not body.text.strip()
            or not body.name.strip()
            or re.search(r"[\x00-\x1f/\\]", body.name)
        ):
            raise HTTPException(400, "Invalid name or empty document.")
        if (
            not body.pdf
            and raw.decode("utf-8-sig", errors="replace").strip() != body.text.strip()
        ):
            raise HTTPException(400, "TXT content does not match.")
        if body.text.count("\f") >= 25:
            raise HTTPException(400, "Maximum 25 pages.")
        for i, _ in enumerate(passages(body.text)):
            if i >= 5000:
                raise HTTPException(400, "Too many passages.")
        db.execute(
            delete(Resume).where(Resume.owner == user.id, Resume.expires <= now())
        )
        count, total = db.execute(
            select(func.count(), func.sum(Resume.size)).where(*owned(user))
        ).one()
        if count >= 100 or (total or 0) + len(raw) > 64 * MB:
            raise HTTPException(
                409,
                "Saved resume limit reached (100 files or 64 MB). Remove older files in Saved resumes.",
            )
        r = Resume(id=uid(), owner=user.id, size=len(raw), expires=now() + DAYS * 86400)
        r.label = encrypt(body.name.encode(), label(r, "name"))
        r.text = encrypt(body.text.encode(), label(r, "text"))
        r.original = encrypt((b"P" if body.pdf else b"T") + raw, label(r, "file"))
        db.add(r)
        return meta(r)


@router.get("/resumes")
def listing(request: Request):
    with Session.begin() as db:
        _, user = authenticated(request, db)
        return {
            "items": [
                meta(r)
                for r in db.scalars(
                    select(Resume).where(*owned(user)).order_by(Resume.created.desc())
                )
            ],
            "days": DAYS,
        }


def one(db, user, id):
    r = db.scalar(select(Resume).where(*owned(user), Resume.id == str(id)))
    if not r:
        raise HTTPException(404, "No such resume.")
    return r


@router.get("/resumes/{id}")
def read(id: UUID, request: Request):
    with Session.begin() as db:
        _, user = authenticated(request, db)
        r = one(db, user, id)
        return {**meta(r), "text": contents(r)}


@router.get("/resumes/{id}/original")
def download(id: UUID, request: Request):
    with Session.begin() as db:
        _, user = authenticated(request, db)
        r = one(db, user, id)
        raw = decrypt(r.original, label(r, "file"))
        ext = "pdf" if raw[:1] == b"P" else "txt"
        return Response(
            raw[1:],
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="resume-{id}.{ext}"'
            },
        )


@router.post("/resumes/{id}/delete")
def erase(id: UUID, request: Request):
    with Session.begin() as db:
        _, user = authenticated(request, db)
        db.delete(one(db, user, id))
    return {"deleted": True}


class Scope(BaseModel):
    ids: list[UUID] = Field(min_length=1, max_length=40)


class Rank(Scope):
    role: str = Field(min_length=1, max_length=6000)
    weights: list[FiniteFloat] | None = None
    semantic: dict[str, FiniteFloat] = Field(default_factory=dict, max_length=40)


class Ask(Scope):
    question: str = Field(min_length=1, max_length=500)
    semantic: dict[str, list[FiniteFloat]] = Field(default_factory=dict, max_length=40)


def documents(req, ids):
    throttle("ai:" + req.headers.get("x-rr-ip", "local"), 60, 60)
    with Session.begin() as db:
        _, user = authenticated(req, db)
        found = db.scalars(
            select(Resume)
            .options(undefer(Resume.text))
            .where(*owned(user), Resume.id.in_([str(id) for id in ids]))
        )
        batch = {r.id: r for r in found}
        if len(batch) != len(ids):
            raise HTTPException(
                404, "Document missing, expired or outside this account."
            )
        docs = []
        total = 0
        for id in ids:
            r = batch[str(id)]
            rows = list(passages(contents(r)))
            total += len(rows)
            if total > 5000:
                raise HTTPException(413, "Use at most 5,000 passages.")
            docs.append(dict(id=r.id, name=meta(r)["name"], rows=rows))
        return docs


@router.post("/rank")
def rank(body: Rank, request: Request):
    docs = documents(request, body.ids)
    try:
        return {"ranked": score(docs, body.role, body.semantic, body.weights)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/ask")
def ask(body: Ask, request: Request):
    if any(abs(x) > 1.001 for a in body.semantic.values() for x in a):
        raise HTTPException(400, "Invalid similarity.")
    return answer(documents(request, body.ids), body.question, body.semantic)
