from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.core.security import get_current_user
from app.services.report import DISCLAIMER
from app.services.storage import Storage, clean_filename, read_and_validate

router = APIRouter(prefix="/api", tags=["analysis"])
KINDS = {"upload", "mask", "overlay", "heatmap", "gradcam", "residual"}
CATEGORY_NOTE = ("Categories predicted: splicing and copy-move. Object removal is not supported because no reliably "
                 "labelled training data was used for it.")


def serialize(a: dict) -> dict:
    return dict(id=a["_id"], filename=a["filename"], result=a["result"], forged_probability=a["forged_probability"],
                confidence=a["confidence"], category=a.get("category"), category_probs=a["category_probs"],
                forged_area_pct=a["forged_area_pct"], processing_ms=a["processing_ms"], created_at=a["created_at"],
                image=a["image"], model=a["model"], files=sorted(a["files"]), disclaimer=DISCLAIMER,
                category_note=CATEGORY_NOTE)


def storage(s: Settings) -> Storage:
    return Storage(s.path(s.STORAGE_DIR))


@router.post("/analyze", status_code=201)
async def analyze(request: Request, file: UploadFile = File(...), user=Depends(get_current_user),
                  s: Settings = Depends(get_settings)):
    svc = request.app.state.inference
    if not svc.ready:
        raise HTTPException(503, svc.error or "Model is not available. Train a model and restart the backend.")
    data, fmt, w, h = await read_and_validate(file, s.MAX_UPLOAD_MB, s.MAX_IMAGE_PIXELS)
    try:
        res = await run_in_threadpool(svc.analyze, data)
    except Exception:
        raise HTTPException(500, "Analysis failed. The image could not be processed.")
    aid = uuid.uuid4().hex
    d = storage(s).dir(user["_id"], aid)
    (d / "upload.bin").write_bytes(data)
    for k, b in res.pop("images").items():
        (d / f"{k}.png").write_bytes(b)
    doc = dict(_id=aid, user_id=user["_id"], filename=clean_filename(file.filename), created_at=datetime.now(timezone.utc),
               image=dict(format=fmt, width=w, height=h, size_bytes=len(data)),
               files=sorted(KINDS), **res)
    await request.app.state.db.analyses.insert_one(doc)
    return serialize(doc)


@router.get("/history")
async def history(request: Request, q: str = Query("", max_length=80), result: str | None = Query(None, pattern="^(authentic|forged)$"),
                  category: str | None = Query(None, pattern="^(splicing|copy_move)$"), skip: int = Query(0, ge=0),
                  limit: int = Query(50, ge=1, le=200), user=Depends(get_current_user)):
    flt: dict = {"user_id": user["_id"]}
    if q:
        flt["filename"] = {"$regex": re.escape(q), "$options": "i"}
    if result:
        flt["result"] = result
    if category:
        flt["category"] = category
    db = request.app.state.db
    total = await db.analyses.count_documents(flt)
    items = await db.analyses.find(flt).sort("created_at", -1).skip(skip).limit(limit).to_list(limit)
    return {"total": total, "items": [serialize(a) for a in items]}


async def _own(request: Request, aid: str, user):
    a = await request.app.state.db.analyses.find_one({"_id": aid, "user_id": user["_id"]})
    if not a:
        raise HTTPException(404, "Analysis not found.")
    return a


@router.get("/history/{aid}")
async def get_one(aid: str, request: Request, user=Depends(get_current_user)):
    return serialize(await _own(request, aid, user))


@router.get("/history/{aid}/files/{kind}")
async def get_file(aid: str, kind: str, request: Request, user=Depends(get_current_user), s: Settings = Depends(get_settings)):
    if kind not in KINDS:
        raise HTTPException(404, "Unknown file.")
    a = await _own(request, aid, user)
    p = storage(s).dir(user["_id"], a["_id"]) / ("upload.bin" if kind == "upload" else f"{kind}.png")
    if not p.exists():
        raise HTTPException(404, "File not found.")
    mt = "image/png" if kind != "upload" else ("image/jpeg" if a["image"]["format"] == "JPEG" else "image/png")
    return FileResponse(p, media_type=mt, headers={"Cache-Control": "private, max-age=300", "X-Content-Type-Options": "nosniff"})


@router.delete("/history/{aid}", status_code=204)
async def delete_one(aid: str, request: Request, user=Depends(get_current_user), s: Settings = Depends(get_settings)):
    a = await _own(request, aid, user)
    db = request.app.state.db
    for r in await db.reports.find({"analysis_id": aid, "user_id": user["_id"]}).to_list(500):
        p = s.path(s.REPORTS_DIR) / r["path"]
        if p.exists():
            p.unlink()
    await db.reports.delete_many({"analysis_id": aid, "user_id": user["_id"]})
    await db.analyses.delete_one({"_id": aid})
    storage(s).delete_analysis(user["_id"], aid)
