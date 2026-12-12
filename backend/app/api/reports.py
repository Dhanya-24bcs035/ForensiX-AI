from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.security import get_current_user
from app.services.report import build_pdf, load_eval
from app.services.storage import Storage

router = APIRouter(prefix="/api/reports", tags=["reports"])


class ReportIn(BaseModel):
    analysis_id: str


@router.post("", status_code=201)
async def create_report(body: ReportIn, request: Request, user=Depends(get_current_user), s: Settings = Depends(get_settings)):
    db = request.app.state.db
    a = await db.analyses.find_one({"_id": body.analysis_id, "user_id": user["_id"]})
    if not a:
        raise HTTPException(404, "Analysis not found.")
    rid = uuid.uuid4().hex[:12].upper()
    d = Storage(s.path(s.STORAGE_DIR)).dir(user["_id"], a["_id"])
    files = {k: d / ("upload.bin" if k == "upload" else f"{k}.png") for k in ("upload", "overlay", "mask", "gradcam")}
    # ReportLab needs an image extension: copy the upload to a temp name with the right suffix
    tmp = d / ("upload_for_report." + ("jpg" if a["image"]["format"] == "JPEG" else "png"))
    tmp.write_bytes(files["upload"].read_bytes()); files["upload"] = tmp
    out = s.path(s.REPORTS_DIR) / user["_id"] / f"{rid}.pdf"
    try:
        await run_in_threadpool(build_pdf, out, rid, a, files, load_eval(s.path(s.MODEL_CHECKPOINT)))
    finally:
        tmp.unlink(missing_ok=True)
    rel = f"{user['_id']}/{rid}.pdf"  # relative to REPORTS_DIR
    doc = {"_id": rid, "analysis_id": a["_id"], "user_id": user["_id"], "path": rel, "filename": a["filename"],
           "created_at": datetime.now(timezone.utc)}
    await db.reports.insert_one(doc)
    return {"id": rid, "analysis_id": a["_id"], "created_at": doc["created_at"]}


@router.get("")
async def list_reports(request: Request, user=Depends(get_current_user)):
    rs = await request.app.state.db.reports.find({"user_id": user["_id"]}).sort("created_at", -1).to_list(200)
    return [{"id": r["_id"], "analysis_id": r["analysis_id"], "filename": r.get("filename"), "created_at": r["created_at"]} for r in rs]


@router.get("/{rid}")
async def download(rid: str, request: Request, user=Depends(get_current_user), s: Settings = Depends(get_settings)):
    r = await request.app.state.db.reports.find_one({"_id": rid, "user_id": user["_id"]})
    p = s.path(s.REPORTS_DIR) / r["path"] if r else None
    if not r or not p.exists():
        raise HTTPException(404, "Report not found.")
    return FileResponse(p, media_type="application/pdf", filename=f"forensix-report-{rid}.pdf")
