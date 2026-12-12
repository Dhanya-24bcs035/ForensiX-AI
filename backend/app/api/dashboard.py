from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request

from app.core.config import Settings, get_settings
from app.core.security import get_current_user

router = APIRouter(prefix="/api", tags=["dashboard"])


def _read(p):
    return json.loads(p.read_text()) if p.exists() else None


@router.get("/dashboard/stats")
async def stats(request: Request, user=Depends(get_current_user)):
    docs = await request.app.state.db.analyses.find({"user_id": user["_id"]}).sort("created_at", -1).to_list(5000)
    svc = request.app.state.inference
    cats = Counter(d.get("category") for d in docs if d["result"] == "forged")
    since = datetime.now(timezone.utc).date() - timedelta(days=13)
    days = {(since + timedelta(days=i)).isoformat(): {"authentic": 0, "forged": 0} for i in range(14)}
    for d in docs:
        k = d["created_at"].date().isoformat()
        if k in days:
            days[k][d["result"]] += 1
    forged = sum(1 for d in docs if d["result"] == "forged")
    return {
        "total": len(docs), "authentic": len(docs) - forged, "forged": forged,
        "categories": {"splicing": cats.get("splicing", 0), "copy_move": cats.get("copy_move", 0)},
        "activity": [{"date": k, **v} for k, v in days.items()],
        "recent": [{"id": d["_id"], "filename": d["filename"], "result": d["result"], "category": d.get("category"),
                    "forged_probability": d["forged_probability"], "created_at": d["created_at"]} for d in docs[:6]],
        "model": {"ready": svc.ready, "error": svc.error, **({k: svc.meta.get(k) for k in ("mode", "epoch", "img_size")} if svc.ready else {})},
    }


@router.get("/model/metrics")
async def model_metrics(request: Request, user=Depends(get_current_user), s: Settings = Depends(get_settings)):
    """Returns ONLY metrics files produced by the evaluation scripts. Nothing is invented."""
    ck = s.path(s.MODEL_CHECKPOINT)
    d = ck.parent
    abl = _read(d.parent / "ablation" / "ablation.json")
    return {"available": (d / "metrics.json").exists(), "metrics": _read(d / "metrics.json"),
            "robustness": _read(d / "robustness.json"), "history": _read(d / "history.json"),
            "ablation": abl,
            "note": None if (d / "metrics.json").exists() else "No evaluation results yet. Run deep_learning.evaluation.evaluate."}
