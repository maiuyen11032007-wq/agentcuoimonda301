"""FastAPI Backend Server for MWG AI Business Intelligence Web Tool (Stage G).

Connects all 5 modules (Executive Dashboard, AI Business Chat, Data Analysis,
AI Insights, Business Reports) to the unified Python/Pandas Data Engine.
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import analytics_tools as tools
from backend.ai_agent import ask_business_agent, get_llm_status, set_llm_config
from backend.config import FRONTEND_DIR
from backend.csv_analyzer import analyze_uploaded_csv, get_dataset_profile
from backend.data_engine import engine
from backend.insights_engine import generate_automated_insights
from backend.report_generator import (
    build_business_report_payload,
    export_report_docx,
    export_report_html,
    export_report_markdown,
    export_report_xlsx,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.initialize()
    yield


app = FastAPI(
    title="MWG AI Business Intelligence Web Tool (TGDD-KD-DA-03 — Stage G)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_frontend_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


static_dir = FRONTEND_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


def _extract_filters(
    year: int | None = None,
    quarter: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    category: str | None = None,
    region: str | None = None,
    store_size: str | None = None,
    store_id: str | None = None,
    shift: str | None = None,
    payment_method: str | None = None,
    brand: str | None = None,
    campaign_id: str | None = None,
) -> dict[str, Any]:
    return {
        k: v
        for k, v in {
            "year": year,
            "quarter": quarter,
            "date_from": date_from,
            "date_to": date_to,
            "category": category,
            "region": region,
            "store_size": store_size,
            "store_id": store_id,
            "shift": shift,
            "payment_method": payment_method,
            "brand": brand,
            "campaign_id": campaign_id,
        }.items()
        if v is not None and str(v).strip() != ""
    }


# =====================================================================
# ROOT / HEALTH / DATASETS / LLM CONFIG
# =====================================================================
@app.get("/", include_in_schema=False)
def serve_spa() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html chưa được khởi tạo.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    engine.initialize()
    return {
        "status": "ok",
        "dataset": engine.get_active_dataset_info(),
        "reconciliation": engine.reconciliation.get("checks", {}),
        "llm": get_llm_status(),
    }


@app.get("/api/datasets")
def api_list_datasets() -> dict[str, Any]:
    engine.initialize()
    return {
        "active_dataset_id": engine.active_dataset_id,
        "datasets": engine.list_datasets(),
    }


class ActivateDatasetRequest(BaseModel):
    dataset_id: str


@app.post("/api/datasets/activate")
def api_activate_dataset(req: ActivateDatasetRequest) -> dict[str, Any]:
    engine.initialize()
    try:
        info = engine.set_active_dataset(req.dataset_id)
        return {"status": "ok", "active_dataset": info, "datasets": engine.list_datasets()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


class LLMConfigRequest(BaseModel):
    api_key: str | None = None
    model: str | None = None


@app.get("/api/ai/status")
def api_ai_status() -> dict[str, Any]:
    engine.initialize()
    return get_llm_status()


@app.post("/api/ai/config")
def api_ai_config(req: LLMConfigRequest) -> dict[str, Any]:
    engine.initialize()
    return set_llm_config(api_key=req.api_key, model=req.model)


# =====================================================================
# MODULE 1: EXECUTIVE DASHBOARD ENDPOINTS
# =====================================================================
@app.get("/api/filters")
def api_filters() -> dict[str, Any]:
    return tools.get_filter_options()


@app.get("/api/dashboard/overview")
def api_dashboard_overview(
    year: int | None = None,
    quarter: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    category: str | None = None,
    region: str | None = None,
    store_size: str | None = None,
    store_id: str | None = None,
    shift: str | None = None,
    payment_method: str | None = None,
    granularity: str = Query("month", pattern="^(year|quarter|month|date)$"),
    store_metric: str = Query("gross_profit"),
    promo_method: str = Query("did", pattern="^(did|its)$"),
    rebate_pct: float = Query(0.0, ge=0.0, le=0.2),
) -> dict[str, Any]:
    f = _extract_filters(
        year=year,
        quarter=quarter,
        date_from=date_from,
        date_to=date_to,
        category=category,
        region=region,
        store_size=store_size,
        store_id=store_id,
        shift=shift,
        payment_method=payment_method,
    )
    return {
        "dataset_info": engine.get_active_dataset_info(),
        "kpis": tools.get_executive_kpis(f),
        "time_series": tools.get_time_series(granularity=granularity, filters=f),
        "categories": tools.get_category_performance(f),
        "stores": tools.get_store_rankings(metric=store_metric, top_n=3, bottom_n=3, filters=f),
        "region_size": tools.get_region_and_size_breakdown(f),
        "shift_payment": tools.get_shift_and_payment_analysis(f),
        "campaigns": tools.get_campaign_effectiveness(f, method=promo_method, rebate_pct=rebate_pct),
        "audit": tools.get_audit_anomalies(f),
        "cross_sell": tools.get_cross_sell_and_staff(f, top_n=5),
    }


@app.get("/api/dashboard/store/{store_id}")
def api_store_detail(store_id: str, year: int | None = None) -> dict[str, Any]:
    f = _extract_filters(year=year)
    res = tools.get_store_detail(store_id, filters=f)
    if "error" in res:
        raise HTTPException(status_code=404, detail=res["error"])
    return res


# =====================================================================
# MODULE 2: AI BUSINESS CHAT ENDPOINT
# =====================================================================
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)
    use_llm: bool = True


@app.post("/api/chat")
def api_chat(req: ChatRequest) -> dict[str, Any]:
    try:
        hist = [{"role": m.role, "content": m.content} for m in req.history]
        return ask_business_agent(
            question=req.question,
            history=hist,
            filters=req.filters,
            use_llm=req.use_llm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý AI Agent: {exc}")





@app.get("/api/analysis/profile")
def api_analysis_profile(dataset_id: str | None = None) -> dict[str, Any]:
    try:
        return get_dataset_profile(dataset_id=dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/analysis/upload")
async def api_analysis_upload(
    file: UploadFile = File(...),
    dataset_name: str | None = Form(None),
    activate: bool = Form(False),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Không nhận được tên tệp tải lên.")
    raw = await file.read()
    try:
        return analyze_uploaded_csv(
            filename=file.filename,
            raw_bytes=raw,
            dataset_name=dataset_name,
            activate=activate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi phân tích tệp CSV: {exc}")


# =====================================================================
# MODULE 4: AI INSIGHTS ENDPOINT
# =====================================================================
@app.get("/api/insights")
def api_insights(
    year: int | None = None,
    quarter: str | None = None,
    category: str | None = None,
    region: str | None = None,
    store_size: str | None = None,
    store_id: str | None = None,
) -> dict[str, Any]:
    f = _extract_filters(
        year=year,
        quarter=quarter,
        category=category,
        region=region,
        store_size=store_size,
        store_id=store_id,
    )
    return generate_automated_insights(filters=f)


# =====================================================================
# MODULE 5: BUSINESS REPORTS & EXPORTS ENDPOINTS
# =====================================================================
@app.get("/api/reports/preview")
def api_report_preview(
    year: int | None = None,
    quarter: str | None = None,
    category: str | None = None,
    region: str | None = None,
    store_size: str | None = None,
    store_id: str | None = None,
) -> dict[str, Any]:
    f = _extract_filters(
        year=year,
        quarter=quarter,
        category=category,
        region=region,
        store_size=store_size,
        store_id=store_id,
    )
    return build_business_report_payload(filters=f)


@app.get("/api/reports/export")
def api_report_export(
    format: str = Query("docx", pattern="^(docx|xlsx|html|md|json)$"),
    year: int | None = None,
    quarter: str | None = None,
    category: str | None = None,
    region: str | None = None,
    store_size: str | None = None,
    store_id: str | None = None,
) -> Response:
    f = _extract_filters(
        year=year,
        quarter=quarter,
        category=category,
        region=region,
        store_size=store_size,
        store_id=store_id,
    )
    payload = build_business_report_payload(filters=f)
    ts_tag = payload["generated_at"][:10].replace("-", "")

    if format == "docx":
        data = export_report_docx(payload)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f'attachment; filename="MWG_BI_Report_{ts_tag}.docx"'},
        )
    if format == "xlsx":
        data = export_report_xlsx(payload)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="MWG_BI_Report_{ts_tag}.xlsx"'},
        )
    if format == "html":
        html = export_report_html(payload)
        return HTMLResponse(
            content=html,
            headers={"Content-Disposition": f'attachment; filename="MWG_BI_Report_{ts_tag}.html"'},
        )
    if format == "md":
        md = export_report_markdown(payload)
        return Response(
            content=md.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="MWG_BI_Report_{ts_tag}.md"'},
        )
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": f'attachment; filename="MWG_BI_Report_{ts_tag}.json"'},
    )
