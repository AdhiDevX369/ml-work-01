"""Local scoring API. Binds to loopback only. One employee per request."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

import uvicorn

from hr_attrition.config import BOOLEAN, CATEGORICAL, HOST, NUMERIC, PORT, ROOT
from hr_attrition.service import predict, public_view

PAGE = ROOT / "web" / "index.html"

app = FastAPI(title="Employee attrition", version="2.0.0", docs_url=None, redoc_url=None, openapi_url=None)


def _schema() -> type[BaseModel]:
    fields = {}
    for name in NUMERIC:
        fields[name] = (float, Field())
    for name in BOOLEAN:
        fields[name] = (float, Field())
    for name in CATEGORICAL:
        fields[name] = (str, Field(min_length=1, max_length=60))
    return create_model("Employee", __config__=ConfigDict(extra="forbid"), **fields)


Employee = _schema()


@app.middleware("http")
async def guard(request: Request, call_next):
    raw = request.headers.get("content-length")
    if raw is not None:
        try:
            size = int(raw)
        except ValueError:
            return JSONResponse(status_code=400, content={"error": "bad request"})
        if size > 16_384:
            return JSONResponse(status_code=413, content={"error": "request is too large"})
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(RequestValidationError)
async def bad_shape(_request: Request, _exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "invalid employee"})


@app.exception_handler(ValueError)
async def rejected(_request: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"error": str(exc)})


@app.exception_handler(RuntimeError)
async def unavailable(_request: Request, _exc: RuntimeError):
    return JSONResponse(status_code=503, content={"error": "model is not available"})


@app.get("/")
def home():
    return FileResponse(PAGE)


@app.get("/desk")
def desk() -> dict:
    view = public_view()
    report = view["test"]
    return {
        "threshold": view["threshold"],
        "accuracy": report["accuracy"],
        "precision": report["precision"],
        "recall": report["recall"],
        "ranges": view["ranges"],
        "choices": view["choices"],
        "examples": {"Stayer": view["example_stayer"], "Leaver": view["example_leaver"]},
    }


@app.post("/preview")
def preview(employee: Employee) -> dict:
    result = predict(employee.model_dump(), record=False)
    result.pop("trace_id", None)
    return result


@app.get("/health")
def health() -> dict:
    view = public_view()
    report = view["test"]
    return {
        "status": "ok",
        "run_id": view["run_id"],
        "winner": view["winner"],
        "threshold": view["threshold"],
        "test_f1": report["f1"],
        "test_accuracy": report["accuracy"],
    }


@app.post("/predict")
def score(employee: Employee) -> dict:
    return predict(employee.model_dump())


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, workers=1, access_log=False, log_level="info")
