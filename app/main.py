from __future__ import annotations

import os
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.compiler import GeminiRuleCompiler, RuleCompiler, StubRuleCompiler
from app.sequencer import SessionManager

load_dotenv()


def create_app(compiler: RuleCompiler | None = None) -> FastAPI:
    app = FastAPI(title="Night Watch Fraud Rule Engine")
    if compiler is None:
        if os.environ.get("GEMINI_API_KEY"):
            compiler = GeminiRuleCompiler()
        else:
            compiler = StubRuleCompiler()
    manager = SessionManager(compiler=compiler)
    app.state.manager = manager

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        raw_body = await request.body()
        status, body = await manager.handle_raw_request(raw_body)
        return JSONResponse(status_code=status, content=body)

    return app


app = create_app()
