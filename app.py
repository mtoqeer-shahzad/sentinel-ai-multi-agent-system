from contextlib import asynccontextmanager
from pathlib import Path
import traceback

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import (
    run_travel_agent,
    resume_travel_agent,
    get_travel_graph,
    close_database_pool,
)


# =====================================================
# PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"


# =====================================================
# APPLICATION LIFECYCLE
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize the LangGraph and PostgreSQL checkpointer
    when the application starts.

    Close the PostgreSQL connection pool on shutdown.
    """

    # Startup
    get_travel_graph()

    yield

    # Shutdown
    close_database_pool()


# =====================================================
# FASTAPI APPLICATION
# =====================================================

app = FastAPI(
    title="TripMate AI",
    description=(
        "LangGraph Multi-Agent Travel Planner with Supervisor, Guardrails, "
        "Human-in-the-Loop, MCP, and FastAPI"
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# =====================================================
# STATIC FILES AND TEMPLATES
# =====================================================

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)

templates = Jinja2Templates(
    directory=str(TEMPLATES_DIR)
)


# =====================================================
# REQUEST MODELS
# =====================================================

class TravelRequest(BaseModel):
    message: str = Field(min_length=1)
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: bool
    feedback: str = ""


# =====================================================
# HOME ROUTE
# =====================================================

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


# =====================================================
# TRAVEL PLANNER API
# =====================================================

@app.post("/api/travel")
def travel_planner(request_data: TravelRequest):

    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty.",
                },
            )

        result = run_travel_agent(
            user_input=user_message,
            thread_id=request_data.thread_id,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except Exception as exc:

        print(
            f"TRAVEL API ERROR: {type(exc).__name__}: {exc}",
            flush=True,
        )

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc),
            },
        )


# =====================================================
# HUMAN-IN-THE-LOOP APPROVAL API
# =====================================================

@app.post("/api/travel/approve")
def approve_travel_plan(request_data: ApprovalRequest):

    try:

        if (
            not request_data.approved
            and not request_data.feedback.strip()
        ):
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": (
                        "Please provide revision feedback "
                        "when rejecting the draft."
                    ),
                },
            )

        result = resume_travel_agent(
            thread_id=request_data.thread_id,
            approved=request_data.approved,
            feedback=request_data.feedback,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except Exception as exc:

        print(
            f"APPROVAL API ERROR: {type(exc).__name__}: {exc}",
            flush=True,
        )

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(exc),
            },
        )


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "message": "TripMate AI API is running",
        "features": [
            "multi_agent_system",
            "supervisor_agent",
            "input_guardrails",
            "dynamic_agent_routing",
            "mcp_server_client",
            "human_in_the_loop",
            "langgraph",
            "postgresql_checkpointing",
        ],
    }


# =====================================================
# FAVICON
# =====================================================

@app.get("/favicon.ico")
def favicon():

    return JSONResponse(
        content={}
    )


# =====================================================
# RUN APPLICATION
# =====================================================

if __name__ == "__main__":

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )