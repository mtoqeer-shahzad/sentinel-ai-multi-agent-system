
import os
import uuid
import operator
import asyncio
import threading
import json

from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict, Annotated, Any

import certifi
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import interrupt, Command

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq

from mcp_client import (
    tavily_mcp_search,
    aviation_mcp_call,
    extract_destination,
    weather_mcp_search,
    forecast_mcp_search,
)


# =====================================================
# ENVIRONMENT
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Configure your Supabase PostgreSQL connection string."
        )

    if "sslmode=" not in database_url.lower():
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


def get_required_env(name: str) -> str:
    value = os.getenv(name)

    if not value:
        raise ValueError(
            f"{name} is missing from environment variables."
        )

    return value


# =====================================================
# ASYNC HELPER
# =====================================================

def run_async(coro):
    """
    Run an async coroutine from synchronous code.

    If an event loop is already running, execute the coroutine
    in a separate thread with its own event loop.
    """
    try:
        asyncio.get_running_loop()

    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


# =====================================================
# LLM
# =====================================================

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    api_key=get_required_env("GROQ_API_KEY"),
    max_retries=2,
    temperature=0.2,
    max_tokens=300,
)


# =====================================================
# LANGGRAPH STATE
# =====================================================

class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Supervisor + guardrail state
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    # Specialist results
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str

    # Budget + HITL state
    budget_results: str
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    llm_calls: int


KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
}


AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]


# =====================================================
# LLM HELPERS
# =====================================================

def _llm_text(system_prompt: str, user_prompt: str) -> str:
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    return str(response.content)


def _json_from_llm(text: str) -> dict[str, Any]:
    """Extract and parse the first JSON object returned by the model."""

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or start > end:
        raise ValueError(
            "The model did not return a JSON object."
        )

    result = json.loads(text[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError(
            "Expected a JSON object from the model."
        )

    return result


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


# =====================================================
# SUPERVISOR AGENT
# =====================================================

def supervisor_agent(state: TravelState):

    query = state["user_query"]
    llm_calls = state.get("llm_calls", 0)

    # -------------------------------------------------
    # INPUT GUARDRAIL
    # -------------------------------------------------

    guardrail_prompt = f"""
Determine whether the following request belongs to travel planning
or travel information.

Valid requests can include destinations, flights, hotels, weather,
budgets, visas, transportation, sightseeing, food, packing, or itineraries.

Block clearly unrelated requests and requests asking for harmful
or illegal instructions.

Do not block a valid travel request merely because some details are missing.

Return strict JSON only:

{{
    "allowed": true,
    "reason": ""
}}

User request:
{query}
"""

    try:
        guardrail_raw = _llm_text(
            "You are the input guardrail for a travel-planning application. "
            "Return strict JSON only.",
            guardrail_prompt,
        )

        guardrail_result = _json_from_llm(guardrail_raw)

        allowed_value = guardrail_result.get("allowed", True)

        if not isinstance(allowed_value, bool):
            raise ValueError(
                "Guardrail 'allowed' must be a JSON boolean."
            )

        allowed = allowed_value

        guardrail_reason = str(
            guardrail_result.get("reason", "")
        ).strip()

        llm_calls += 1

    except Exception as exc:
        print(f"Guardrail fallback used: {exc}")

        # Preserving your original fail-open behavior.
        allowed = True

        guardrail_reason = (
            "Guardrail validation fallback allowed the request."
        )

    if not allowed:

        reason = guardrail_reason or (
            "TripMate AI can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, "
            "budget, or itinerary."
        )

        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [
                AIMessage(
                    content=f"Guardrail blocked request: {reason}"
                )
            ],
            "llm_calls": llm_calls,
        }

    # -------------------------------------------------
    # DYNAMIC AGENT SELECTION
    # -------------------------------------------------

    supervisor_prompt = f"""
You are the supervisor of a multi-agent travel-planning system.

Choose only the specialist agents needed for the request.

Available agents:

- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

Return strict JSON only using this schema:

{{
    "selected_agents": [
        "flight_agent",
        "hotel_agent",
        "weather_agent",
        "budget_agent",
        "itinerary_agent"
    ],
    "trip_constraints": {{
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": []
    }},
    "reasoning": ""
}}

User request:
{query}
"""

    try:
        supervisor_raw = _llm_text(
            "You route work to travel specialist agents. "
            "Return strict JSON only.",
            supervisor_prompt,
        )

        parsed = _json_from_llm(supervisor_raw)

        requested_agents = parsed.get("selected_agents", [])

        if not isinstance(requested_agents, list):
            raise ValueError(
                "selected_agents must be a JSON list."
            )

        selected_agents = [
            name
            for name in AGENT_ORDER
            if name in requested_agents and name in KNOWN_AGENTS
        ]

        # Always include the itinerary agent.
        if "itinerary_agent" not in selected_agents:
            selected_agents.append("itinerary_agent")

        constraints = _empty_constraints()

        parsed_constraints = parsed.get(
            "trip_constraints", {}
        )

        if isinstance(parsed_constraints, dict):
            constraints.update(parsed_constraints)

        reasoning = str(
            parsed.get("reasoning", "")
        ).strip()

        llm_calls += 1

    except Exception as exc:

        print(f"Supervisor fallback used: {exc}")

        selected_agents = AGENT_ORDER.copy()
        constraints = _empty_constraints()

        reasoning = (
            "Supervisor parsing failed, so the original full "
            "travel workflow was selected as a safe fallback."
        )

    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [
            AIMessage(
                content="Supervisor created the agent plan."
            )
        ],
        "llm_calls": llm_calls,
    }


# =====================================================
# GUARDRAIL BLOCKED AGENT
# =====================================================

def guardrail_blocked_agent(state: TravelState):

    reason = (
        state.get("final_response")
        or state.get("guardrail_reason")
        or "This request was blocked by the travel input guardrail."
    )

    return {
        "final_response": reason,
        "messages": [
            AIMessage(content=reason)
        ],
    }


# =====================================================
# FLIGHT AGENT
# =====================================================

FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Airport Information:
{airport_data}

Airline Information:
{airline_data}

Generate:

1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance.
"""


def flight_agent(state: TravelState):

    print("\nINSIDE FLIGHT AGENT\n")

    query = state["user_query"]

    try:

        airports = run_async(
            aviation_mcp_call("list_airports")
        )

        airlines = run_async(
            aviation_mcp_call("list_airlines")
        )

        print("\nAIRPORTS:", airports)
        print("\nAIRLINES:", airlines)

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            airport_data=str(airports)[:3000],
            airline_data=str(airlines)[:3000],
        )

        response = llm.invoke(
            [
                SystemMessage(
                    content="You are an expert travel flight planner."
                ),
                HumanMessage(content=prompt),
            ]
        )

        flight_data = str(response.content)

    except Exception as exc:

        print(
            f"FLIGHT AGENT ERROR: {type(exc).__name__}: {exc}",
            flush=True,
        )

        flight_data = (
            f"Flight information unavailable: {type(exc).__name__}"
        )

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(
                content="Flight recommendations generated."
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =====================================================
# HOTEL AGENT
# =====================================================

def hotel_agent(state: TravelState):

    query = f"Best hotels for {state['user_query']}"

    try:

        hotel_results = run_async(
            tavily_mcp_search(query)
        )

    except Exception as exc:

        print(
            f"HOTEL AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        hotel_results = (
            "Live hotel search is temporarily unavailable. "
            "Provide general accommodation and neighborhood "
            "guidance based on the destination and clearly "
            "label it as non-live advice."
        )

    return {
        "hotel_results": str(hotel_results),
        "messages": [
            AIMessage(
                content="Hotel information processed."
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =====================================================
# WEATHER AGENT
# =====================================================

def weather_agent(state: TravelState):

    try:

        city = extract_destination(
            state["user_query"]
        )

        if not city or city.strip().upper() == "UNKNOWN":
            raise ValueError(
                "Could not identify a destination from the request."
            )

        weather_data = run_async(
            weather_mcp_search(city)
        )

        forecast_data = run_async(
            forecast_mcp_search(city)
        )

        weather_results = f"""
Current Weather:
{weather_data}

Forecast:
{forecast_data}
"""

    except Exception as exc:

        print(
            f"WEATHER AGENT MCP ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

        city = "the requested destination"

        weather_results = (
            f"Live weather information for {city} "
            "is temporarily unavailable. Give general "
            "seasonal guidance and advise the traveler "
            "to verify the forecast before departure."
        )

    return {
        "weather_results": weather_results,
        "messages": [
            AIMessage(
                content="Weather information processed."
            )
        ],
    }


# =====================================================
# BUDGET AGENT
# =====================================================

def budget_agent(state: TravelState):

    prompt = f"""
Analyze whether this trip is realistic for the user's budget.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{state.get('flight_results', '')}

Hotel Results:
{state.get('hotel_results', '')}

Weather Results:
{state.get('weather_results', '')}

Return:

1. Estimated cost categories
2. Budget risk areas
3. Money-saving suggestions
4. Overall feasibility

If exact live prices are unavailable, clearly label estimates as approximate.
"""

    response = llm.invoke(
        [
            SystemMessage(
                content="You are a practical travel budget analyst."
            ),
            HumanMessage(content=prompt),
        ]
    )

    return {
        "budget_results": str(response.content),
        "messages": [
            AIMessage(
                content="Budget assessment generated."
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =====================================================
# ITINERARY AGENT
# =====================================================

def itinerary_agent(state: TravelState):

    prompt = f"""
Create a complete travel itinerary.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{state.get('flight_results', '')}

Hotel Results:
{state.get('hotel_results', '')}

Weather Results:
{state.get('weather_results', '')}

Budget Results:
{state.get('budget_results', '')}

Make the itinerary practical, budget-aware, and easy to follow.

Create a clear draft that is ready for human review.
"""

    response = llm.invoke(
        [
            SystemMessage(
                content="You are an expert travel planner."
            ),
            HumanMessage(content=prompt),
        ]
    )

    approval_request = (
        "Please review the generated draft itinerary. "
        "Approve it to create the final polished plan, "
        "or provide feedback for revision."
    )

    return {
        "itinerary": str(response.content),
        "approval_request": approval_request,
        "messages": [
            AIMessage(
                content="Draft itinerary created for human review."
            )
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =====================================================
# HUMAN APPROVAL AGENT
# =====================================================

def human_approval_agent(state: TravelState):

    # Do not wrap interrupt() in try/except.
    # LangGraph uses it to pause execution.

    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get(
                "supervisor_reasoning", ""
            ),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    if not isinstance(review, dict):
        raise ValueError(
            "Human approval response must be a dictionary."
        )

    approved_value = review.get("approved", False)

    if not isinstance(approved_value, bool):
        raise ValueError(
            "The approved field must be a boolean."
        )

    approved = approved_value

    human_feedback = str(
        review.get("feedback", "")
    ).strip()

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [
            AIMessage(
                content="Human approval step completed."
            )
        ],
    }


# =====================================================
# FINAL RESPONSE AGENT
# =====================================================

def final_agent(state: TravelState):

    if state.get("approved", False):

        review_instruction = (
            "The user approved the draft. "
            "Preserve its decisions while polishing it."
        )

    else:

        review_instruction = f"""
The user requested a revision. Apply this feedback carefully:

{state.get('human_feedback', '') or 'Improve the draft before finalizing it.'}
"""

    final_prompt = f"""
Generate the final travel response for the user.

Human Review:
{review_instruction}

User Request:
{state['user_query']}

Supervisor Constraints:
{state.get('trip_constraints', {})}

Flights:
{state.get('flight_results', '')}

Hotels:
{state.get('hotel_results', '')}

Weather:
{state.get('weather_results', '')}

Budget Analysis:
{state.get('budget_results', '')}

Draft Itinerary:
{state.get('itinerary', '')}

Format the final answer beautifully using these sections:

1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Important:

- Be clear and practical.
- Mention that live flight APIs may not provide ticket prices when pricing is unavailable.
- Include weather-based travel advice.
- Keep the response useful for real travel planning.
- Incorporate the human feedback when revision was requested.
"""

    response = llm.invoke(
        [
            SystemMessage(
                content="You are a professional AI travel booking assistant."
            ),
            HumanMessage(content=final_prompt),
        ]
    )

    return {
        "final_response": str(response.content),
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =====================================================
# DYNAMIC SUPERVISOR ROUTING
# =====================================================

ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


def _selected_agents(state: TravelState) -> list[str]:

    selected = state.get("selected_agents", [])

    return [
        agent
        for agent in AGENT_ORDER
        if agent in selected
    ]


def route_from_supervisor(state: TravelState) -> str:

    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"

    selected = _selected_agents(state)

    return selected[0] if selected else "itinerary_agent"


def route_after_agent(current_agent: str):

    def route(state: TravelState) -> str:

        selected = _selected_agents(state)

        current_index = AGENT_ORDER.index(current_agent)

        for next_agent in AGENT_ORDER[current_index + 1:]:

            if next_agent in selected:
                return next_agent

        return "itinerary_agent"

    return route


# =====================================================
# BUILD LANGGRAPH
# =====================================================

graph = StateGraph(TravelState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)

graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)

graph.add_node("human_approval", human_approval_agent)
graph.add_node("final_agent", final_agent)


graph.add_edge(START, "supervisor")

graph.add_conditional_edges(
    "supervisor",
    route_from_supervisor,
    ROUTE_MAP,
)

graph.add_conditional_edges(
    "flight_agent",
    route_after_agent("flight_agent"),
    ROUTE_MAP,
)

graph.add_conditional_edges(
    "hotel_agent",
    route_after_agent("hotel_agent"),
    ROUTE_MAP,
)

graph.add_conditional_edges(
    "weather_agent",
    route_after_agent("weather_agent"),
    ROUTE_MAP,
)

graph.add_conditional_edges(
    "budget_agent",
    route_after_agent("budget_agent"),
    ROUTE_MAP,
)

graph.add_edge(
    "itinerary_agent",
    "human_approval",
)

graph.add_edge(
    "human_approval",
    "final_agent",
)

graph.add_edge(
    "final_agent",
    END,
)

graph.add_edge(
    "guardrail_blocked",
    END,
)


# =====================================================
# DATABASE AND CHECKPOINTER
# =====================================================

_pool: ConnectionPool | None = None
_checkpointer: PostgresSaver | None = None
_travel_graph = None

_initialization_lock = threading.Lock()


def initialize_database():

    """
    Initialize the Supabase PostgreSQL connection pool
    and LangGraph PostgreSQL checkpointer.
    """

    global _pool, _checkpointer, _travel_graph

    if _travel_graph is not None:
        return _travel_graph

    with _initialization_lock:

        if _travel_graph is not None:
            return _travel_graph

        database_url = get_database_url()

        pool = ConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=10,
            kwargs={
                "autocommit": True,
                "row_factory": dict_row,
                "connect_timeout": 15,
                "prepare_threshold": 0,
            },
            open=False,
        )

        try:

            pool.open(
                wait=True,
                timeout=30,
            )

            checkpointer = PostgresSaver(pool)

            checkpointer.setup()

            compiled_graph = graph.compile(
                checkpointer=checkpointer
            )

            _pool = pool
            _checkpointer = checkpointer
            _travel_graph = compiled_graph

            return _travel_graph

        except Exception:

            pool.close()
            raise


def get_travel_graph():

    if _travel_graph is None:
        return initialize_database()

    return _travel_graph


def check_database_connection() -> bool:

    """Check whether Supabase PostgreSQL is reachable."""

    pool = _pool

    if pool is None:

        initialize_database()
        pool = _pool

    if pool is None:
        return False

    with pool.connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute("SELECT 1")

            result = cursor.fetchone()

    return result is not None


def close_database_pool():

    """Close the PostgreSQL pool during application shutdown."""

    global _pool, _checkpointer, _travel_graph

    with _initialization_lock:

        if _pool is not None:
            _pool.close()

        _pool = None
        _checkpointer = None
        _travel_graph = None


# =====================================================
# RESULT SERIALIZATION
# =====================================================

def _interrupt_payload(
    result: dict[str, Any],
) -> dict[str, Any] | None:

    interrupts = result.get("__interrupt__", [])

    if not interrupts:
        return None

    first_interrupt = interrupts[0]

    payload = getattr(
        first_interrupt,
        "value",
        first_interrupt,
    )

    return (
        payload
        if isinstance(payload, dict)
        else {"value": payload}
    )


def _serialize_result(
    result: dict[str, Any],
    thread_id: str,
) -> dict[str, Any]:

    messages = result.get("messages", [])

    last_message = (
        messages[-1].content
        if messages
        else ""
    )

    answer = result.get("final_response") or last_message

    interrupt_payload = _interrupt_payload(result)

    if interrupt_payload:

        answer = (
            interrupt_payload.get("draft_itinerary")
            or result.get("itinerary", "")
        )

    return {
        "thread_id": thread_id,
        "answer": answer,

        "requires_approval": (
            interrupt_payload is not None
        ),

        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),

        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),

        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),

        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),

        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),

        "llm_calls": result.get("llm_calls", 0),
    }


# =====================================================
# RUN TRAVEL AGENT
# =====================================================

def run_travel_agent(
    user_input: str,
    thread_id: str | None = None,
):

    """Start a new travel-planning run and pause at human approval."""

    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError(
            "A non-empty travel request is required."
        )

    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    travel_graph = get_travel_graph()

    result = travel_graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ],

            "user_query": user_input,

            "guardrail_allowed": True,
            "guardrail_reason": "",

            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": "",

            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "budget_results": "",

            "itinerary": "",
            "approval_request": "",

            "approved": False,
            "human_feedback": "",
            "final_response": "",

            "llm_calls": 0,
        },
        config=config,
    )

    return _serialize_result(
        result,
        thread_id,
    )


# =====================================================
# RESUME TRAVEL AGENT AFTER HUMAN REVIEW
# =====================================================

def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
):

    """Resume the paused LangGraph thread after human review."""

    if not thread_id:
        raise ValueError(
            "thread_id is required to resume a travel plan."
        )

    if not isinstance(approved, bool):
        raise ValueError(
            "approved must be a boolean."
        )

    if not isinstance(feedback, str):
        raise ValueError(
            "feedback must be a string."
        )

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    travel_graph = get_travel_graph()

    result = travel_graph.invoke(
        Command(
            resume={
                "approved": approved,
                "feedback": feedback.strip(),
            }
        ),
        config=config,
    )

    return _serialize_result(
        result,
        thread_id,
    )
