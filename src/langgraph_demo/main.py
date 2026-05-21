from __future__ import annotations

import ast
import os
import re
from operator import add
from typing import Annotated, Literal, TypedDict

import requests
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent


class GraphState(TypedDict):
    user_input: str
    intent: Literal["greeting", "weather", "math", "unknown"]
    response: str
    steps: Annotated[list[str], add]
    messages: Annotated[list[BaseMessage], add]


def classify_intent(state: GraphState) -> GraphState:
    text = state["user_input"].strip().lower()
    intent: Literal["greeting", "weather", "math", "unknown"]

    if text in {"hi", "hello", "hey"}:
        intent = "greeting"
    elif "weather" in text:
        intent = "weather"
    elif _contains_math_expression(text):
        intent = "math"
    else:
        intent = "unknown"

    return {"intent": intent, "steps": [f"classify:{intent}"]}


def greeting_node(state: GraphState) -> GraphState:
    return {
        "response": "Hello. This response came from the GREETING node in the LangGraph workflow.",
        "steps": ["node:greeting"],
    }


def llm_node(state: GraphState) -> GraphState:
    response, mode = _generate_llm_response(
        state["user_input"],
        state["intent"],
        state.get("messages", []),
    )
    user_msg = HumanMessage(content=state["user_input"])
    assistant_msg = AIMessage(content=response)
    return {
        "response": response,
        "steps": [f"node:llm:{mode}"],
        "messages": [user_msg, assistant_msg],
    }


def weather_node(state: GraphState) -> GraphState:
    city = _extract_city(state["user_input"])
    return {
        "response": (
            f"Weather feature demo: if this were connected to a real API, I would fetch live weather for {city}."
        ),
        "steps": ["node:weather"],
    }


def math_node(state: GraphState) -> GraphState:
    text = state["user_input"]
    expr = _extract_expression(text)

    if expr is None:
        return {
            "response": "I found no safe math expression to evaluate.",
            "steps": ["node:math:no-expression"],
        }

    try:
        result = _safe_eval(expr)
        return {
            "response": f"Math result: {expr} = {result}",
            "steps": ["node:math:success"],
        }
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        return {
            "response": f"Could not evaluate expression '{expr}': {exc}",
            "steps": ["node:math:error"],
        }


def unknown_node(state: GraphState) -> GraphState:
    return {
        "response": "I could not determine the intent. Try greeting, weather, or a math expression.",
        "steps": ["node:unknown"],
    }


def route_by_intent(state: GraphState) -> str:
    return "llm"


def build_graph(checkpointer: MemorySaver | None = None):
    if checkpointer is None:
        checkpointer = MemorySaver()

    workflow = StateGraph(GraphState)

    workflow.add_node("classify", classify_intent)
    workflow.add_node("llm", llm_node)

    workflow.add_edge(START, "classify")

    workflow.add_conditional_edges(
        "classify",
        route_by_intent,
        {
            "llm": "llm",
        },
    )

    workflow.add_edge("llm", END)

    return workflow.compile(checkpointer=checkpointer)


def run_cli() -> None:
    app = build_graph()
    print("LangGraph demo is ready. Type 'exit' to quit.")
    print("[Conversation memory enabled - messages persisted across turns]")

    thread_id = "conversation_default"

    while True:
        user_text = input("\nYou: ").strip()

        if user_text.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        initial_state: GraphState = {
            "user_input": user_text,
            "intent": "unknown",
            "response": "",
            "steps": [],
            "messages": [],
        }

        config = {"configurable": {"thread_id": thread_id}}
        result = app.invoke(initial_state, config=config)

        print(f"Bot: {result['response']}")
        print(f"Trace: {' -> '.join(result['steps'])}")
        print(f"[History: {len(result.get('messages', []))} messages]")


def _generate_llm_response(
    user_input: str, intent: str, messages: list[BaseMessage] | None = None
) -> tuple[str, str]:
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return _fallback_response(user_input, intent), "fallback-no-key"

    agent = _build_tool_calling_agent(api_key=api_key, model_name=model_name)

    try:
        msg_history = messages or []
        msg_history.append(HumanMessage(content=user_input))
        result = agent.invoke(
            {
                "messages": msg_history,
            }
        )
        response = _extract_last_ai_content(result.get("messages", []))
        return response, f"openai-tools:{model_name}"
    except Exception as exc:
        return f"LLM call failed ({exc}). Fallback: {_fallback_response(user_input, intent)}", "fallback-error"


def _build_tool_calling_agent(api_key: str, model_name: str):
    llm = ChatOpenAI(model=model_name, temperature=0.2, api_key=api_key)
    system_prompt = (
        "You are an assistant inside a LangGraph demo app with conversation memory. "
        "You can recall previous conversation context. "
        "Use the calculator tool for arithmetic expressions and use get_weather for weather requests. "
        "If tool output is enough, respond clearly and concisely."
    )
    return create_react_agent(
        llm,
        tools=[get_weather, calculator],
        prompt=system_prompt,
    )


def _extract_last_ai_content(messages: list[object]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            if isinstance(message.content, str) and message.content.strip():
                return message.content.strip()
            return str(message.content)

    return "The LLM returned no assistant message."


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression such as '2 + 7 * 3'."""
    try:
        result = _safe_eval(expression)
        return str(result)
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        return f"calculator_error: {exc}"


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city using Open-Meteo public APIs."""
    city_clean = city.strip()
    if not city_clean:
        return "weather_error: city is empty"

    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city_clean, "count": 1, "language": "en", "format": "json"},
            timeout=15,
        )
        geo.raise_for_status()
        geo_data = geo.json()
        results = geo_data.get("results", [])
        if not results:
            return f"weather_error: could not find location for '{city_clean}'"

        top = results[0]
        lat = top["latitude"]
        lon = top["longitude"]
        resolved_name = top.get("name", city_clean)
        country = top.get("country", "")

        weather = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,wind_speed_10m,weather_code",
                "timezone": "auto",
            },
            timeout=15,
        )
        weather.raise_for_status()
        weather_data = weather.json().get("current", {})

        temp = weather_data.get("temperature_2m", "n/a")
        feels = weather_data.get("apparent_temperature", "n/a")
        wind = weather_data.get("wind_speed_10m", "n/a")
        code = weather_data.get("weather_code")
        description = _weather_code_to_description(code)

        location = resolved_name if not country else f"{resolved_name}, {country}"
        return (
            f"Current weather in {location}: {description}. "
            f"Temperature {temp}C, feels like {feels}C, wind {wind} km/h."
        )
    except requests.RequestException as exc:
        return f"weather_error: request failed ({exc})"


def _fallback_response(user_input: str, intent: str) -> str:
    if intent == "greeting":
        return "Hello. Add OPENAI_API_KEY to enable LLM tool-calling responses."
    if intent == "weather":
        city = _extract_city(user_input)
        return f"Weather demo fallback: set OPENAI_API_KEY and ask again for live weather in {city}."
    if intent == "math":
        expression = _extract_expression(user_input)
        if expression:
            try:
                result = _safe_eval(expression)
                return f"Calculator fallback result: {expression} = {result}"
            except (ValueError, SyntaxError, ZeroDivisionError) as exc:
                return f"Calculator fallback error: {exc}"
    return "Set OPENAI_API_KEY to enable LLM + tool-calling. This is fallback output."


def _weather_code_to_description(code: int | None) -> str:
    mapping = {
        0: "clear sky",
        1: "mainly clear",
        2: "partly cloudy",
        3: "overcast",
        45: "fog",
        48: "depositing rime fog",
        51: "light drizzle",
        53: "moderate drizzle",
        55: "dense drizzle",
        61: "slight rain",
        63: "moderate rain",
        65: "heavy rain",
        71: "slight snow",
        73: "moderate snow",
        75: "heavy snow",
        80: "slight rain showers",
        81: "moderate rain showers",
        82: "violent rain showers",
        95: "thunderstorm",
    }
    if code is None:
        return "unknown conditions"
    return mapping.get(code, f"weather code {code}")


def _contains_math_expression(text: str) -> bool:
    return bool(re.search(r"[0-9]\s*[+\-*/()]\s*[0-9]", text))


def _extract_expression(text: str) -> str | None:
    matches = re.findall(r"[0-9+\-*/().\s]+", text)
    candidates = [candidate.strip() for candidate in matches if any(char.isdigit() for char in candidate)]
    if not candidates:
        return None

    # Pick the longest candidate to keep examples simple for this demo.
    return max(candidates, key=len)


def _extract_city(text: str) -> str:
    lowered = text.lower()
    marker = " in "
    if marker in lowered:
        city = text[lowered.rfind(marker) + len(marker) :].strip(" ?!.,")
        if city:
            return city
    return "your location"


def _safe_eval(expression: str) -> float:
    tree = ast.parse(expression, mode="eval")

    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Load,
    )

    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError("Expression includes unsupported operations")

    value = eval(compile(tree, filename="<ast>", mode="eval"), {"__builtins__": {}}, {})
    if not isinstance(value, (int, float)):
        raise ValueError("Expression did not evaluate to a numeric value")

    return float(value)


if __name__ == "__main__":
    run_cli()
