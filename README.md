# LangGraph Python Demo (LLM + Tool Calling)

This project is a Python application that demonstrates a stateful workflow using LangGraph with an LLM node and tool-calling.

## What it demonstrates

- Defining a graph state with `TypedDict`
- Building nodes as plain Python functions
- Conditional routing between nodes
- Calling an LLM from a LangGraph node (OpenAI via LangChain)
- Tool-calling via LangGraph tools:
	- `get_weather(city)` using real Open-Meteo APIs
	- `calculator(expression)` for arithmetic
- Executing the graph via CLI and web UI
- Conversation memory with checkpointing
- Streamlit web interface with chat, trace visualization, and configuration

## Project structure

- `src/langgraph_demo/main.py`: Graph definition, LLM integration, and CLI runner
- `streamlit_ui.py`: Streamlit web UI for the app
- `requirements.txt`: Python dependency list

## Quick start
### CLI Mode

1. Create and activate a virtual environment.
2. Install dependencies.
3. (Optional) Set your OpenAI API key to enable live LLM responses.
4. Run the demo app.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="your_key_here"
# Optional model override (default: gpt-4o-mini)
# export LLM_MODEL="gpt-4o-mini"
python src/langgraph_demo/main.py
```

### Streamlit Web UI

```bash
# After activating venv and installing deps
export OPENAI_API_KEY="your_key_here"
streamlit run streamlit_ui.py
```:
- **Chat Interface**: Multi-turn conversation with message history
- **Conversation Metrics**: Display user turn count and total message count
- **Execution Trace**: Optional visualization of graph execution path
- **Configuration Panel**: API key status, model info, and conversation controls
- **Clear Button**: Reset conversation history
The Streamlit app will open at `http://localhost:8501` with a chat interface, conversation history, and execution trace visualization.hon src/langgraph_demo/main.py
```

## Behavior

- If `OPENAI_API_KEY` is set, prompts route to a live LLM node that can call tools.
- Weather requests use real Open-Meteo API calls through the `get_weather` tool.
- Arithmetic requests can be handled through the `calculator` tool.
- If no API key is set, the app still runs with fallback responses.
- Conversation memory is persisted across turns using LangGraph checkpointing (MemorySaver).
- Each conversation is stored in an in-memory checkpoint store per session.

## How to use the app

Type prompts such as:

- `hello`
- `what is the weather in seattle`
- `2 + 7 * 3`
- `tell me something random`

## Notes

- Open-Meteo does not require an API key for basic public usage.
- LLM access requires `OPENAI_API_KEY`.
- Checkpoint state is maintained in memory (MemorySaver) throughout the CLI session.
- Each session reuses the same thread ID (`conversation_default`) to maintain state across turns.

Type `exit` or `quit` to stop.
