"""Streamlit UI for LangGraph demo app with conversation memory."""

import os
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.langgraph_demo.main import build_graph


def initialize_session_state() -> None:
    """Initialize Streamlit session state for the conversation."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "graph" not in st.session_state:
        st.session_state.graph = build_graph()
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = "streamlit_session"
    if "show_trace" not in st.session_state:
        st.session_state.show_trace = False


def display_chat_history() -> None:
    """Display the conversation history in the chat interface."""
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.write(message.content)


def process_user_input(user_input: str) -> None:
    """Process user input through the LangGraph app and update state."""
    if not user_input.strip():
        return

    # Add user message to session
    user_msg = HumanMessage(content=user_input)
    st.session_state.messages.append(user_msg)

    # Display user message
    with st.chat_message("user"):
        st.write(user_input)

    # Prepare graph state
    graph_state: dict[str, Any] = {
        "user_input": user_input,
        "intent": "unknown",
        "response": "",
        "steps": [],
        "messages": st.session_state.messages[:-1],  # Exclude the current message for context
    }

    # Invoke graph with checkpoint config
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.spinner("Processing..."):
        result = st.session_state.graph.invoke(graph_state, config=config)

    # Extract response and trace
    response_text = result.get("response", "No response generated.")
    trace_steps = result.get("steps", [])

    # Add assistant message to session
    assistant_msg = AIMessage(content=response_text)
    st.session_state.messages.append(assistant_msg)

    # Display assistant response
    with st.chat_message("assistant"):
        st.write(response_text)

    # Display trace information if enabled
    if st.session_state.show_trace and trace_steps:
        with st.expander("📊 Execution Trace"):
            trace_text = " → ".join(trace_steps)
            st.code(trace_text, language="text")


def render_sidebar() -> None:
    """Render the sidebar with configuration and controls."""
    with st.sidebar:
        st.title("⚙️ Configuration")

        # API Key info
        api_key_set = bool(os.getenv("OPENAI_API_KEY"))
        if api_key_set:
            st.success("✅ OpenAI API key detected")
            model = os.getenv("LLM_MODEL", "gpt-4o-mini")
            st.caption(f"Model: {model}")
        else:
            st.warning("⚠️ No OpenAI API key set. Using fallback mode.")
            st.caption("Set OPENAI_API_KEY env variable for live LLM responses.")

        st.divider()

        # Display options
        st.session_state.show_trace = st.checkbox("Show Execution Trace", value=st.session_state.show_trace)

        st.divider()

        # Conversation controls
        st.subheader("Conversation")
        conversation_size = len([m for m in st.session_state.messages if isinstance(m, HumanMessage)])
        st.metric("User Turns", conversation_size)
        st.metric("Total Messages", len(st.session_state.messages))

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()

        # About section
        st.subheader("About")
        st.markdown(
            """
            **LangGraph Demo with Streamlit UI**
            
            This app demonstrates:
            - Stateful LangGraph workflows
            - Tool-calling (weather & calculator)
            - Conversation memory via checkpointing
            - Multi-turn dialogue
            """
        )


def main() -> None:
    """Main Streamlit app."""
    st.set_page_config(
        page_title="LangGraph Demo",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="open",
    )

    st.title("🤖 LangGraph Demo with Tool-Calling")
    st.markdown("Interactive multi-turn conversation with weather and calculator tools.")

    # Initialize state
    initialize_session_state()

    # Render sidebar
    render_sidebar()

    # Display chat history
    display_chat_history()

    # Chat input
    user_input = st.chat_input("Ask me anything...", key="user_input")
    if user_input:
        process_user_input(user_input)


if __name__ == "__main__":
    main()
