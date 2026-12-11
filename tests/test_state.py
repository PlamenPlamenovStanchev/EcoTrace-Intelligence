"""Offline LangGraph state-contract tests."""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from src.state import EcoTraceState, create_initial_state


def test_initial_state_is_independent_per_request() -> None:
    first = create_initial_state("First request")
    second = create_initial_state("Second request")

    first["requested_agents"].append("classification")
    first["retrieved_evidence"].append({"text": "first-only"})
    first["agent_trace"].append({"agent": "orchestrator"})

    assert first["user_request"] == "First request"
    assert second["user_request"] == "Second request"
    assert second["requested_agents"] == []
    assert second["retrieved_evidence"] == []
    assert second["agent_trace"] == []


def test_state_graph_accumulates_langchain_messages() -> None:
    def add_assistant_reply(_: EcoTraceState) -> dict[str, list[AIMessage]]:
        return {"messages": [AIMessage(content="Evidence review is pending.")]}

    graph = StateGraph(EcoTraceState)
    graph.add_node("reply", add_assistant_reply)
    graph.add_edge(START, "reply")
    graph.add_edge("reply", END)
    compiled = graph.compile()

    result = compiled.invoke(
        {
            **create_initial_state("Review this observation."),
            "messages": [HumanMessage(content="Review this observation.")],
        }
    )

    assert [message.type for message in result["messages"]] == ["human", "ai"]
    assert result["messages"][0].content == "Review this observation."
    assert result["messages"][1].content == "Evidence review is pending."
