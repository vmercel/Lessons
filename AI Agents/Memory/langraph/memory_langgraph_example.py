"""Memory types in a LangGraph harness.

Run:
    python memory_langgraph_example.py

If LangGraph is installed, this builds a small StateGraph with:
- working memory: graph state
- short term memory: MemorySaver checkpointer, keyed by thread_id
- long term semantic memory: InMemoryStore, namespaced by user
- episodic memory: episode records in the same store
- procedural memory: routing function and playbook text in code
- retrieval memory: a tiny keyword search over local documents
- entity memory: a company record in the store
- cache memory: a per run idempotency set in state

If LangGraph is not installed, the same flow runs with plain Python
stand-ins so the lesson still executes and prints the memory behaviour.
In production, replace MemorySaver with PostgresSaver and
InMemoryStore with PostgresStore.
"""

# No `from __future__ import annotations` here: AgentState is defined inside
# run_with_langgraph() and references the locally imported add_messages
# reducer. With postponed annotations, LangGraph resolves the state hints in
# module globals, where add_messages does not exist, and raises NameError.

from datetime import datetime, timezone
from typing import Annotated, TypedDict


# ---------------------------------------------------------------------------
# Procedural memory: rules and playbooks live in code and configuration.
# ---------------------------------------------------------------------------

BOOKING_PLAYBOOK = """
Travel booking procedure:
1. Load user preferences and past episodes.
2. Search flights.
3. Never offer red eye flights if an episode says the user rejected them.
4. Ask for approval before booking.
5. Write an episode record after the outcome is known.
""".strip()


# ---------------------------------------------------------------------------
# Retrieval memory: external documents searched at run time.
# ---------------------------------------------------------------------------

DOCUMENTS = [
    "United baggage policy: one carry on and one personal item included.",
    "DCA airport guide: Metro station is connected to Terminal B and C.",
    "Refund policy: tickets are refundable within 24 hours of booking.",
]


def retrieve_docs(query: str, k: int = 2) -> list[str]:
    words = {w.strip(".,?").lower() for w in query.split() if len(w) > 3}
    scored = []
    for doc in DOCUMENTS:
        score = sum(1 for w in words if w in doc.lower())
        if score:
            scored.append((score, doc))
    scored.sort(reverse=True)
    return [doc for _, doc in scored[:k]]


# ---------------------------------------------------------------------------
# Long term store stand-in with the same namespace and key shape as
# LangGraph's store. Used only when LangGraph is not installed.
# ---------------------------------------------------------------------------


class SimpleStore:
    def __init__(self) -> None:
        self.data: dict[tuple, dict] = {}

    def put(self, namespace: tuple, key: str, value: dict) -> None:
        self.data[(namespace, key)] = value

    def get(self, namespace: tuple, key: str):
        value = self.data.get((namespace, key))
        if value is None:
            return None
        return type("Item", (), {"value": value})()

    def search(self, namespace: tuple) -> list[dict]:
        return [
            value
            for (ns, _key), value in self.data.items()
            if ns == namespace
        ]


def seed_long_term_memory(store) -> None:
    """Semantic, episodic, and entity memory, namespaced by owner."""
    # Semantic memory: durable user facts.
    store.put(
        ("users", "mercel", "profile"),
        "preferences",
        {
            "seat": "aisle",
            "airport": "DCA",
            "meal": "vegetarian",
            "source": "user stated",
            "updated_at": "2026-12-19T11:00:00-05:00",
        },
    )

    # Episodic memory: a past event and its lesson.
    store.put(
        ("users", "mercel", "episodes"),
        "2026-11-02-flight-booking",
        {
            "task": "book flight to Chicago",
            "outcome": "cancelled",
            "lesson": "User rejected red eye flights even when cheaper.",
            "timestamp": "2026-11-02T09:30:00-05:00",
        },
    )

    # Entity memory: structured record about a named thing.
    store.put(
        ("entities", "company"),
        "acme-corp",
        {
            "name": "Acme Corp",
            "contract_tier": "enterprise",
            "renewal_date": "2027-03-01",
            "open_issues": ["SSO login failures"],
        },
    )


def read_episodes(store, user_id: str) -> list[dict]:
    namespace = ("users", user_id, "episodes")
    if hasattr(store, "search"):
        try:
            items = store.search(namespace)
        except TypeError:
            items = []
        episodes = []
        for item in items:
            value = getattr(item, "value", item)
            if isinstance(value, dict):
                episodes.append(value)
        return episodes
    return []


# ---------------------------------------------------------------------------
# LangGraph version.
# ---------------------------------------------------------------------------


def run_with_langgraph() -> bool:
    try:
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.graph import END, START, StateGraph
        from langgraph.graph.message import add_messages
        from langgraph.store.memory import InMemoryStore
    except ImportError:
        return False

    class AgentState(TypedDict, total=False):
        # Working memory.
        messages: Annotated[list, add_messages]
        goal: str
        plan: list[str]
        tool_results: list[dict]
        preferences: dict
        episodes: list[dict]
        retrieved: list[str]
        # Cache memory: idempotency keys for this run.
        sent_keys: list[str]

    store = InMemoryStore()
    seed_long_term_memory(store)
    checkpointer = MemorySaver()

    def load_memory(state: AgentState, config) -> dict:
        user_id = config["configurable"]["user_id"]
        item = store.get(("users", user_id, "profile"), "preferences")
        preferences = item.value if item else {}
        episodes = read_episodes(store, user_id)
        return {
            "preferences": preferences,
            "episodes": episodes,
            "plan": ["load memory", "retrieve docs", "search flights", "ask approval"],
        }

    def retrieve(state: AgentState) -> dict:
        return {"retrieved": retrieve_docs(state.get("goal", ""))}

    def search_flights(state: AgentState) -> dict:
        avoid_red_eye = any(
            "red eye" in ep.get("lesson", "") for ep in state.get("episodes", [])
        )
        flights = [
            {"airline": "United", "depart": "08:00", "price": 214, "red_eye": False},
            {"airline": "United", "depart": "23:55", "price": 159, "red_eye": True},
        ]
        if avoid_red_eye:
            flights = [f for f in flights if not f["red_eye"]]
        return {"tool_results": [{"flights": flights}]}

    def route_after_search(state: AgentState) -> str:
        # Procedural memory in code form.
        results = state.get("tool_results") or []
        if results and results[-1].get("flights"):
            return "present"
        return "clarify"

    def present(state: AgentState) -> dict:
        flights = state["tool_results"][-1]["flights"]
        best = min(flights, key=lambda f: f["price"])
        return {
            "messages": [
                (
                    "assistant",
                    f"Best option: {best['airline']} at {best['depart']}, "
                    f"${best['price']}, seat preference "
                    f"{state['preferences'].get('seat', 'any')}. Approve?",
                )
            ]
        }

    def clarify(state: AgentState) -> dict:
        return {"messages": [("assistant", "I need a date and destination first.")]}

    def write_episode(state: AgentState, config) -> dict:
        user_id = config["configurable"]["user_id"]
        key = "episode-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        store.put(
            ("users", user_id, "episodes"),
            key,
            {
                "task": state.get("goal", ""),
                "outcome": "options presented",
                "lesson": "Red eye flights were filtered using episodic memory.",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        )
        return {"sent_keys": ["booking-options-sent"]}

    builder = StateGraph(AgentState)
    builder.add_node("load_memory", load_memory)
    builder.add_node("retrieve", retrieve)
    builder.add_node("search_flights", search_flights)
    builder.add_node("present", present)
    builder.add_node("clarify", clarify)
    builder.add_node("write_episode", write_episode)

    builder.add_edge(START, "load_memory")
    builder.add_edge("load_memory", "retrieve")
    builder.add_edge("retrieve", "search_flights")
    builder.add_conditional_edges(
        "search_flights",
        route_after_search,
        {"present": "present", "clarify": "clarify"},
    )
    builder.add_edge("present", "write_episode")
    builder.add_edge("clarify", END)
    builder.add_edge("write_episode", END)

    graph = builder.compile(checkpointer=checkpointer, store=store)

    config = {"configurable": {"thread_id": "session-9", "user_id": "mercel"}}
    result = graph.invoke(
        {
            "messages": [("user", "Book the cheapest flight to Chicago")],
            "goal": "Book the cheapest flight to Chicago, baggage policy?",
        },
        config,
    )

    print("Mode: LangGraph")
    print("Playbook loaded:", BOOKING_PLAYBOOK.splitlines()[0])
    print("Preferences:", result.get("preferences"))
    print("Episodes loaded:", len(result.get("episodes", [])))
    print("Retrieved docs:", result.get("retrieved"))
    print("Flights offered:", result["tool_results"][-1]["flights"])
    print("Assistant:", result["messages"][-1].content)

    # Short term memory check: same thread resumes, new thread is fresh.
    resumed = graph.get_state(config)
    print("Checkpoint messages in thread session-9:", len(resumed.values["messages"]))

    fresh_config = {"configurable": {"thread_id": "session-10", "user_id": "mercel"}}
    fresh = graph.get_state(fresh_config)
    print("Checkpoint messages in new thread session-10:", len(fresh.values.get("messages", [])))

    print("Episodes after run:", len(read_episodes(store, "mercel")))
    return True


# ---------------------------------------------------------------------------
# Plain Python fallback with the same memory behaviour.
# ---------------------------------------------------------------------------


def run_without_langgraph() -> None:
    store = SimpleStore()
    seed_long_term_memory(store)

    # Working memory.
    state = {
        "goal": "Book the cheapest flight to Chicago, baggage policy?",
        "messages": [("user", "Book the cheapest flight to Chicago")],
        "plan": ["load memory", "retrieve docs", "search flights", "ask approval"],
        "tool_results": [],
        "sent_keys": [],
    }

    # Short term memory stand-in: checkpoints keyed by thread_id.
    checkpoints: dict[str, dict] = {}

    preferences = store.get(("users", "mercel", "profile"), "preferences").value
    episodes = read_episodes(store, "mercel")
    retrieved = retrieve_docs(state["goal"])

    flights = [
        {"airline": "United", "depart": "08:00", "price": 214, "red_eye": False},
        {"airline": "United", "depart": "23:55", "price": 159, "red_eye": True},
    ]
    if any("red eye" in ep.get("lesson", "") for ep in episodes):
        flights = [f for f in flights if not f["red_eye"]]

    best = min(flights, key=lambda f: f["price"])
    state["messages"].append(
        (
            "assistant",
            f"Best option: {best['airline']} at {best['depart']}, "
            f"${best['price']}, seat preference {preferences.get('seat', 'any')}. Approve?",
        )
    )
    state["sent_keys"].append("booking-options-sent")
    checkpoints["session-9"] = state

    store.put(
        ("users", "mercel", "episodes"),
        "episode-new",
        {
            "task": state["goal"],
            "outcome": "options presented",
            "lesson": "Red eye flights were filtered using episodic memory.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )

    print("Mode: plain Python fallback, install langgraph for the graph version")
    print("Playbook loaded:", BOOKING_PLAYBOOK.splitlines()[0])
    print("Preferences:", preferences)
    print("Episodes loaded:", len(episodes))
    print("Retrieved docs:", retrieved)
    print("Flights offered:", flights)
    print("Assistant:", state["messages"][-1][1])
    print("Checkpoint messages in thread session-9:", len(checkpoints["session-9"]["messages"]))
    print("Checkpoint messages in new thread session-10:", 0)
    print("Episodes after run:", len(read_episodes(store, "mercel")))


if __name__ == "__main__":
    if not run_with_langgraph():
        run_without_langgraph()
