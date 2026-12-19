# Memory in agentic AI systems with LangGraph

In an agentic AI system, memory is not one thing. It is a set of stores with different lifetimes, write rules, and retrieval methods.

LangGraph gives you two main building blocks:

- Checkpointers for thread state.
- Stores for long term memory across threads.

This lesson maps each memory type to a real LangGraph harness. The companion example is [`memory_langgraph_example.py`](memory_langgraph_example.py).

## 1. Working memory

Working memory is what the agent holds during one run: the current goal, the plan, recent tool results, and intermediate state.

In LangGraph, working memory is the graph state.

```python
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    goal: str
    plan: list[str]
    tool_results: list[dict]
    current_step: int
```

Each node reads state and returns a partial update. LangGraph merges updates with reducers. For example, `add_messages` appends messages instead of replacing them.

Keep working memory small and structured. Extract the useful fields from raw tool output before the next model call. If messages grow forever, cost and latency grow and the model starts missing the important parts.

## 2. Short term memory, also called thread memory

Short term memory is the conversation history for one thread or session. It lets the agent resume after a pause, a crash, a human approval step, or a later message in the same conversation.

In LangGraph, short term memory is the checkpointer.

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "user-123-session-9"}}
graph.invoke(
    {"messages": [("user", "Book the cheapest flight to Chicago")]},
    config,
)
```

Every step writes a checkpoint: state values, next node, pending writes, and metadata. The `thread_id` is the key. The same thread_id means the same conversation memory. A new thread_id starts fresh unless long term memory is loaded.

`MemorySaver` is for local development. A real system uses `PostgresSaver` so checkpoints survive restarts and can be shared across workers. Checkpointing is also what makes human in the loop work: the graph pauses at an interrupt, the checkpoint is saved, and the run resumes from that state.

Thread memory needs a budget. Trim or summarize old messages before calling the model. A common pattern is: keep the system prompt, keep a running summary of older turns, and keep the last N messages verbatim.

## 3. Long term semantic memory

Semantic memory is durable facts about the user, the business, or the world: preferences, profile fields, account details, product facts, and policies. It survives across sessions.

In LangGraph, long term memory is the store, usually with namespaces.

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
graph = builder.compile(checkpointer=checkpointer, store=store)
```

Inside a node, read and write namespaced records.

```python
def load_profile(state, config, *, store):
    user_id = config["configurable"]["user_id"]
    item = store.get(("users", user_id, "profile"), "preferences")
    prefs = item.value if item else {}
    return {"tool_results": [{"preferences": prefs}]}

def save_preference(state, config, *, store):
    user_id = config["configurable"]["user_id"]
    store.put(
        ("users", user_id, "profile"),
        "preferences",
        {"seat": "aisle", "airport": "DCA", "meal": "vegetarian"},
    )
    return {}
```

Namespaces matter. `("users", user_id, "profile")` keeps one user's facts separate from another user's facts. The key inside the namespace identifies the record.

Write semantic memory deliberately, not on every turn. Extract candidate facts, check them against existing facts, and write only durable changes. "I moved to Austin" updates the profile. "I am tired today" does not.

In production, use `PostgresStore` instead of `InMemoryStore`.

## 4. Episodic memory

Episodic memory is memory of past events and outcomes: what happened, when, what worked, and what failed. It is how an agent learns from prior runs without retraining the model.

Store one record per episode in the long term store or in a database table.

```python
store.put(
    ("users", user_id, "episodes"),
    "2026-12-19-flight-booking",
    {
        "task": "book flight to Chicago",
        "outcome": "success",
        "airline": "United",
        "price": 214,
        "lesson": "User rejected red eye flights even when cheaper.",
        "timestamp": "2026-12-19T11:00:00-05:00",
    },
)
```

At the start of a similar task, search episodes for relevant past outcomes and put the top few into working memory.

Semantic memory says "user prefers aisle seats." Episodic memory says "last time we booked a red eye, the user cancelled it."

## 5. Procedural memory

Procedural memory is memory of how to do things: system prompts, tool use rules, skills, playbooks, routing rules, and learned procedures.

In LangGraph, procedural memory mostly lives in code and configuration: node prompts, tool definitions, conditional edges, and skill files loaded into context when relevant.

```python
def route_after_search(state):
    if state["tool_results"] and state["tool_results"][-1]["flights"]:
        return "present_options"
    return "ask_clarifying_question"
```

That routing function is procedural memory in code form. A skill file that says "for refund requests, check order age first, then payment method, then escalate over $500" is procedural memory in text form.

Some systems store learned procedures in the long term store, for example a successful sequence of tool calls for a repeated task. Review a stored procedure before it becomes a standing rule, or one bad run becomes permanent behaviour.

## 6. Retrieval memory, usually RAG

Retrieval memory is external knowledge the agent searches at run time: documents, manuals, tickets, code, past emails, and product catalogues. In practice it is a search index, not a profile store.

In a LangGraph harness, retrieval is a node or a tool.

```python
def retrieve_docs(state):
    query = state["messages"][-1].content
    docs = vector_store.similarity_search(query, k=5)
    return {"tool_results": [{"docs": [d.page_content for d in docs]}]}
```

Retrieved text enters working memory for this run only. It does not become a durable fact unless a later step writes it to semantic or episodic memory with a source.

LangGraph stores can also support semantic search over stored items when configured with an embedding index. That lets the agent search "what do I know about this user's travel preferences" instead of fetching an exact key.

## 7. Entity memory

Entity memory is structured memory about named things: people, companies, orders, devices, and projects. It is a subtype of semantic memory, separated because entities need IDs, relationships, and update rules.

```python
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
```

Entity memory prevents the agent from mixing up two people with the same first name, or treating a company policy as a user preference.

## 8. Cache and scratchpad memory

Cache memory is short lived operational memory: cached API responses, rate limit counters, idempotency keys, and per run scratch notes. It belongs in Redis, a database, or graph state with a time to live, not in long term memory.

Use it to avoid repeat tool calls inside one run and to make retries safe. For example, before sending an email, store an idempotency key for that run so a retry does not send it twice.

## How it fits together in one run

Take a travel booking agent.

At run start, the graph loads semantic memory: user profile and preferences from the store. It loads episodic memory: past trips and rejected options. It loads procedural memory: the booking playbook and tool rules. Those go into working memory, the graph state.

During the run, each node updates working memory. The checkpointer saves thread state after each step, so the conversation can pause for user approval and resume later.

When the user says "actually, I live in Austin now," a memory write node updates semantic memory in the store. When the booking succeeds, an episode record is written with the outcome and the lesson.

When the run ends, working memory is discarded, thread checkpoints remain for that conversation, and long term records remain for future sessions.

## Design rules

Keep lifetimes separate. Working memory is per run. Thread memory is per conversation. Long term memory is per user or per entity. Mixing them causes the classic bug where a temporary tool result becomes a permanent fact.

Write less than you read. Most turns should not create long term memory. Write durable facts, outcomes, and corrections. Do not write every message twice, once in checkpoints and again as a fact.

Give every long term record a source and a timestamp. When facts conflict, the newer confirmed fact wins. Replace the old fact or mark it superseded. Do not leave both beside each other.

Namespace by owner from day one. User memory, company memory, and global knowledge need different namespaces and different access rules. This is also the privacy boundary.

Test memory like code:

- Resume after an interrupt.
- A new thread does not leak old thread state.
- A preference update overwrites the old value.
- Episode retrieval returns relevant past runs.
- One user cannot read another user's namespace.

## Summary

LangGraph state is working memory. The checkpointer is short term thread memory. The store is long term semantic and episodic memory. Prompts and graph structure are procedural memory. Vector search is retrieval memory.

A production harness uses Postgres for checkpoints and store, trims or summarizes thread history, and writes long term memory only through explicit, tested write paths.
