"""
Task 2: Intelligent Travel Planning AI Agent
Architecture: Plan-and-Execute + ReAct executor + Pinecone long-term memory
Short-term memory: LangGraph MemorySaver (checkpointer) ✅
"""

import os
import uuid
from typing import Annotated, Literal, TypedDict, List, Optional
from datetime import datetime

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from pinecone import Pinecone, ServerlessSpec

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from config import settings, SYSTEM_PROMPT
from src.tools import WeatherTool, WebSearchTool, AttractionsTool
from src.rag_engine import MultiHopRAGEngine
from src.logger import init_log, log


# ==================== STATE ====================

class AgentState(TypedDict):
    """
    Shared state flowing through the graph.

    messages   — full conversation history (managed by checkpointer)
    plan       — ordered list of sub-tasks produced by the planner
    plan_index — which sub-task the executor is currently working on
    results    — accumulated sub-task results, fed back into the final answer
    """
    messages:    Annotated[list[BaseMessage], add_messages]
    plan:        list[str]
    plan_index:  int
    results:     list[str]
    city:        str


# ==================== TRAVEL AGENT ====================

class TravelAgent:

    def __init__(self, user_id: str = "default_user"):
        settings.validate()
        init_log()
        self.user_id = user_id

        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            openai_api_key=settings.OPENAI_API_KEY,
        )
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=settings.OPENAI_API_KEY,
        )

        self._init_pinecone()
        self.tools = self._create_tools()
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        # ✅ MemorySaver is the right choice for short-term memory.
        #    It persists the full message history per thread_id across
        #    .invoke() calls so you never need to manage history yourself.
        self.checkpointer = MemorySaver()
        self.agent = self._build_graph()
        self.rag = MultiHopRAGEngine()
        print("   RAG engine: MultiHopRAG (Wikipedia + Wikivoyage)")

        print(f"✅ TravelAgent ready  user={self.user_id}  model={settings.LLM_MODEL}")

    # ------------------------------------------------------------------ #
    #  Pinecone (long-term memory)                                         #
    # ------------------------------------------------------------------ #

    def _init_pinecone(self):
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index_name = "travel-agent-memory"

        existing = [idx.name for idx in self.pc.list_indexes()]
        if self.index_name not in existing:
            self.pc.create_index(
                name=self.index_name,
                dimension=1536,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self.index = self.pc.Index(self.index_name)

    def _store_memory(self, text: str, meta: dict = None):
        meta = meta or {}
        meta.update({"user_id": self.user_id, "timestamp": datetime.now().isoformat(), "text": text})
        vec_id = f"{self.user_id}_{uuid.uuid4().hex[:8]}"
        self.index.upsert(vectors=[{"id": vec_id, "values": self.embeddings.embed_query(text), "metadata": meta}])

    def _retrieve_memory(self, query: str, k: int = 3) -> str:
        try:
            results = self.index.query(
                vector=self.embeddings.embed_query(query),
                filter={"user_id": self.user_id},
                top_k=k,
                include_metadata=True,
            )
            if not results.matches:
                return "No relevant memories found."
            return "\n\n".join(m.metadata.get("text", "") for m in results.matches)
        except Exception as e:
            return f"Memory retrieval error: {e}"

    def _get_preferences(self) -> str:
        try:
            results = self.index.query(
                vector=self.embeddings.embed_query("user preferences"),
                filter={"user_id": self.user_id, "type": "preference"},
                top_k=10,
                include_metadata=True,
            )
            if not results.matches:
                return "No saved preferences."
            return "\n".join(m.metadata.get("text", "") for m in results.matches)
        except Exception:
            return "No saved preferences."
        
    def _extract_city(self, text: str) -> str:
        """
        Extract the destination city from a user message.
        Called once in the planner and stored on state so executor
        doesn't repeat the LLM call on every sub-task.
        """
        response = self.llm.invoke([
            HumanMessage(content=(
                f"Extract just the destination city name from this text. "
                f"One or two words only, nothing else: '{text}'"
            ))
        ])
        return response.content.strip().lower()

    # ------------------------------------------------------------------ #
    #  Tools                                                               #
    # ------------------------------------------------------------------ #

    def _create_tools(self):
        weather_t     = WeatherTool()
        search_t      = WebSearchTool()
        attractions_t = AttractionsTool()
        store         = self._store_memory
        retrieve      = self._retrieve_memory

        @tool
        def get_weather(location: str) -> str:
            """Get current weather for a location."""
            log(f"TOOL | get_weather | location='{location}'")
            result = weather_t.run(location)
            store(f"Weather in {location}: {result}", {"type": "weather", "location": location})
            return result

        @tool
        def web_search(query: str) -> str:
            """Search the web for travel information."""
            log(f"TOOL | web_search | query='{query}'")
            result = search_t.run(query)
            store(f"Search '{query}': {result}", {"type": "search", "query": query})
            return result

        @tool
        def get_attractions(location: str) -> str:
            """Get tourist attractions for a location."""
            log(f"TOOL | get_attractions | location='{location}'")
            result = attractions_t.run(location)
            store(f"Attractions in {location}: {result}", {"type": "attractions", "location": location})
            return result

        @tool
        def retrieve_memory(query: str) -> str:
            """Retrieve previously gathered travel information from long-term memory."""
            log(f"TOOL | retrieve_memory | query='{query}'")
            return retrieve(query)

        @tool
        def save_preference(preference: str) -> str:
            """Persist a user preference for future trips."""
            log(f"TOOL | save_preference | '{preference}'")
            store(f"User preference: {preference}", {"type": "preference"})
            return f"✓ Saved preference: {preference}"

        return [get_weather, web_search, get_attractions, retrieve_memory, save_preference]

    # ------------------------------------------------------------------ #
    #  Graph nodes                                                         #
    # ------------------------------------------------------------------ #

    def _node_planner(self, state: AgentState) -> dict:
        """
        Planner node — inspects the latest user message and produces
        an ordered list of sub-tasks.  Runs ONCE per user turn.
        """
        # Only re-plan when there is no active plan
        if state.get("plan"):
            return {}

        last_human = next(
            (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            "",
        )

        # Pull long-term preferences to inform the plan
        preferences = self._get_preferences()

        planner_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a travel planning assistant. "
             "Break the user's request into a numbered list of concrete sub-tasks. "
             "Each sub-task should be a single, actionable step (e.g. 'Get weather for Tokyo', "
             "'Find top attractions in Tokyo', 'Search for budget hotels in Tokyo'). "
             "Output ONLY the numbered list, nothing else.\n\n"
             "Known user preferences:\n{preferences}"),
            ("human", "{request}"),
        ])

        response = self.llm.invoke(
            planner_prompt.format_messages(preferences=preferences, request=last_human)
        )

        # Parse "1. ...\n2. ...\n3. ..." into a list
        lines = [
            line.split(".", 1)[-1].strip()
            for line in response.content.strip().splitlines()
            if line.strip() and line.strip()[0].isdigit()
        ]

        city = self._extract_city(last_human)
        log(f"PLANNER | city='{city}' | {len(lines)} steps")
        for i, step in enumerate(lines, 1):
            log(f"  {i}. {step}")

        print(f"\n📋 Plan ({len(lines)} steps) for city: {city}")
        for i, step in enumerate(lines, 1):
            print(f"   {i}. {step}")

        return {
            "plan":       lines,
            "plan_index": 0,
            "results":    [],
            "city":       city,
        }

    def _node_executor(self, state: AgentState) -> dict:
        plan    = state["plan"]
        idx     = state["plan_index"]
        current = plan[idx]
        prior   = "\n".join(f"- {r}" for r in state["results"]) or "None yet."

        # City was extracted once by the planner — no extra LLM call needed
        city = state.get("city", "")

        log(f"EXECUTOR | Step {idx+1}/{len(plan)}: '{current}'")

        # Multi-hop RAG: retrieve background context from KB
        # Returns empty string if nothing found — executor degrades gracefully
        kb_context = self.rag.multi_hop_retrieve(current, city=city)

        if kb_context:
            kb_section = (
                f"Background context from travel knowledge base "
                f"(Wikipedia, Wikivoyage):\n\n"
                f"{kb_context}\n\n"
                f"Instructions for tool use:\n"
                f"- The background context above covers general destination knowledge.\n"
                f"- Only call web_search for specific, time-sensitive details NOT "
                f"covered above — current opening hours, live prices, recent events.\n"
                f"- Use get_weather, get_attractions, search_hotels as appropriate.\n\n"
            )
        else:
            kb_section = (
                f"No background context found in knowledge base for this sub-task.\n"
                f"Use your tools and knowledge to complete it.\n\n"
            )

        task_message = HumanMessage(content=(
            f"Sub-task {idx+1}/{len(plan)}: {current}\n\n"
            f"Results from previous sub-tasks:\n{prior}\n\n"
            f"{kb_section}"
            f"Complete this sub-task with a concise, practical summary."
        ))

        response = self.llm_with_tools.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            task_message,
        ])

        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                log(f"  TOOL CALL | {tc['name']} | args: {tc['args']}")
        else:
            log(f"  TOOL CALL | none")

        return {
            "messages":   [task_message, response],
            "plan_index": idx + 1,
            "results":    state["results"] + [
                f"Step {idx+1} ({current}): {response.content}"
            ],
        }

    def _node_tool_caller(self, state: AgentState) -> dict:
        """Pass-through — ToolNode handles actual execution."""
        return {}

    def _node_synthesiser(self, state: AgentState) -> dict:
        """
        Synthesiser node — once all sub-tasks are done, merges results
        into a single, user-facing itinerary and appends it to messages.
        """
        results_text = "\n".join(state["results"])
        last_human   = next(
            (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            "Plan a trip",
        )

        synthesis_prompt = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Original request: {last_human}\n\n"
                f"Gathered information:\n{results_text}\n\n"
                "Now write a complete, well-structured 2-day travel itinerary. "
                "Include timings, practical tips, and any budget notes."
            )),
        ]

        response = self.llm.invoke(synthesis_prompt)

        # Clear the plan so the next user message triggers fresh planning
        return {
            "messages": [response],
            "plan": [],
            "plan_index": 0,
            "results": [],
        }

    # ------------------------------------------------------------------ #
    #  Routing                                                             #
    # ------------------------------------------------------------------ #

    def _route_executor(self, state: AgentState) -> Literal["tools", "advance"]:
        """After the executor, call tools if requested, else advance."""
        last = state["messages"][-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "tools"
        return "advance"

    def _route_advance(self, state: AgentState) -> Literal["executor", "synthesiser"]:
        """After tools return (or executor produced no tool call), decide next step."""
        if state["plan_index"] < len(state["plan"]):
            return "executor"
        return "synthesiser"

    # ------------------------------------------------------------------ #
    #  Graph assembly                                                      #
    # ------------------------------------------------------------------ #

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("planner",     self._node_planner)
        workflow.add_node("executor",    self._node_executor)
        workflow.add_node("tools",       ToolNode(self.tools))
        workflow.add_node("synthesiser", self._node_synthesiser)

        def _noop(state):
            return {}
        
        workflow.add_node("advance", _noop)

        # Entry: always plan first
        workflow.add_edge(START, "planner")
        workflow.add_edge("planner", "executor")

        # Executor → tools or advance
        workflow.add_conditional_edges(
            "executor",
            self._route_executor,
            {"tools": "tools", "advance": "advance"},
        )

        # After tools, re-enter executor for the same sub-task
        # (ReAct loop: executor → tools → executor until no more tool calls)
        workflow.add_edge("tools", "advance")

        # "advance" is a virtual label — wire it to the routing function
        workflow.add_conditional_edges(
            "advance",   # this label is never a real node; use a pass-through
            self._route_advance,
            {"executor": "executor", "synthesiser": "synthesiser"},
        )

        workflow.add_edge("synthesiser", END)

        return workflow.compile(checkpointer=self.checkpointer)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def chat(self, user_input: str) -> str:
        """Send a message and get back the agent's itinerary."""
        config = {"configurable": {"thread_id": self.user_id}}

        # ✅ Only inject SystemMessage on the very first turn.
        #    On subsequent turns the checkpointer already holds it.
        state = self.checkpointer.get(config)
        is_first_turn = state is None or not state.get("channel_values", {}).get("messages")

        initial_messages = []
        if is_first_turn:
            initial_messages.append(SystemMessage(content=SYSTEM_PROMPT))
        initial_messages.append(HumanMessage(content=user_input))

        result = self.agent.invoke({"messages": initial_messages}, config)
        return result["messages"][-1].content

    def get_memory_stats(self):
        stats    = self.index.describe_index_stats()
        config   = {"configurable": {"thread_id": self.user_id}}
        state    = self.checkpointer.get(config)
        n_msgs   = len(state["channel_values"]["messages"]) if state else 0
        print(f"\n📊 Memory stats")
        print(f"   Pinecone vectors : {stats.total_vector_count}")
        print(f"   Conversation turns: {n_msgs}")
        print(f"   User ID          : {self.user_id}")


# ==================== MAIN ====================

def main():
    print("=" * 60)
    print("        🌍 TRAVEL PLANNING AI AGENT")
    print("        Plan-and-Execute + Pinecone memory")
    print("=" * 60)

    try:
        agent = TravelAgent(user_id="demo_user")
    except Exception as e:
        print(f"❌ Init failed: {e}")
        return

    print("\n💬 Try: 'Plan a 2-day trip to Tokyo on a budget'\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "q"):
                print("👋 Goodbye!")
                break
            if user_input.lower() == "stats":
                agent.get_memory_stats()
                continue

            print("\n💭 Planning...\n")
            response = agent.chat(user_input)
            print(f"🤖 Agent:\n{response}\n")
            print("=" * 60)

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break


if __name__ == "__main__":
    main()