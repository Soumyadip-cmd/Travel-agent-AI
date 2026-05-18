"""
Task 2: Intelligent Travel Planning AI Agent with ReAct
Using Pinecone for vector storage
"""

import os
from typing import Annotated, Literal, TypedDict, List
from datetime import datetime
import uuid

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from pinecone import Pinecone, ServerlessSpec

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from config import settings, SYSTEM_PROMPT
from src.tools import WeatherTool, WebSearchTool, AttractionsTool


# ==================== STATE DEFINITION ====================

class AgentState(TypedDict):
    """State for the agent graph"""
    messages: Annotated[list[BaseMessage], add_messages]


# ==================== TRAVEL AGENT ====================

class TravelAgent:
    """Travel planning agent with tool use capabilities"""
    
    def __init__(self, user_id: str = "default_user"):
        """Initialize the travel planning agent"""
        
        # Validate configuration
        settings.validate()
        
        self.user_id = user_id
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            openai_api_key=settings.OPENAI_API_KEY
        )
        
        # Initialize embeddings for memory
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=settings.OPENAI_API_KEY
        )
        
        # Initialize Pinecone
        self._init_pinecone()
        
        # Initialize tools
        self.tools = self._create_tools()
        
        # Bind tools to LLM
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        self.checkpointer = MemorySaver()
        
        # Create agent
        self.agent = self._create_agent()
        
        print("✅ Travel Agent initialized successfully")
        print(f"   User ID: {self.user_id}")
        print(f"   LLM Model: {settings.LLM_MODEL}")
        print(f"   Embedding Model: text-embedding-3-small")
        print(f"   Vector DB: Pinecone")
    
    def _init_pinecone(self):
        """Initialize Pinecone vector database"""
        
        # Initialize Pinecone client
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        
        # Index configuration
        self.index_name = "travel-agent-memory"
        
        # Check if index exists, create if not
        existing_indexes = [index.name for index in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            print(f"   Creating new Pinecone index: {self.index_name}")
            
            self.pc.create_index(
                name=self.index_name,
                dimension=1536,  # text-embedding-3-small dimensions
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            print(f"   ✓ Index created successfully")
        else:
            print(f"   ✓ Connected to existing index: {self.index_name}")
        
        # Connect to index
        self.index = self.pc.Index(self.index_name)
    
    def _store_in_memory(self, text: str, metadata: dict = None):
        """Store information in Pinecone"""
        if metadata is None:
            metadata = {}
        
        # Add user_id and timestamp to metadata
        metadata["user_id"] = self.user_id
        metadata["timestamp"] = datetime.now().isoformat()
        metadata["text"] = text  # Store text in metadata for retrieval
        
        # Generate embedding
        embedding = self.embeddings.embed_query(text)
        
        # Create unique ID
        vector_id = f"{self.user_id}_{uuid.uuid4().hex[:8]}_{int(datetime.now().timestamp())}"
        
        # Upsert to Pinecone
        self.index.upsert(
            vectors=[
                {
                    "id": vector_id,
                    "values": embedding,
                    "metadata": metadata
                }
            ]
        )
    
    def _retrieve_from_memory(self, query: str, k: int = 3) -> str:
        """Retrieve information from Pinecone"""
        try:
            # Generate query embedding
            query_embedding = self.embeddings.embed_query(query)
            
            # Query Pinecone with user_id filter
            results = self.index.query(
                vector=query_embedding,
                filter={"user_id": self.user_id},
                top_k=k,
                include_metadata=True
            )
            
            # Extract text from results
            if not results.matches:
                return "No relevant information in memory."
            
            retrieved_texts = [
                match.metadata.get("text", "") 
                for match in results.matches
            ]
            
            return "\n\n".join(retrieved_texts)
            
        except Exception as e:
            print(f"Error retrieving from memory: {e}")
            return "No relevant information in memory."
    
    def _get_user_preferences(self) -> str:
        """Retrieve user preferences from Pinecone"""
        try:
            # Create a preference query
            query_embedding = self.embeddings.embed_query("user preferences")
            
            results = self.index.query(
                vector=query_embedding,
                filter={
                    "user_id": self.user_id,
                    "type": "preference"
                },
                top_k=10,
                include_metadata=True
            )
            
            if not results.matches:
                return "No saved preferences yet."
            
            preferences = [
                match.metadata.get("text", "")
                for match in results.matches
            ]
            
            return "\n".join(preferences)
            
        except Exception as e:
            return "No saved preferences yet."
    
    def _create_tools(self):
        """Create LangChain tools from our custom tools"""
        # Initialize tool instances
        weather_tool_instance = WeatherTool()
        search_tool_instance = WebSearchTool()
        attractions_tool_instance = AttractionsTool()
        
        # Wrap in LangChain tool decorators
        @tool
        def get_weather(location: str) -> str:
            """Get current weather information for a location.
            
            Args:
                location: City name or location to get weather for
            """
            result = weather_tool_instance.run(location)
            # Store in memory
            self._store_in_memory(
                f"Weather in {location}: {result}",
                {"type": "weather", "location": location}
            )
            return result
        
        @tool
        def web_search(query: str) -> str:
            """Search the web for information.
            
            Args:
                query: Search query string
            """
            result = search_tool_instance.run(query)
            # Store in memory
            self._store_in_memory(
                f"Search '{query}': {result}",
                {"type": "search", "query": query}
            )
            return result
        
        @tool
        def get_attractions(location: str) -> str:
            """Get tourist attractions and points of interest for a location.
            
            Args:
                location: City or location to get attractions for
            """
            result = attractions_tool_instance.run(location)
            # Store in memory
            self._store_in_memory(
                f"Attractions in {location}: {result}",
                {"type": "attractions", "location": location}
            )
            return result
        
        @tool
        def retrieve_memory(query: str) -> str:
            """Retrieve previously gathered information from memory.
            
            Args:
                query: What to search for in memory
            """
            return self._retrieve_from_memory(query)
        
        @tool
        def save_preference(preference: str) -> str:
            """Save user preference for future trips.
            
            Args:
                preference: User preference to remember
            """
            self._store_in_memory(
                f"User preference: {preference}",
                {"type": "preference"}
            )
            return f"✓ Saved: {preference}"
        
        return [get_weather, web_search, get_attractions, retrieve_memory, save_preference]
    
    def _create_agent(self):
        """Create the ReAct agent using LangGraph"""
        
        # Define the function that calls the model
        def call_model(state: AgentState):
            messages = state["messages"]
            response = self.llm_with_tools.invoke(messages)
            return {"messages": [response]}
        
        # Define the conditional edge logic
        def should_continue(state: AgentState) -> Literal["tools", "end"]:
            messages = state["messages"]
            last_message = messages[-1]
            
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                return "tools"
            return "end"
        
        # Build the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("agent", call_model)
        workflow.add_node("tools", ToolNode(self.tools))
        
        # Add edges
        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                "end": END
            }
        )
        workflow.add_edge("tools", "agent")
        
        # Compile
        return workflow.compile(checkpointer=self.checkpointer)
    
    def chat(self, user_input: str) -> str:
        """Process user input and return agent response"""
        try:
            # ✅ NEW: Use thread_id for conversation tracking
            config = {
                "configurable": {
                    "thread_id": self.user_id  # Each user has their own thread
                }
            }
            
            # ✅ NEW: Just pass the current message
            # Checkpointer handles history automatically
            initial_state = {
                "messages": [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=user_input)
                ]
            }
            
            # Run agent with config
            result = self.agent.invoke(initial_state, config)
            
            # Extract final response
            final_message = result["messages"][-1]
            return final_message.content
            
        except Exception as e:
            return f"Error processing request: {str(e)}"
        
    def get_conversation_history(self) -> List[BaseMessage]:
        """Get conversation history from checkpointer"""
        try:
            config = {"configurable": {"thread_id": self.user_id}}
            
            # Get state from checkpointer
            state = self.checkpointer.get(config)
            
            if state and "messages" in state:
                return state["messages"]
            return []
        except:
            return []
    
    def get_memory_stats(self):
        """Get statistics"""
        try:
            stats = self.index.describe_index_stats()
            messages = self.get_conversation_history()
            
            print(f"\n📊 Memory Statistics:")
            print(f"   Total vectors in index: {stats.total_vector_count}")
            print(f"   Index fullness: {stats.index_fullness * 100:.4f}%")
            print(f"   User ID: {self.user_id}")
            print(f"   Conversation turns: {len(messages)}")
            
        except Exception as e:
            print(f"Error getting stats: {e}")
    
    def clear_user_memory(self):
        """Clear all memories for this user"""
        try:
            # Note: Pinecone doesn't support delete by metadata filter directly
            # This is a simplified version - in production, you'd track vector IDs
            print(f"⚠️  To fully clear memory, delete and recreate the index")
            print(f"   Or implement vector ID tracking for selective deletion")
        except Exception as e:
            print(f"Error clearing memory: {e}")


def main():
    """Main function for testing"""
    print("="*70)
    print(" "*15 + "🌍 TRAVEL PLANNING AI AGENT 🌍")
    print(" "*20 + "Powered by ReAct + Pinecone")
    print("="*70)
    print()
    
    # Initialize agent
    try:
        agent = TravelAgent(user_id="demo_user")
    except Exception as e:
        print(f"❌ Failed to initialize agent: {e}")
        print("\nMake sure you have:")
        print("  1. Set OPENAI_API_KEY in your .env file")
        print("  2. Set PINECONE_API_KEY in your .env file")
        print("  3. Installed required packages: pip install -r requirements.txt")
        return
    
    print()
    print("🤖 Agent ready! I can help you plan amazing trips!")
    print()
    print("📝 Examples:")
    print("   • 'Plan a 2-day trip to Tokyo'")
    print("   • 'I want to visit Paris for 2 days, I love museums'")
    print("   • 'Create a Singapore itinerary, I'm on a budget'")
    print()
    print("⌨️  Commands:")
    print("   • 'quit' or 'exit' - Exit the program")
    print("   • 'stats' - Show memory statistics")
    print()
    print("="*70)
    print()
    
    # Interactive loop
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye! Happy travels!")
                break
            
            if user_input.lower() == 'stats':
                agent.get_memory_stats()
                print()
                continue
            
            # Process user input
            print(f"\n💭 Thinking... (This may take a moment)\n")
            
            response = agent.chat(user_input)
            
            print(f"🤖 Agent:\n")
            print(response)
            print()
            print("="*70)
            print()
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye! Happy travels!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again.\n")


if __name__ == "__main__":
    main()