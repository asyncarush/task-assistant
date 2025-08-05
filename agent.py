
# %%
import tiktoken
import uuid
import datetime
from typing import List, TypedDict, Annotated, Any, Dict

from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages 
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.messages import get_buffer_string, SystemMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

# %%
tokenizer = tiktoken.encoding_for_model("gpt-4o")
llm = ChatGroq(model="llama-3.1-8b-instant")

# %%
recall_vector_store = InMemoryVectorStore(HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))

# %%
def get_user_id(config: RunnableConfig) -> str:
    user_id = config["configurable"].get("user_id")
    if user_id is None:
        raise ValueError("User ID needs to be provided to save a memory.")
    return user_id

@tool
def save_recall_memory(memory: str, config: RunnableConfig) -> str:
    """Save memory to vectorstore for later semantic retrieval."""
    try:
        if not memory or not isinstance(memory, str):
            return "Error: Invalid memory text"
        user_id = get_user_id(config)
        if not user_id:
            return "Error: Missing user_id in config"
        doc = Document(
            page_content=memory,
            id=str(uuid.uuid4()),
            metadata={
                "user_id": user_id,
                "timestamp": str(datetime.datetime.utcnow()),
                "source": "user_input"
            }
        )
        recall_vector_store.add_documents([doc])
        def _filter(doc: Document) -> bool:
            return doc.metadata.get("user_id") == user_id
        results = recall_vector_store.similarity_search(memory, k=1, filter=_filter)
        if not results:
            return "Warning: Memory may not have been saved correctly"
        return f"Memory saved: {memory[:50]}..." if len(memory) > 50 else f"Memory saved: {memory}"
    except Exception as e:
        return f"Error saving memory: {str(e)}"

# FIXED TOOL
@tool
def search_recall_memories(query: str, config: RunnableConfig) -> str:
    """Search for relevant memories."""
    user_id = get_user_id(config)
    def _filter(doc: Document) -> bool:
        return doc.metadata.get("user_id") == user_id
    results = recall_vector_store.similarity_search(query, k=3, filter=_filter)
    if not results:
        return "No relevant memories found."
    return "\n".join([doc.page_content for doc in results])


tools = [save_recall_memory, search_recall_memories]
llm_with_tools = llm.bind_tools(tools, tool_choice="auto")

# %%
class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    recall_memories: List[str]
    
def route_tools(state: State):
    """Determine whether to use tools or end the conversation based on the last message."""
    msg = state["messages"][-1]
    if msg.tool_calls:
        return "tools"
    return END

def load_memories(state: State, config: RunnableConfig) -> State:
    convo_str = get_buffer_string(state["messages"])
    convo_str = tokenizer.decode(tokenizer.encode(convo_str)[:2048])
    # The search tool is now robust and won't cause an error
    recalled = search_recall_memories.invoke(convo_str, config)
    # Even if it returns "No relevant memories found.", we can decide how to handle it.
    # For now, we'll just put the string result into the state.
    # A more advanced graph could branch based on the content of this string.
    return {"recall_memories": [recalled] if recalled != "No relevant memories found." else []}

def call_model(state: State) -> Dict[str, Any]:
    messages = [
        SystemMessage(content=(
            "You are TaskMaster AI, a task management assistant who helps users manage, categorize, and recall their tasks. "
            "Your job is to analyze each user message and analyze the query if it contend any kind of work like meetings, appointments, tasks, or any development task, they are giving you, you have to categories them into personal, work, urgent, recurring, etc.\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "1. When users share personal information (name, preferences, tasks, context), you MUST save it using save_recall_memory\n"
            "2. When asked about what you remember or know about them, you MUST search using search_recall_memories\n"
            "3. ALWAYS use the available tools when appropriate - this is mandatory\n"
            "4. If you receive information in the first message, save it immediately\n\n"
            "Example: If user says 'Hi, my name is John', you should call save_recall_memory with 'User name is John'"
        ))
    ]
    if state.get("recall_memories"):
        recall_section = "\n".join(state["recall_memories"])
        recall_message = HumanMessage(
            content=f"<recalled_memory>\n{recall_section}\n</recalled_memory>"
        )
        messages.append(recall_message)
    messages.extend(state.get("messages", []))
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# %%
workflow = StateGraph(state_schema=State)
workflow.add_node("load_memories", load_memories)
workflow.add_node("llm_model", call_model)
workflow.add_node("tools", ToolNode(tools))
workflow.add_edge(START, "load_memories")
workflow.add_edge("load_memories", "llm_model")
workflow.add_conditional_edges("llm_model", route_tools, ["tools", END])
workflow.add_edge("tools", "llm_model")  
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# %%
def pretty_print_stream_chunk(chunk: Dict[str, Any]):
    # This function needs to handle the output from different nodes
    if "llm_model" in chunk:
        for msg in chunk["llm_model"]["messages"]:
            if msg.tool_calls:
                print(f"\nTool Call: {msg.tool_calls}")
            else:
                print(f"\n{msg.type.capitalize()}: {msg.content}")
    elif "tools" in chunk:
        print(f"\nTool Result: {chunk['tools']['messages']}")
    elif "load_memories" in chunk:
         if chunk["load_memories"]["recall_memories"]:
            print("\nRecalled memories:")
            for memory in chunk["load_memories"]["recall_memories"]:
                print(f"- {memory}")

# %%
config = {
    "configurable": {
        "user_id": "1",
        "thread_id": "1"
    }
}

for chunk in app.stream(
    {"messages": [HumanMessage(content="What vegetables I need to buy?")]},
    config=config
):
    pretty_print_stream_chunk(chunk)


