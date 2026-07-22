from langgraph.graph import StateGraph, START
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

chatbot = None


# Database setup for storing chat history
import sqlite3

conn = sqlite3.connect("chat.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute(
    """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    role TEXT,
    content TEXT
)
"""
)
conn.commit()

retriever = None  # initially empty


def create_retriever(file_path):
    global retriever

    # Load PDF
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # Vector store
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})


# tools
@tool
def rag_tool(query):
    """
    Retrieve relevant information from the pdf document.
    Use this tool when the user asks factual / conceptual questions
    that might be answered from the stored documents.
    """
    result = retriever.invoke(query)

    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {"query": query, "context": context, "metadata": metadata}


ddg = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """Use for latest or real-time information"""
    return ddg.run(query)


llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash", google_api_key="your_api_key_here"
)


# MCP client for local FastMCP server
client = MultiServerMCPClient(
    {
        '''"math": {
            "transport": "stdio",
            "command": "C:\\Users\\Likhit Gaikwad\\AppData\\Roaming\\Python\\Python310\\Scripts\\uv.exe",
            "args": [
                "run",
                "fastmcp",
                "run",
                "C:\\Users\\Likhit Gaikwad\\Desktop\\mcp-math-server\\main.py",
            ],
        },'''

        "expense": {
            "transport": "streamable_http",
            "url": "https://binding-white-wolf.fastmcp.app/mcp",
            "headers": {
                "Authorization": "Bearer fmcp_h-ZjwngXZbZc1fcJ8VjIpMFbT2whvXz1ttMtDzMKYyg"
            },
        },
    }
)


# state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def build_graph():

    tools = await client.get_tools()
    tools.append(rag_tool)
    tools.append(web_search)

    print(tools)

    llm_with_tools = llm.bind_tools(tools)

    # nodes
    async def chat_node(state: ChatState):

        messages = state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    # defining graph and nodes
    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    # defining graph connections
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    global chatbot
    chatbot = graph.compile()
    return chatbot


async def main():

    chatbot = await build_graph()

    # running the graph
    user_input = input("Enter your query: ")

    result = await chatbot.ainvoke({"messages": [HumanMessage(content=user_input)]})
    print(result["messages"][-1].content)


# initialize globally when file is imported
if chatbot is None:
    chatbot = asyncio.run(build_graph())

if __name__ == "__main__":
    asyncio.run(main())
