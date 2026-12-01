"""
Lesson 05 - Agentic RAG（Ollama + LangChain 開源版）

使用 Ollama 本機開源模型搭配 LangChain / LangGraph（開源 agent 框架）
示範 Agentic RAG 模式。全部在本機執行，不需要雲端 API Key。

事前準備：
1. 安裝 Ollama：https://ollama.com/download
2. 下載支援 tool calling 的模型：
       ollama pull qwen3:8b
   其他可選：llama3.1:8b、qwen2.5:7b、mistral-nemo、gpt-oss:20b
3. 確認 Ollama 服務已啟動（預設 http://localhost:11434）
4. 安裝套件：
       pip install langchain langchain-ollama langgraph python-dotenv

可用環境變數（或寫在 .env）：
    OLLAMA_BASE_URL  預設 http://localhost:11434
    OLLAMA_MODEL     預設 qwen3:8b

執行：
    python 05-python-ollama-langchain.py
"""

import asyncio
import os

import dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

dotenv.load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")


# ---------------------------------------------------------------------------
# 知識庫與搜尋工具
# 在 Agentic RAG 中，外部資料來源被包裝成 agent 可隨時呼叫的工具。
# 正式環境可換成 Chroma、FAISS、Qdrant 等開源向量資料庫。
# ---------------------------------------------------------------------------
TRAVEL_KNOWLEDGE_BASE = {
    "Barcelona": "Barcelona is Spain's cosmopolitan capital of Catalonia. Best visited Mar-May or Sep-Nov. Known for Gaudí architecture, La Rambla, beaches. Average daily cost: $150-200.",
    "Tokyo": "Tokyo is Japan's capital, mixing ultramodern with traditional. Best visited Mar-Apr (cherry blossoms) or Oct-Nov. Known for Shibuya, temples, sushi. Average daily cost: $200-250.",
    "Paris": "Paris is France's capital and a global center for art, fashion, and culture. Best visited Apr-Jun or Sep-Oct. Known for Eiffel Tower, Louvre, cuisine. Average daily cost: $180-250.",
    "Cape Town": "Cape Town sits on South Africa's southwest tip. Best visited Nov-Mar. Known for Table Mountain, wine regions, wildlife. Average daily cost: $100-150.",
}


@tool
def search_travel_knowledge(query: str) -> str:
    """Search the travel knowledge base for destination information.

    Args:
        query: The search query about a travel destination (a destination name or keywords).
    """
    results = []
    for destination, info in TRAVEL_KNOWLEDGE_BASE.items():
        if query.lower() in destination.lower() or any(
            word in info.lower() for word in query.lower().split()
        ):
            results.append(f"**{destination}**: {info}")
    return (
        "\n\n".join(results)
        if results
        else "No matching destinations found in the knowledge base."
    )


def show_run(result: dict) -> None:
    """印出工具呼叫過程與最終答案，方便觀察 agent 的檢索行為。"""
    for m in result["messages"]:
        if m.type == "ai" and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                print(f"🔧 呼叫工具: {tc['name']}({tc['args']})")
    print("\n" + "=" * 60 + "\n")
    print(result["messages"][-1].content)


async def main() -> None:
    # 建立 Ollama 聊天模型（temperature 設低，讓工具呼叫更穩定）
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )

    # 快速測試連線
    print(f"[連線測試] {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}")
    print(llm.invoke("Say hi in one short sentence.").content)

    # -----------------------------------------------------------------------
    # 範例 1：回答前一定先檢索的 RAG agent
    # -----------------------------------------------------------------------
    print("\n" + "#" * 60)
    print("# 範例 1：Agentic RAG")
    print("#" * 60)

    agent = create_agent(
        model=llm,
        tools=[search_travel_knowledge],
        name="TravelRAGAgent",
        system_prompt="""You are a knowledgeable travel advisor. Before answering questions about destinations:
1. ALWAYS search the travel knowledge base first
2. Base your answers on retrieved information
3. If information is not in the knowledge base, say so clearly
4. Provide specific details like costs, best seasons, and highlights.""",
    )

    result = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "I'm interested in visiting somewhere with great architecture. What destinations would you recommend?",
                }
            ]
        }
    )
    show_run(result)

    # -----------------------------------------------------------------------
    # 範例 2：迭代檢索 — Maker-Checker 模式
    # Maker：先檢索並草擬回答；Checker：再次檢索以驗證細節或補足缺漏。
    # -----------------------------------------------------------------------
    print("\n" + "#" * 60)
    print("# 範例 2：Maker-Checker 迭代檢索")
    print("#" * 60)

    checker_agent = create_agent(
        model=llm,
        tools=[search_travel_knowledge],
        name="TravelRAGCheckerAgent",
        system_prompt="""You are a meticulous travel advisor who double-checks recommendations.
When answering travel questions:
1. Search for relevant destinations first
2. For each destination found, search again with the destination name to get full details
3. Compare the options using verified information
4. Present a final recommendation with specific costs, best travel times, and highlights
5. If any detail seems incomplete, search once more to confirm before responding.""",
    )

    result = await checker_agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "I have a $175/day budget and want to travel in April. Which destinations fit my budget and timing?",
                }
            ]
        }
    )
    show_run(result)


if __name__ == "__main__":
    asyncio.run(main())
