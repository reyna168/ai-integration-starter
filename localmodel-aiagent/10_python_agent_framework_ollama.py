"""
Lesson 10 - AI Agents in Production (Ollama 版本)

使用 Microsoft Agent Framework (Python) + 本地 Ollama 模型,示範三個正式環境的重點:
  1. Observability  - 為 agent 呼叫加上計時
  2. Evaluation     - 用 evaluator agent 替回應打分數
  3. Cost management - 控制 token 與硬體資源使用

事前準備:
    1. 安裝並啟動 Ollama (https://ollama.com)
    2. 下載支援 tool calling 的模型:
           ollama pull llama3.2      # 或 qwen3:4b
    3. 安裝套件:
           pip install agent-framework-ollama python-dotenv -U --pre

.env 設定(皆為選填,以下為預設值):
    OLLAMA_HOST=http://localhost:11434
    OLLAMA_MODEL=llama3.2
"""

import asyncio
import os
import time
from typing import Annotated

import dotenv
from agent_framework import tool
from agent_framework.ollama import OllamaChatClient

dotenv.load_dotenv()

host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
model_name = os.getenv("OLLAMA_MODEL", "llama3.2")

print(f"Using Ollama at {host} with model '{model_name}'")

# 建立 Ollama client(完全在本機執行,不需要雲端憑證)
client = OllamaChatClient(
    host=host,
    model=model_name,  # 若你安裝的版本報錯,可改用 model_id=model_name
)


# ---------------------------------------------------------------------------
# 旅遊工具(資料為寫死的範例資料)
# ---------------------------------------------------------------------------
@tool(approval_mode="never_require")
def get_flight_info(destination: Annotated[str, "The destination city"]) -> str:
    """Get flight information for a destination."""
    flights = {
        "Paris": "BA 304, 08:30-11:45, $350",
        "Tokyo": "JL 044, 11:00-07:00+1, $890",
        "Barcelona": "VY 7821, 07:15-10:30, $280",
    }
    return flights.get(destination, f"No flights found to {destination}")


@tool(approval_mode="never_require")
def get_activity_suggestions(destination: Annotated[str, "The destination city"]) -> str:
    """Get activity suggestions for a destination."""
    activities = {
        "Paris": "Louvre Museum, Eiffel Tower, Seine River Cruise, Montmartre walking tour",
        "Tokyo": "Senso-ji Temple, Tsukiji Market tour, Shibuya Crossing, teamLab Borderless",
        "Barcelona": "Sagrada Familia, Park Güell, La Boqueria Market, Gothic Quarter walk",
    }
    return activities.get(destination, f"No activities found for {destination}")


async def main() -> None:
    # -----------------------------------------------------------------------
    # 1. Observable agent:簡單的計時監控
    #    正式環境可改接 OpenTelemetry 等追蹤系統
    # -----------------------------------------------------------------------
    agent = client.as_agent(
        tools=[get_flight_info, get_activity_suggestions],
        name="TravelAgent",
        instructions=(
            "You are a helpful travel agent. Use the available tools to help users "
            "plan their trips. Provide comprehensive, actionable travel advice."
        ),
    )

    start_time = time.time()
    response = await agent.run(
        "I want to plan a day trip in Paris. What flights and activities do you recommend?",
    )
    elapsed = time.time() - start_time
    print(f"Response ({elapsed:.2f}s):\n{response}\n")

    # -----------------------------------------------------------------------
    # 2. Evaluation:用第二個 agent 當評審
    #    注意:小型本地模型的評分穩定度可能不如大型模型,
    #    可考慮用較大的模型(如 8B 以上)來當 evaluator。
    # -----------------------------------------------------------------------
    evaluator = client.as_agent(
        name="ResponseEvaluator",
        instructions="""You evaluate travel agent responses on these criteria:
1. Completeness (1-5): Did it cover flights AND activities?
2. Accuracy (1-5): Is the information consistent?
3. Helpfulness (1-5): Would a traveler find this actionable?
4. Overall Score (1-5)
Provide scores and a brief explanation for each.""",
    )

    evaluation = await evaluator.run(f"Evaluate this travel agent response:\n\n{response}")
    print(f"Evaluation:\n{evaluation}")

    # -----------------------------------------------------------------------
    # 3. Cost management 策略(說明)
    #    Ollama 本地執行沒有 API 費用,但 token 用量仍影響延遲與硬體負載:
    #    - Prompt optimization : 精簡 system instructions,減少輸入 token
    #    - Model selection     : 簡單任務用小模型(llama3.2、qwen3:4b),
    #                            複雜推理才用較大的本地模型
    #    - Caching             : 快取工具結果與常見查詢,避免重複呼叫模型
    #    - Token budgets       : 限制輸出長度(例如 Ollama 的 num_predict)
    #    - Keep-alive          : 設定 OLLAMA_KEEP_ALIVE 讓模型常駐記憶體,
    #                            並限制並行請求數,讓延遲更穩定
    # -----------------------------------------------------------------------


if __name__ == "__main__":
    asyncio.run(main())
