"""
Lesson 10 - AI Agents in Production (Claude 版本)

使用 Microsoft Agent Framework (Python) + Anthropic Claude,示範三個正式環境的重點:
  1. Observability  - 為 agent 呼叫加上計時
  2. Evaluation     - 用 evaluator agent 替回應打分數
  3. Cost management - 透過 usage 統計與 max_tokens 控制 token 成本

安裝:
    pip install agent-framework-anthropic python-dotenv -U --pre

.env 設定:
    ANTHROPIC_API_KEY=your-anthropic-api-key
    ANTHROPIC_MODEL=claude-sonnet-5-5        # 可選,預設 claude-sonnet-5-5
    # ANTHROPIC_BASE_URL=https://...         # 可選
"""

import asyncio
import os
import time
from typing import Annotated

import dotenv
from agent_framework import tool
from agent_framework.anthropic import AnthropicClient

dotenv.load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
model_name = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

if not api_key:
    raise ValueError(
        "Missing required environment variable: ANTHROPIC_API_KEY. "
        "Please set it in your .env file or shell environment."
    )

# 建立 Claude client
client = AnthropicClient(
    model=model_name,  # 若你安裝的版本報錯,可改用 model_id=model_name
    api_key=api_key,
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
    #    - Prompt optimization : 精簡 system instructions,減少輸入 token
    #    - Model selection     : 簡單任務用 Haiku 等較小模型,複雜推理用 Sonnet/Opus
    #    - Caching             : 快取工具結果與常見查詢;也可使用 Anthropic prompt caching
    #    - Token budgets       : 設定 max_tokens 避免回應過長
    #    - Batching            : 可行時合併多個查詢(例如 Message Batches API)
    # -----------------------------------------------------------------------


if __name__ == "__main__":
    asyncio.run(main())
