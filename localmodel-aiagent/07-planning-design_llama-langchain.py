"""
Lesson 07 - Planning Design Pattern（Ollama + LangChain 開源版）

示範「規劃設計模式」：
  1. 規劃 agent 把複雜的旅遊需求拆解成結構化的子任務（Pydantic 結構化輸出）
  2. 執行 agent（Concierge）依照計畫，呼叫專家工具逐項完成

全部在本機用 Ollama 執行，不需要雲端 API Key。

事前準備：
    ollama pull qwen3:8b            # 需支援 tool calling 與結構化輸出
    pip install langchain langchain-ollama langgraph pydantic python-dotenv

可用環境變數（或寫在 .env）：
    OLLAMA_BASE_URL  預設 http://localhost:11434
    OLLAMA_MODEL     預設 qwen3:8b

執行：
    python 07-python-ollama-langchain.py
"""

import asyncio
import os
import zlib
from datetime import date, timedelta
from typing import Literal

import dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, ValidationError

dotenv.load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")


# ---------------------------------------------------------------------------
# 1. 任務拆解：用 Pydantic 定義「計畫」的資料結構
#    模型的輸出會被強制符合這個格式，所以後續程式可以放心地用 plan.subtasks 等屬性。
#    這裡用 Literal 限制只能填指定的值，可以降低小模型亂填的機率。
# ---------------------------------------------------------------------------
class TravelSubTask(BaseModel):
    task_id: int
    description: str
    assigned_agent: Literal["flight_agent", "hotel_agent", "activity_agent"]
    priority: Literal["high", "medium", "low"]
    dependencies: list[int] = Field(default_factory=list)  # 此任務依賴哪些 task_id


class TravelPlan(BaseModel):
    destination: str
    trip_duration_days: int
    subtasks: list[TravelSubTask]
    total_estimated_budget_usd: int
    notes: str


# ---------------------------------------------------------------------------
# 2. 專家工具：模擬訂機票、訂飯店、訂活動
#    （這裡只是回傳假的確認碼；正式環境會串接真實 API）
#    原版用 hash()，但 Python 每次執行的 hash() 結果都不同，
#    所以改用 crc32，讓同樣輸入永遠得到同樣的確認碼。
# ---------------------------------------------------------------------------
def _code(text: str) -> str:
    return f"{zlib.crc32(text.encode()) % 10000:04d}"


@tool
def book_flight(destination: str, departure_date: str, return_date: str) -> str:
    """Search and book flights for the trip.

    Args:
        destination: The destination city.
        departure_date: Departure date (YYYY-MM-DD).
        return_date: Return date (YYYY-MM-DD).
    """
    return (
        f"Flight booked to {destination}: {departure_date} → {return_date}, "
        f"confirmation #FLT-{_code(destination)}"
    )


@tool
def reserve_hotel(city: str, check_in: str, check_out: str, guests: int) -> str:
    """Reserve a hotel room in the destination city.

    Args:
        city: The city for the hotel.
        check_in: Check-in date (YYYY-MM-DD).
        check_out: Check-out date (YYYY-MM-DD).
        guests: Number of guests.
    """
    return (
        f"Hotel reserved in {city}: {check_in} to {check_out} for {guests} guests, "
        f"confirmation #HTL-{_code(city)}"
    )


@tool
def book_activity(activity_name: str, activity_date: str, participants: int) -> str:
    """Book a tour, museum visit, or other activity.

    Args:
        activity_name: Name of the activity or tour.
        activity_date: Date of the activity (YYYY-MM-DD).
        participants: Number of participants.
    """
    return (
        f"Activity booked: {activity_name} on {activity_date} for {participants} people, "
        f"confirmation #ACT-{_code(activity_name)}"
    )


# ---------------------------------------------------------------------------
# 3. 輔助函式
# ---------------------------------------------------------------------------
def sort_by_dependencies(subtasks: list[TravelSubTask]) -> list[TravelSubTask]:
    """依相依關係排序（被依賴的任務排前面）。
    原版把順序交給 LLM 自己判斷，小模型容易出錯，所以這裡改由程式先排好。"""
    done: set[int] = set()
    remaining = list(subtasks)
    ordered: list[TravelSubTask] = []
    while remaining:
        ready = [
            t for t in remaining
            if all(d in done or d not in {x.task_id for x in subtasks} for d in t.dependencies)
        ]
        if not ready:  # 有循環依賴或資料異常，直接照原順序加入，避免無窮迴圈
            ordered.extend(remaining)
            break
        for t in sorted(ready, key=lambda x: x.task_id):
            ordered.append(t)
            done.add(t.task_id)
            remaining.remove(t)
    return ordered


def make_plan(llm: ChatOllama, request: str, max_retries: int = 3) -> TravelPlan:
    """呼叫規劃 agent，取得結構化的 TravelPlan。小模型偶爾輸出不合格式，所以失敗時重試。"""
    planner = llm.with_structured_output(TravelPlan)  # 強制輸出符合 TravelPlan 的 JSON
    messages = [
        SystemMessage(
            content="""You are a travel planning agent. When given a travel request:
1. Break it into specific subtasks (flights, hotels, activities, logistics)
2. Assign each subtask to the appropriate specialist agent:
   flight_agent, hotel_agent, or activity_agent
3. Set priorities and identify dependencies between tasks (use task_id numbers)
4. Estimate the total budget in USD (an integer)"""
        ),
        HumanMessage(content=request),
    ]
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            plan = planner.invoke(messages)
            if isinstance(plan, TravelPlan):
                return plan
            last_error = ValueError("模型沒有回傳可解析的結構化結果")
        except (ValidationError, ValueError) as e:
            last_error = e
        print(f"⚠️  第 {attempt} 次規劃失敗，重試中... ({last_error})")
    raise RuntimeError(f"規劃失敗，已重試 {max_retries} 次：{last_error}")


# ---------------------------------------------------------------------------
# 4. 主流程
# ---------------------------------------------------------------------------
async def main() -> None:
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )
    print(f"[使用模型] {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}\n")

    # ---- 步驟 1：規劃（Maker of the plan）----
    print("=" * 60)
    print("步驟 1：規劃 agent 產生結構化計畫")
    print("=" * 60)

    plan = make_plan(
        llm,
        "Plan a 7-day trip to Paris for a couple interested in art, cuisine, "
        "and history. Budget around $5000.",
    )

    print(f"Destination: {plan.destination}")
    print(f"Duration: {plan.trip_duration_days} days")
    print(f"Budget: ${plan.total_estimated_budget_usd}")
    print("\nSubtasks:")
    for task in plan.subtasks:
        print(
            f"  [{task.priority}] {task.task_id}. {task.description} "
            f"→ {task.assigned_agent} (deps: {task.dependencies})"
        )
    print(f"\nNotes: {plan.notes}")

    # ---- 步驟 2：執行（Concierge 依計畫呼叫工具）----
    print("\n" + "=" * 60)
    print("步驟 2：Concierge agent 執行計畫")
    print("=" * 60)

    concierge_agent = create_agent(
        model=llm,
        tools=[book_flight, reserve_hotel, book_activity],
        name="Concierge",
        system_prompt="""You are a travel concierge executing a structured travel plan.
Use the available tools to fulfil each subtask. Work through the subtasks in order,
respecting dependencies. Use the dates provided in the request.
Only call a tool when a subtask needs it. Summarise the results when finished.""",
    )

    # 計畫裡沒有日期，所以由程式指定出發日（30 天後），避免模型自己亂編日期
    depart = date.today() + timedelta(days=30)
    return_ = depart + timedelta(days=plan.trip_duration_days)

    ordered = sort_by_dependencies(plan.subtasks)
    subtask_lines = "\n".join(
        f"- [{t.priority}] {t.task_id}. {t.description} "
        f"(agent: {t.assigned_agent}, deps: {t.dependencies})"
        for t in ordered
    )
    execution_prompt = (
        f"Execute the following travel plan for {plan.destination} "
        f"({plan.trip_duration_days} days, ${plan.total_estimated_budget_usd} budget).\n"
        f"Travellers: 2 people. Departure date: {depart}. Return date: {return_}.\n"
        f"Subtasks (already in dependency order):\n{subtask_lines}"
    )

    result = await concierge_agent.ainvoke(
        {"messages": [{"role": "user", "content": execution_prompt}]}
    )

    # 顯示 agent 實際呼叫了哪些工具
    for m in result["messages"]:
        if m.type == "ai" and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                print(f"🔧 呼叫工具: {tc['name']}({tc['args']})")

    print("\n" + "-" * 60)
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
