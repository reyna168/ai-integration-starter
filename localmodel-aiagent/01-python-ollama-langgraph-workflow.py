"""
Basic Agent Workflow（Ollama + LangGraph 開源版）

情境：兩個 agent 組成一條工作流程
  FrontDesk（櫃台旅遊顧問）→ Concierge（在地禮賓審核員）
  - FrontDesk：針對旅客需求，簡短提出「一個」推薦
  - Concierge：審核該推薦是否夠「在地、非觀光客式」，
               通過就說 approved，否則給出修改方向（但不舉具體例子）

使用開源元件：
  - 模型：Ollama 本機模型（例如 qwen3:8b）
  - 工作流程：LangGraph（對應原版的 WorkflowBuilder）
  - 視覺化：LangGraph 內建 Mermaid（對應原版的 WorkflowViz）

事前準備：
    ollama pull qwen3:8b
    pip install langgraph langchain langchain-ollama python-dotenv

環境變數（或寫在 .env）：
    OLLAMA_BASE_URL  預設 http://localhost:11434
    OLLAMA_MODEL     預設 qwen3:8b

執行：
    python 01-python-ollama-langgraph-workflow.py
"""

import os
from typing import TypedDict

import dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

dotenv.load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")


# ---------------------------------------------------------------------------
# 1. 兩個 agent 的角色設定（與原版相同）
# ---------------------------------------------------------------------------
FRONTDESK_NAME = "FrontDesk"
FRONTDESK_INSTRUCTIONS = """
You are a Front Desk Travel Agent with ten years of experience and are known for brevity as you deal with many customers.
The goal is to provide the best activities and locations for a traveler to visit.
Only provide a single recommendation per response.
You're laser focused on the goal at hand.
Don't waste time with chit chat.
Consider suggestions when refining an idea.
"""

REVIEWER_NAME = "Concierge"
REVIEWER_INSTRUCTIONS = """
You are a hotel concierge who has opinions about providing the most local and authentic experiences for travelers.
The goal is to determine if the front desk travel agent has recommended the best non-touristy experience for a traveler.
If so, state that it is approved.
If not, provide insight on how to refine the recommendation without using a specific example.
"""


# ---------------------------------------------------------------------------
# 2. 工作流程的「共用狀態」
#    每個節點（agent）讀取狀態、回傳要更新的欄位。
# ---------------------------------------------------------------------------
class WorkflowState(TypedDict, total=False):
    request: str          # 使用者的原始需求
    recommendation: str   # FrontDesk 的推薦
    review: str           # Concierge 的審核意見


def build_llm() -> ChatOllama:
    return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.3)


def clean(text: str) -> str:
    """部分推理模型會輸出 <think>...</think>，這裡把它移除，只保留正文。"""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


# ---------------------------------------------------------------------------
# 3. 基本版工作流程：FrontDesk → Concierge（單向、跑一次）
#    對應原版：WorkflowBuilder(start_executor=front_desk).add_edge(front_desk, reviewer).build()
# ---------------------------------------------------------------------------
def build_basic_workflow(llm):
    def front_desk(state: WorkflowState) -> dict:
        reply = llm.invoke(
            [SystemMessage(content=FRONTDESK_INSTRUCTIONS), HumanMessage(content=state["request"])]
        )
        return {"recommendation": clean(reply.content)}

    def concierge(state: WorkflowState) -> dict:
        prompt = (
            f"Traveler request: {state['request']}\n\n"
            f"Front desk recommendation:\n{state['recommendation']}"
        )
        reply = llm.invoke(
            [SystemMessage(content=REVIEWER_INSTRUCTIONS), HumanMessage(content=prompt)]
        )
        return {"review": clean(reply.content)}

    graph = StateGraph(WorkflowState)
    graph.add_node(FRONTDESK_NAME, front_desk)
    graph.add_node(REVIEWER_NAME, concierge)
    graph.add_edge(START, FRONTDESK_NAME)             # 起點 → FrontDesk
    graph.add_edge(FRONTDESK_NAME, REVIEWER_NAME)     # FrontDesk → Concierge
    graph.add_edge(REVIEWER_NAME, END)                # Concierge → 結束
    return graph.compile()


# ---------------------------------------------------------------------------
# 4. 進階版（選用）：加入「回饋迴圈」
#    審核沒通過時，把意見回傳給 FrontDesk 重新推薦，最多 MAX_ROUNDS 輪。
#    這才是 FrontDesk 指令中「Consider suggestions when refining」真正派得上用場的地方。
# ---------------------------------------------------------------------------
MAX_ROUNDS = 3


class LoopState(TypedDict, total=False):
    request: str
    recommendation: str
    review: str
    approved: bool
    round: int


def build_loop_workflow(llm):
    reviewer_loop_instructions = (
        REVIEWER_INSTRUCTIONS
        + "\nIMPORTANT: Begin your reply with exactly 'APPROVED' if it is approved, "
        "or 'REVISE' if it needs refinement, followed by your explanation."
    )

    def front_desk(state: LoopState) -> dict:
        prompt = state["request"]
        if state.get("review"):  # 第二輪起，帶入上一輪的審核意見
            prompt += (
                f"\n\nYour previous recommendation:\n{state['recommendation']}"
                f"\n\nConcierge feedback:\n{state['review']}"
                "\n\nGive one improved recommendation."
            )
        reply = llm.invoke(
            [SystemMessage(content=FRONTDESK_INSTRUCTIONS), HumanMessage(content=prompt)]
        )
        return {"recommendation": clean(reply.content), "round": state.get("round", 0) + 1}

    def concierge(state: LoopState) -> dict:
        prompt = (
            f"Traveler request: {state['request']}\n\n"
            f"Front desk recommendation:\n{state['recommendation']}"
        )
        reply = llm.invoke(
            [SystemMessage(content=reviewer_loop_instructions), HumanMessage(content=prompt)]
        )
        text = clean(reply.content)
        return {"review": text, "approved": text.upper().startswith("APPROVED")}

    def route(state: LoopState) -> str:
        """條件分支：通過或達到上限就結束，否則回到 FrontDesk。"""
        if state.get("approved") or state.get("round", 0) >= MAX_ROUNDS:
            return END
        return FRONTDESK_NAME

    graph = StateGraph(LoopState)
    graph.add_node(FRONTDESK_NAME, front_desk)
    graph.add_node(REVIEWER_NAME, concierge)
    graph.add_edge(START, FRONTDESK_NAME)
    graph.add_edge(FRONTDESK_NAME, REVIEWER_NAME)
    graph.add_conditional_edges(REVIEWER_NAME, route)
    return graph.compile()


# ---------------------------------------------------------------------------
# 5. 主程式
# ---------------------------------------------------------------------------
def main() -> None:
    llm = build_llm()
    print(f"[使用模型] {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}\n")

    # ---- 基本版 ----
    workflow = build_basic_workflow(llm)

    print("=" * 60)
    print("工作流程視覺化（Mermaid）— 可貼到 https://mermaid.live 查看")
    print("=" * 60)
    print(workflow.get_graph().draw_mermaid())

    print("=" * 60)
    print("基本版：FrontDesk → Concierge")
    print("=" * 60)
    final = workflow.invoke({"request": "I would like to go to Paris."})
    print(f"\n[{FRONTDESK_NAME}] 推薦：\n{final['recommendation']}")
    print(f"\n[{REVIEWER_NAME}] 審核：\n{final['review']}")

    # ---- 進階版（有回饋迴圈）----
    loop_workflow = build_loop_workflow(llm)

    print("\n" + "=" * 60)
    print("進階版：加入回饋迴圈（最多 3 輪）")
    print("=" * 60)
    print(loop_workflow.get_graph().draw_mermaid())

    final = loop_workflow.invoke({"request": "I would like to go to Paris."})
    print(f"\n共進行 {final['round']} 輪，最終是否通過：{final['approved']}")
    print(f"\n[{FRONTDESK_NAME}] 最終推薦：\n{final['recommendation']}")
    print(f"\n[{REVIEWER_NAME}] 最終審核：\n{final['review']}")


if __name__ == "__main__":
    main()
