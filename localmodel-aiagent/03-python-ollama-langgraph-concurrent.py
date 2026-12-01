"""
Concurrent Agent Workflow（Ollama + LangGraph 開源版）

把原本的 Jupyter notebook（Microsoft Agent Framework + Foundry）改成可直接執行的 .py。

流程（扇出 fan-out，兩個 agent 同時執行）：
                ┌→ Researcher-Agent（旅遊研究員：分析目的地、列景點與細節）
  Dispatcher ───┤
                └→ Plan-Agent      （旅遊規劃師：擬定旅遊計畫）

注意：兩個 agent 收到的是「同一份原始需求」並行處理，
      Plan-Agent 看不到 Researcher-Agent 的結果（這與原 notebook 行為相同）。

事前準備：
    ollama pull qwen3:8b
    pip install langgraph langchain-ollama python-dotenv

環境變數（或寫在 .env）：
    OLLAMA_BASE_URL  預設 http://localhost:11434
    OLLAMA_MODEL     預設 qwen3:8b

想讓 Ollama 真正同時處理多個請求（否則會排隊），啟動前設定：
    Windows PowerShell:  $env:OLLAMA_NUM_PARALLEL=2; ollama serve
    Linux / macOS:       OLLAMA_NUM_PARALLEL=2 ollama serve

執行：
    python 03-python-ollama-langgraph-concurrent.py
    python 03-python-ollama-langgraph-concurrent.py "Plan a trip to Kyoto in April"
"""

import os
import sys
import threading
import time
from pathlib import Path
from typing import TypedDict

import dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph

# Windows 終端機預設編碼可能不是 UTF-8，避免中文或符號印出時出錯
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

dotenv.load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")

DEFAULT_REQUEST = "Plan a trip to Seattle in December"

# ---------------------------------------------------------------------------
# 1. 兩個 agent 的名稱與指令（與原 notebook 相同）
# ---------------------------------------------------------------------------
RESEARCHER_NAME = "Researcher-Agent"
RESEARCHER_INSTRUCTIONS = (
    "You are my travel researcher, working with me to analyze the destination, "
    "list relevant attractions, and make detailed plans for each attraction."
)

PLANNER_NAME = "Plan-Agent"
PLANNER_INSTRUCTIONS = (
    "You are my travel planner, working with me to create a detailed travel plan "
    "based on the researcher's findings."
)

DISPATCHER_NAME = "Dispatcher"


# ---------------------------------------------------------------------------
# 2. 共用狀態：兩個 agent 各寫自己的欄位，互不衝突，才能安全地並行
# ---------------------------------------------------------------------------
class State(TypedDict, total=False):
    request: str    # 使用者需求
    research: str   # Researcher-Agent 的輸出
    plan: str       # Plan-Agent 的輸出


# ---------------------------------------------------------------------------
# 3. 模型與呼叫工具
# ---------------------------------------------------------------------------
def build_llm() -> ChatOllama:
    kwargs = dict(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.3,
        num_predict=2048,
        keep_alive="30m",
    )
    try:
        # 關閉「思考模式」，避免 qwen3 之類的模型把 token 花在思考而讓 content 變空
        return ChatOllama(reasoning=False, **kwargs)
    except Exception:
        return ChatOllama(**kwargs)  # 舊版 langchain-ollama 沒有 reasoning 參數


def clean(text: str) -> str:
    """移除部分模型輸出的 <think>...</think>，只保留正文。"""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def ask(llm, system: str, user: str, retries: int = 2) -> str:
    """呼叫模型；若回傳空字串就重試，仍為空則明確報錯。"""
    for _ in range(retries + 1):
        reply = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        text = clean(reply.content)
        if text:
            return text
    raise RuntimeError(
        f"模型 {OLLAMA_MODEL} 連續回傳空內容。請確認 ollama 有在執行、模型已 pull，"
        "或改用不會思考的模型（如 llama3.2、qwen2.5）。"
    )


# ---------------------------------------------------------------------------
# 4. 組裝工作流程：START → Dispatcher →（並行）Researcher / Planner → END
#    對應原版：add_fan_out_edges(dispatcher, agents)
# ---------------------------------------------------------------------------
timings: dict[str, float] = {}      # 各 agent 的實際耗時
_lock = threading.Lock()


def build_workflow(llm):
    def dispatcher(state: State) -> dict:
        # 原樣轉發使用者輸入給所有 agent
        return {"request": state["request"]}

    def make_agent(name: str, instructions: str, out_key: str):
        def node(state: State) -> dict:
            t0 = time.time()
            text = ask(llm, instructions, state["request"])
            with _lock:
                timings[name] = time.time() - t0
            return {out_key: text}
        return node

    graph = StateGraph(State)
    graph.add_node(DISPATCHER_NAME, dispatcher)
    graph.add_node(RESEARCHER_NAME, make_agent(RESEARCHER_NAME, RESEARCHER_INSTRUCTIONS, "research"))
    graph.add_node(PLANNER_NAME, make_agent(PLANNER_NAME, PLANNER_INSTRUCTIONS, "plan"))

    graph.add_edge(START, DISPATCHER_NAME)
    graph.add_edge(DISPATCHER_NAME, RESEARCHER_NAME)   # 扇出：同時進入兩個節點
    graph.add_edge(DISPATCHER_NAME, PLANNER_NAME)
    graph.add_edge(RESEARCHER_NAME, END)
    graph.add_edge(PLANNER_NAME, END)
    return graph.compile()


# ---------------------------------------------------------------------------
# 5. 主程式
# ---------------------------------------------------------------------------
def main() -> None:
    request = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REQUEST
    llm = build_llm()
    workflow = build_workflow(llm)
    print(f"[使用模型] {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}\n")

    # 視覺化：印出 Mermaid 並存成檔案，可貼到 https://mermaid.live
    mermaid = workflow.get_graph().draw_mermaid()
    print("=" * 60)
    print("工作流程視覺化（Mermaid）")
    print("=" * 60)
    print(mermaid)
    Path("workflow_concurrent.mmd").write_text(mermaid, encoding="utf-8")

    print("=" * 60)
    print(f"開始執行（兩個 agent 並行）：{request}")
    print("=" * 60)
    final: State = {"request": request}
    start = time.time()
    for step in workflow.stream({"request": request}, stream_mode="updates"):
        for node_name, update in step.items():
            final.update(update)
            if node_name != DISPATCHER_NAME:
                print(f"[{node_name}] 完成（累計 {time.time() - start:.1f} 秒）")
    total = time.time() - start

    print("\n" + "=" * 60)
    print("最終結果")
    print("=" * 60)
    results = [(RESEARCHER_NAME, final.get("research", "")), (PLANNER_NAME, final.get("plan", ""))]
    for i, (name, text) in enumerate(results, start=1):
        print(f"{'-' * 60}\n\n{i:02d} [{name}]:\n{text}\n")

    # 並行效益：實際總耗時 vs 如果依序執行需要的時間
    sequential = sum(timings.values())
    print("=" * 60)
    print(f"實際總耗時 {total:.1f} 秒；若依序執行約 {sequential:.1f} 秒")
    if total > 0 and sequential > 0:
        print(f"加速比約 {sequential / total:.2f}x（本機 Ollama 未開 OLLAMA_NUM_PARALLEL 時會接近 1x）")

    out = Path("trip_plan.md")
    out.write_text(
        "\n\n".join(f"# {name}\n\n{text}" for name, text in results), encoding="utf-8"
    )
    print(f"\n[已儲存] {out.resolve()}")


if __name__ == "__main__":
    main()
