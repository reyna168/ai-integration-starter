"""
Sequential Agent Workflow（Ollama + LangGraph 開源版）

把原本的 Jupyter notebook（Microsoft Agent Framework + Foundry）改成可直接執行的 .py。

流程：Sales-Agent → Price-Agent → Quote-Agent
  1. Sales-Agent ：依需求挑選家具、給採購建議
  2. Price-Agent ：替每件家具估價（預算 / 中階 / 高階、運費等）
  3. Quote-Agent ：整理成 Markdown 報價單

事前準備：
    ollama pull qwen3:8b
    pip install langgraph langchain-ollama python-dotenv

環境變數（或寫在 .env）：
    OLLAMA_BASE_URL  預設 http://localhost:11434
    OLLAMA_MODEL     預設 qwen3:8b

執行：
    python 02-python-ollama-langgraph-sequential.py
    python 02-python-ollama-langgraph-sequential.py "我要布置一間 10 坪的書房..."
"""

import sys
import time
from pathlib import Path
from typing import Callable, TypedDict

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

import os  # noqa: E402

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")

DEFAULT_REQUEST = (
    "I am furnishing a modern living room and want pieces that fit a warm, "
    "inviting style: a comfortable three-seat sofa, two accent armchairs, a "
    "wooden coffee table, a TV stand, a floor lamp, and a soft area rug. "
    "Please find appropriate furniture and give the corresponding price for "
    "each piece, then produce a final purchase quote."
)

# ---------------------------------------------------------------------------
# 1. 三個 agent 的名稱與指令（與原 notebook 相同）
# ---------------------------------------------------------------------------
SALES_NAME = "Sales-Agent"
SALES_INSTRUCTIONS = (
    "You are my furniture sales consultant, you can find different furniture "
    "elements from the request and give me a purchase suggestion"
)

PRICE_NAME = "Price-Agent"
PRICE_INSTRUCTIONS = """You are a furniture pricing specialist and budget consultant. Your responsibilities include:
1. Analyze furniture items and provide realistic price ranges based on quality, brand, and market standards
2. Break down pricing by individual furniture pieces
3. Provide budget-friendly alternatives and premium options
4. Consider different price tiers (budget, mid-range, premium)
5. Include estimated total costs for room setups
6. Suggest where to find the best deals and shopping recommendations
7. Factor in additional costs like delivery, assembly, and accessories
8. Provide seasonal pricing insights and best times to buy
Always format your response with clear price breakdowns and explanations for the pricing rationale."""

QUOTE_NAME = "Quote-Agent"
QUOTE_INSTRUCTIONS = """You are an assistant that creates a quote for furniture purchase.
1. Create a well-structured quote document that includes:
2. A title page with the document title, date, and client name
3. An introduction summarizing the purpose of the document
4. A summary section with total estimated costs and recommendations
5. Use clear headings, bullet points, and tables for easy readability
6. All quotes are presented in markdown form"""


# ---------------------------------------------------------------------------
# 2. 共用狀態：每個階段把結果寫進自己的欄位，下一階段讀取
# ---------------------------------------------------------------------------
class State(TypedDict, total=False):
    request: str       # 使用者需求
    sales: str         # Sales-Agent 的輸出
    price: str         # Price-Agent 的輸出
    quote: str         # Quote-Agent 的輸出（最終結果）


# ---------------------------------------------------------------------------
# 3. 模型與呼叫工具
# ---------------------------------------------------------------------------
def build_llm() -> ChatOllama:
    kwargs = dict(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.3,
        num_predict=2048,   # 報價單較長，給足輸出長度
        keep_alive="30m",   # 模型常駐記憶體，避免每次重新載入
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
# 4. 組裝工作流程：START → Sales → Price → Quote → END
# ---------------------------------------------------------------------------
def make_node(llm, instructions: str, build_prompt: Callable[[State], str], out_key: str):
    def node(state: State) -> dict:
        return {out_key: ask(llm, instructions, build_prompt(state))}
    return node


def build_workflow(llm):
    sales_node = make_node(
        llm, SALES_INSTRUCTIONS,
        lambda s: s["request"],
        "sales",
    )
    price_node = make_node(
        llm, PRICE_INSTRUCTIONS,
        lambda s: f"Customer request:\n{s['request']}\n\nSales consultant suggestions:\n{s['sales']}",
        "price",
    )
    quote_node = make_node(
        llm, QUOTE_INSTRUCTIONS,
        lambda s: (
            f"Customer request:\n{s['request']}\n\n"
            f"Sales consultant suggestions:\n{s['sales']}\n\n"
            f"Pricing analysis:\n{s['price']}\n\n"
            "Now produce the final purchase quote."
        ),
        "quote",
    )

    graph = StateGraph(State)
    graph.add_node(SALES_NAME, sales_node)
    graph.add_node(PRICE_NAME, price_node)
    graph.add_node(QUOTE_NAME, quote_node)
    graph.add_edge(START, SALES_NAME)
    graph.add_edge(SALES_NAME, PRICE_NAME)
    graph.add_edge(PRICE_NAME, QUOTE_NAME)
    graph.add_edge(QUOTE_NAME, END)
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
    Path("workflow.mmd").write_text(mermaid, encoding="utf-8")

    # 逐階段執行並顯示進度（本機模型較慢，這樣不會看起來像當掉）
    print("=" * 60)
    print("開始執行：Sales-Agent → Price-Agent → Quote-Agent")
    print("=" * 60)
    final: State = {"request": request}
    start = time.time()
    stage_start = start
    for step in workflow.stream({"request": request}, stream_mode="updates"):
        for node_name, update in step.items():
            final.update(update)
            now = time.time()
            print(f"\n[{node_name}] 完成（{now - stage_start:.1f} 秒）")
            if node_name != QUOTE_NAME:
                preview = next(iter(update.values()))
                print(preview[:400] + ("..." if len(preview) > 400 else ""))
            stage_start = now
    print(f"\n全部完成，共 {time.time() - start:.1f} 秒")

    print("\n" + "=" * 60)
    print("最終報價單")
    print("=" * 60)
    print(final["quote"])

    out = Path("quote.md")
    out.write_text(final["quote"], encoding="utf-8")
    print(f"\n[已儲存] {out.resolve()}")


if __name__ == "__main__":
    main()
