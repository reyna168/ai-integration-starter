"""
Conditional Agent Workflow（Ollama + LangGraph 開源版）

把原本的 Jupyter notebook（Microsoft Agent Framework + Foundry + Bing + Code Interpreter）
改成可直接執行的 .py，全部使用開源 / 本機元件。

流程（條件分支）：

  START → fetch_sources → Evangelist-Agent → Reviewer-Agent ─┬─ Yes → save_draft（存成 .md）→ END
                              ▲                               │
                              └──── No 且還有重寫次數 ─────────┤
                                                              └─ No  → handle_review（回報失敗）→ END

與原 notebook 的對應：
    Foundry 模型                → Ollama 本機模型（預設 qwen3:8b）
    Bing Grounding 工具         → fetch_sources 節點：自己用 httpx 抓大綱裡的連結
    Code Interpreter 發佈者     → save_draft 節點：直接用 Python 寫檔（不需要 LLM）
    add_multi_selection_edge_group → LangGraph add_conditional_edges

事前準備：
    ollama pull qwen3:8b
    pip install langgraph langchain-ollama python-dotenv httpx

環境變數（或寫在 .env）：
    OLLAMA_BASE_URL  預設 http://localhost:11434
    OLLAMA_MODEL     預設 qwen3:8b
    MIN_WORDS        審稿最低字數，預設 200
    REVIEW_MODE      llm（讓模型審稿，與原版相同）或 code（用 Python 數字數，較可靠），預設 llm
    MAX_REVISIONS    審稿不過時最多重寫幾次，預設 0（=與原 notebook 相同：失敗就回報）
    OUTPUT_DIR       存檔資料夾，預設 .

執行：
    python 04-python-ollama-langgraph-condition.py
"""

import json
import os
import re
import sys
import time
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal, TypedDict

import dotenv
import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

# Windows 終端機預設編碼可能不是 UTF-8，避免中文或符號印出時出錯
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

dotenv.load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
MIN_WORDS = int(os.getenv("MIN_WORDS", "200"))
REVIEW_MODE = os.getenv("REVIEW_MODE", "llm").lower()
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "0"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "."))

# ---------------------------------------------------------------------------
# 1. Agent 指令與輸入內容（與原 notebook 相同；Evangelist 改成直接輸出 Markdown）
# ---------------------------------------------------------------------------
EVANGELIST_NAME = "evangelist_agent"
EVANGELIST_INSTRUCTIONS = """
You are a technology evangelist create a first draft for a technical tutorials.
1. Each knowledge point in the outline must include a link. Use the reference material provided
   for each link to expand on the knowledge point.
2. Each knowledge point must be explained in detail.
3. Rewrite the content according to the entry requirements, including the title, outline, and
   corresponding content. It is not necessary to follow the outline in full order.
4. The content must be more than 200 words.
5. Output the draft as Markdown only. Do not wrap it in code fences and do not add any preface.
"""

REVIEWER_NAME = "reviewer_agent"
REVIEWER_INSTRUCTIONS = """
You are a content reviewer for a publishing company. You need to check whether the tutorial's
draft content meets the following requirement:

1. If the draft content has less than 200 words, set 'review_result' to 'No' and 'reason' to
   'Content is too short'. If the draft content has 200 words or more, set 'review_result' to
   'Yes' and 'reason' to 'The content is good'.
2. Return the result as JSON only, with fields 'review_result' (one of "Yes", "No") and
   'reason' (string).
"""

OUTLINE_CONTENT = """
# Introduce AI Agent


## What's AI Agent

https://github.com/microsoft/ai-agents-for-beginners/tree/main/01-intro-to-ai-agents


***Note*** Don's create any sample code


## Introduce Microsoft Foundry Agent Service

https://learn.microsoft.com/en-us/azure/ai-foundry/agents/overview


***Note*** Don's create any sample code


## Microsoft Agent Framework

https://github.com/microsoft/agent-framework/tree/main/docs/docs-templates


***Note*** Don's create any sample code
"""

TASK = (
    "You are a evangelist, need to write a draft based on the following outline and the content "
    "provided in the link corresponding to the outline. After the draft is created, the reviewer "
    "checks it; if it meets the requirements it will be submitted to the publisher and saved as "
    "a Markdown file.\n"
    "The provided outline content and related links is as follows:\n\n" + OUTLINE_CONTENT
)


# ---------------------------------------------------------------------------
# 2. 共用狀態：每個節點只更新自己負責的欄位
# ---------------------------------------------------------------------------
class State(TypedDict, total=False):
    task: str            # 使用者需求（含大綱）
    sources: str         # fetch_sources 抓回來的連結內容
    draft: str           # Evangelist 的草稿（Markdown）
    review_result: str   # "Yes" / "No"
    reason: str          # 審稿理由
    revisions: int       # 已重寫次數
    output: str          # 最終輸出訊息（存檔路徑或失敗訊息）


class ReviewResult(BaseModel):
    """審稿結果的結構（對應原版的 ReviewAgent pydantic 模型）。"""
    review_result: Literal["Yes", "No"]
    reason: str


# ---------------------------------------------------------------------------
# 3. 模型與工具函式
# ---------------------------------------------------------------------------
def build_llm(json_mode: bool = False) -> ChatOllama:
    kwargs = dict(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.3,
        num_predict=2048,
        num_ctx=8192,       # Ollama 預設 context 很小，抓回來的參考資料會被截掉，所以調大
        keep_alive="30m",
    )
    if json_mode:
        kwargs["format"] = "json"   # 強制輸出合法 JSON（審稿用）
    try:
        # 關閉「思考模式」，避免 qwen3 之類的模型把 token 花在思考而讓 content 變空
        return ChatOllama(reasoning=False, **kwargs)
    except Exception:
        return ChatOllama(**kwargs)  # 舊版 langchain-ollama 沒有 reasoning 參數


def clean(text: str) -> str:
    """移除部分模型輸出的 <think>...</think>，以及外層的 ``` 程式碼框。"""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = text.strip()
    m = re.fullmatch(r"```(?:markdown|md|json)?\s*\n(.*)\n```", text, flags=re.S)
    return m.group(1).strip() if m else text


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


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


# ---- 抓網頁（取代 Bing Grounding）-----------------------------------------
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "svg", "noscript"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str) -> str:
    p = _TextExtractor()
    p.feed(html)
    return "\n".join(p.parts)


def candidate_urls(url: str) -> list[str]:
    """GitHub 的 tree 頁面是 HTML 殼，改抓該資料夾的 README.md 原始檔比較乾淨。"""
    m = re.match(r"https://github\.com/([^/]+)/([^/]+)/tree/([^/]+)/(.+)", url)
    if m:
        owner, repo, branch, path = m.groups()
        raw = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path.rstrip('/')}/README.md"
        return [raw, url]
    return [url]


def fetch_url(url: str, limit: int = 6000) -> str:
    for u in candidate_urls(url):
        try:
            r = httpx.get(u, timeout=20, follow_redirects=True,
                          headers={"User-Agent": "Mozilla/5.0 (tutorial-agent)"})
            r.raise_for_status()
            text = r.text if u.endswith(".md") else html_to_text(r.text)
            return text[:limit]
        except Exception as e:  # 抓不到就換下一個候選或放棄
            last = e
    return f"（無法取得內容：{last}）"


# ---------------------------------------------------------------------------
# 4. 組裝工作流程
# ---------------------------------------------------------------------------
def build_workflow():
    llm = build_llm()
    json_llm = build_llm(json_mode=True)

    # --- 節點：抓連結內容（取代 Bing 工具）---
    def fetch_sources(state: State) -> dict:
        urls = list(dict.fromkeys(re.findall(r"https?://[^\s)>\]]+", state["task"])))
        blocks = []
        for u in urls:
            print(f"  抓取：{u}")
            blocks.append(f"### Source: {u}\n{fetch_url(u)}")
        return {"sources": "\n\n".join(blocks), "revisions": 0}

    # --- 節點：Evangelist 寫草稿（審稿失敗重寫時會帶上回饋）---
    def evangelist(state: State) -> dict:
        user = f"{state['task']}\n\n# Reference material\n{state.get('sources', '')}"
        revisions = state.get("revisions", 0)
        if state.get("review_result") == "No":
            user += (
                f"\n\n# Reviewer feedback on your previous draft\n{state['reason']}\n"
                f"Previous draft:\n{state['draft']}\n\nRewrite it so it fully meets the requirements."
            )
            revisions += 1
        return {"draft": ask(llm, EVANGELIST_INSTRUCTIONS, user), "revisions": revisions}

    # --- 節點：Reviewer 審稿（對應 reviewer_agent + to_reviewer_result）---
    def reviewer(state: State) -> dict:
        draft = state["draft"]
        if REVIEW_MODE == "code":
            n = word_count(draft)
            ok = n >= MIN_WORDS
            result = ReviewResult(
                review_result="Yes" if ok else "No",
                reason="The content is good" if ok else "Content is too short",
            )
        else:
            result = None
            for _ in range(3):  # 小模型偶爾會吐出壞掉的 JSON，重試幾次
                raw = ask(json_llm, REVIEWER_INSTRUCTIONS, draft)
                try:
                    result = ReviewResult.model_validate_json(raw)
                    break
                except ValidationError:
                    print(f"  [審稿] 回傳格式不合法，重試：{raw[:80]!r}")
            if result is None:
                raise RuntimeError("Reviewer 連續回傳無法解析的 JSON，請改用 REVIEW_MODE=code 或換模型。")
        print(f"  [審稿] {result.review_result}：{result.reason}（草稿約 {word_count(draft)} 字）")
        return {"review_result": result.review_result, "reason": result.reason}

    # --- 條件路由（對應 select_targets / add_multi_selection_edge_group）---
    def route_after_review(state: State) -> str:
        if state["review_result"] == "Yes":
            return "save_draft"
        if state.get("revisions", 0) < MAX_REVISIONS:
            return "evangelist_agent"   # 還有重寫次數：回頭重寫
        return "handle_review"

    # --- 節點：審稿失敗，回報原因（對應 handle_review）---
    def handle_review(state: State) -> dict:
        return {"output": f"Review failed: {state['reason']}, please revise the draft."}

    # --- 節點：發佈（取代 publisher_agent + Code Interpreter，直接用 Python 寫檔）---
    def save_draft(state: State) -> dict:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f"{datetime.now():%Y%m%d%H%M%S}.md"   # 例如 20240101123045.md
        path.write_text(state["draft"], encoding="utf-8")
        return {"output": f"已儲存：{path.resolve()}"}

    graph = StateGraph(State)
    graph.add_node("fetch_sources", fetch_sources)
    graph.add_node(EVANGELIST_NAME, evangelist)
    graph.add_node(REVIEWER_NAME, reviewer)
    graph.add_node("handle_review", handle_review)
    graph.add_node("save_draft", save_draft)

    graph.add_edge(START, "fetch_sources")
    graph.add_edge("fetch_sources", EVANGELIST_NAME)
    graph.add_edge(EVANGELIST_NAME, REVIEWER_NAME)
    graph.add_conditional_edges(
        REVIEWER_NAME,
        route_after_review,
        {"save_draft": "save_draft", "handle_review": "handle_review", EVANGELIST_NAME: EVANGELIST_NAME},
    )
    graph.add_edge("save_draft", END)
    graph.add_edge("handle_review", END)
    return graph.compile()


# ---------------------------------------------------------------------------
# 5. 主程式
# ---------------------------------------------------------------------------
def main() -> None:
    workflow = build_workflow()
    print(f"[使用模型] {OLLAMA_MODEL} @ {OLLAMA_BASE_URL}")
    print(f"[審稿模式] {REVIEW_MODE}，最低 {MIN_WORDS} 字，最多重寫 {MAX_REVISIONS} 次\n")

    # 視覺化：印出 Mermaid 並存成檔案，可貼到 https://mermaid.live
    mermaid = workflow.get_graph().draw_mermaid()
    print("=" * 60)
    print("工作流程視覺化（Mermaid）")
    print("=" * 60)
    print(mermaid)
    Path("workflow_condition.mmd").write_text(mermaid, encoding="utf-8")

    print("=" * 60)
    print("開始執行")
    print("=" * 60)
    final: State = {"task": TASK}
    start = time.time()
    for step in workflow.stream({"task": TASK}, stream_mode="updates"):
        for node_name, update in step.items():
            final.update(update)
            print(f"[{node_name}] 完成（累計 {time.time() - start:.1f} 秒）")

    print("\n" + "=" * 60)
    print("最終結果")
    print("=" * 60)
    print(final.get("output", "（沒有輸出）"))
    print("\ndone")


if __name__ == "__main__":
    main()
