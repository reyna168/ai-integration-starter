"""
條件式 Agent 工作流程(Ollama 本機版)
流程:Evangelist 寫稿 -> Reviewer 審稿 -> 條件分支(通過就存檔 / 不通過就回頭重寫)

事前準備:
  1. 安裝 Ollama:https://ollama.com  並確認服務已啟動(ollama serve)
  2. 下載模型:   ollama pull qwen2.5:7b
  3. 安裝套件:   pip install ollama pydantic python-dotenv requests beautifulsoup4

.env(可選):
  OLLAMA_MODEL=qwen2.5:7b          # 也可換成 llama3.1:8b、qwen3:8b 等(需支援 structured output)
  OLLAMA_HOST=http://localhost:11434
"""
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import ollama
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
client = ollama.Client(host=HOST)

MAX_ATTEMPTS = 3          # 審稿不過時,最多重寫幾次
MIN_WORDS = 200           # 最少字數
MAX_REF_CHARS = 6000      # 每個連結最多餵給模型多少字元(避免超出 context)
NUM_CTX = 16384           # 本機模型的 context 長度,記憶體不足可調小(如 8192)

# ---------------------------------------------------------------- Instructions
EvangelistInstructions = """
You are a technology evangelist. Create a first draft for a technical tutorial.
1. Each knowledge point in the outline comes with reference material fetched from its link. Read it, then expand on it.
2. Each knowledge point must be explained in detail.
3. Rewrite the content according to the requirements, including the title, outline and corresponding content. You do not need to follow the outline in strict order.
4. The content must be more than 200 words.
5. Output ONLY the draft in Markdown format, with no extra commentary.
"""

ContentReviewerInstructions = """
You are a content reviewer for a publishing company. Check whether the tutorial draft meets these requirements:
1. If the draft is less than 200 words, set 'review_result' to 'No' and 'reason' to 'Content is too short'.
   If it is more than 200 words, set 'review_result' to 'Yes' and 'reason' to 'The content is good'.
2. Return JSON with fields 'review_result' (Yes or No) and 'reason' (string).
"""

OUTLINE_Content = """
# Introduce AI Agent

## What's AI Agent
https://github.com/microsoft/ai-agents-for-beginners/tree/main/01-intro-to-ai-agents
***Note*** Don't create any sample code

## Introduce Microsoft Foundry Agent Service
https://learn.microsoft.com/en-us/azure/ai-foundry/agents/overview
***Note*** Don't create any sample code

## Microsoft Agent Framework
https://github.com/microsoft/agent-framework/tree/main/docs/docs-templates
***Note*** Don't create any sample code
"""


# ---------------------------------------------------------------- 資料結構
class ReviewAgent(BaseModel):
    review_result: Literal["Yes", "No"]
    reason: str


@dataclass
class ReviewResult:
    review_result: str
    reason: str
    draft_content: str


# ---------------------------------------------------------------- 工具:抓網頁(取代 Google Search / URL Context)
def _github_to_raw(url: str) -> list[str]:
    """把 GitHub tree/blob 網址轉成 raw README 網址,內容比 HTML 乾淨很多。"""
    m = re.match(r"https://github\.com/([^/]+)/([^/]+)/(tree|blob)/([^/]+)/(.+)", url)
    if not m:
        return [url]
    owner, repo, kind, branch, path = m.groups()
    base = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path.rstrip('/')}"
    if kind == "blob":
        return [base]
    return [f"{base}/README.md", f"{base}/readme.md", f"{base}/index.md"]


def fetch_url_text(url: str) -> str:
    """抓取連結內容並轉成純文字,失敗時回傳說明字串而不是丟例外。"""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; tutorial-agent/1.0)"}
    for candidate in _github_to_raw(url):
        try:
            r = requests.get(candidate, headers=headers, timeout=20)
            if r.status_code != 200:
                continue
            if "html" in r.headers.get("Content-Type", ""):
                soup = BeautifulSoup(r.text, "html.parser")
                for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                    tag.decompose()
                text = soup.get_text("\n")
            else:
                text = r.text
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                return text[:MAX_REF_CHARS]
        except requests.RequestException:
            continue
    return f"(無法讀取 {url},請依你對該主題的知識撰寫)"


def build_task(outline: str) -> str:
    """找出大綱中所有連結,抓取內容後附在任務後面,當作參考資料。"""
    urls = re.findall(r"https?://\S+", outline)
    refs = []
    for u in urls:
        print(f"  抓取參考資料: {u}")
        refs.append(f"### Reference for {u}\n{fetch_url_text(u)}")
    return (
        "You are an evangelist, you need to write a draft based on the following outline "
        "and the reference material fetched from the link in each section.\n\n"
        f"## Outline\n{outline}\n\n## Reference material\n" + "\n\n".join(refs)
    )


# ---------------------------------------------------------------- Agents
def evangelist_agent(task: str) -> str:
    """寫初稿。"""
    resp = client.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": EvangelistInstructions},
            {"role": "user", "content": task},
        ],
        options={"num_ctx": NUM_CTX, "temperature": 0.7},
    )
    return resp["message"]["content"].strip()


def reviewer_agent(draft: str) -> ReviewResult:
    """審稿。用 format=JSON schema 強制結構化輸出;字數門檻另外用 Python 確保正確
    (小型本機模型不擅長數字數)。"""
    words = len(draft.split())
    try:
        resp = client.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": ContentReviewerInstructions},
                {"role": "user", "content": draft},
            ],
            format=ReviewAgent.model_json_schema(),
            options={"num_ctx": NUM_CTX, "temperature": 0},
        )
        parsed = ReviewAgent.model_validate_json(resp["message"]["content"])
        result, reason = parsed.review_result, parsed.reason
    except Exception as e:  # 模型沒吐出合法 JSON 時,退回純字數判斷
        print(f"  (審稿模型輸出解析失敗,改用字數判斷: {e})")
        result, reason = "Yes", "The content is good"

    # 確定性的字數檢查,覆蓋模型的判斷
    if words < MIN_WORDS:
        result, reason = "No", f"Content is too short ({words} words)"
    elif result == "No" and reason.strip().lower().startswith("content is too short"):
        result, reason = "Yes", "The content is good"

    return ReviewResult(result, reason, draft)


def publisher(draft: str, out_dir: str = "output") -> str:
    """存檔,檔名如 20240101123045.md。"""
    Path(out_dir).mkdir(exist_ok=True)
    path = Path(out_dir) / f"{datetime.now():%Y%m%d%H%M%S}.md"
    path.write_text(draft, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------- 條件分支
def select_target(review: ReviewResult) -> str:
    """核心條件判斷:Yes -> save_draft,No -> handle_review"""
    return "save_draft" if review.review_result == "Yes" else "handle_review"


# ---------------------------------------------------------------- 工作流程
def run_workflow(task: str) -> str:
    prompt = task
    review = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"[第 {attempt} 次] Evangelist 寫稿中...")
        draft = evangelist_agent(prompt)

        print("Reviewer 審稿中...")
        review = reviewer_agent(draft)
        print(f"審稿結果: {review.review_result} - {review.reason}")

        if select_target(review) == "save_draft":
            path = publisher(review.draft_content)
            return f"已發布: {path}"

        # handle_review 分支:把失敗原因回饋給 Evangelist,重寫
        prompt = (
            f"{task}\n\n上一版草稿審核未通過,原因:{review.reason}\n"
            "請修正後重新撰寫完整草稿。"
        )

    return f"Review failed after {MAX_ATTEMPTS} attempts: {review.reason}"


def check_ollama() -> None:
    """啟動前確認 Ollama 服務與模型都可用,給出明確的錯誤提示。"""
    try:
        names = [m.model for m in client.list().models]
    except Exception:
        raise SystemExit(f"連不上 Ollama({HOST}),請先啟動 Ollama 服務。")
    if not any(n == MODEL or n.split(":")[0] == MODEL for n in names):
        raise SystemExit(f"找不到模型 {MODEL},請先執行:ollama pull {MODEL}")


if __name__ == "__main__":
    check_ollama()
    print("準備參考資料...")
    task = build_task(OUTLINE_Content)
    print(run_workflow(task))
    print("done")
