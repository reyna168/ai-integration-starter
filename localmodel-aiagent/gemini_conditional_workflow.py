"""
條件式 Agent 工作流程 (Gemini 版)
流程: Evangelist 寫稿 -> Reviewer 審稿 -> 條件分支(通過就存檔 / 不通過就回頭重寫)

安裝:  pip install -U google-genai pydantic python-dotenv
.env :  GEMINI_API_KEY=你的金鑰
        GEMINI_MODEL=gemini-3.6-flash   (可選，可換成帳號支援的 Gemini 模型)
"""
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("找不到 GEMINI_API_KEY，請先在 .env 檔案或環境變數中設定。")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
MAX_ATTEMPTS = 3  # 審稿不過時，最多重寫幾次
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

client = genai.Client(api_key=API_KEY)

# ---------------------------------------------------------------- Instructions
EvangelistInstructions = """
You are a technology evangelist. Create a first draft for a technical tutorial.
1. Each knowledge point in the outline includes a link. Read/search the related content from the link, then expand on it.
2. Each knowledge point must be explained in detail.
3. Rewrite the content according to the requirements, including the title, outline and corresponding content. You do not need to follow the outline in strict order.
4. The content must be more than 200 words.
5. Output ONLY the draft in Markdown format, with no extra commentary.
"""

ContentReviewerInstructions = """
You are a content reviewer for a publishing company. Check whether the tutorial draft meets these requirements:
1. If the draft is less than 200 words, set 'review_result' to 'No' and 'reason' to 'Content is too short'.
   If it is more than 200 words, set 'review_result' to 'Yes' and 'reason' to 'The content is good'.
2. Set 'draft_content' to the original draft content.
3. Return JSON with fields 'review_result' (Yes or No), 'reason' (string), 'draft_content' (string).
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
    draft_content: str


@dataclass
class ReviewResult:
    review_result: str
    reason: str
    draft_content: str


# ---------------------------------------------------------------- 輔助函式
def _call_with_retry(fn, max_retries: int = 3, base_delay: float = 2.0):
    """遇到 429 限流或暫時性伺服器錯誤時進行指數退避重試。"""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except APIError as e:
            status = getattr(e, "code", None)
            if status in RETRYABLE_STATUS_CODES and attempt < max_retries:
                sleep_sec = base_delay * (2**attempt) + random.uniform(0.2, 0.8)
                print(f"  [重試 {attempt + 1}/{max_retries}] 狀態碼 {status}，{sleep_sec:.1f}s 後重試...")
                time.sleep(sleep_sec)
                continue
            raise


# ---------------------------------------------------------------- Agents
def evangelist_agent(task: str) -> str:
    """寫初稿。結合 Google Search 與 URL Context 讀取連結內容。"""
    def _invoke():
        return client.models.generate_content(
            model=MODEL,
            contents=task,
            config=types.GenerateContentConfig(
                system_instruction=EvangelistInstructions,
                tools=[
                    types.Tool(google_search=types.GoogleSearch()),
                    types.Tool(url_context=types.UrlContext()),
                ],
            ),
        )

    resp = _call_with_retry(_invoke)
    text = (resp.text or "").strip()
    if not text:
        raise RuntimeError("Evangelist 未回傳有效文字內容（可能被安全機制攔截或工具無回傳）。")
    return text


def reviewer_agent(draft: str) -> ReviewResult:
    """審稿。使用 response_schema 強制輸出符合 Pydantic 定義的 JSON。"""
    def _invoke():
        return client.models.generate_content(
            model=MODEL,
            contents=draft,
            config=types.GenerateContentConfig(
                system_instruction=ContentReviewerInstructions,
                response_mime_type="application/json",
                response_schema=ReviewAgent,
            ),
        )

    resp = _call_with_retry(_invoke)
    raw_json = resp.text or "{}"
    parsed = ReviewAgent.model_validate_json(raw_json)
    return ReviewResult(
        review_result=parsed.review_result,
        reason=parsed.reason,
        draft_content=parsed.draft_content,
    )


def publisher(draft: str, out_dir: str = "output") -> str:
    """存檔至本機 output/ 目錄。"""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"{datetime.now():%Y%m%d%H%M%S}.md"
    path.write_text(draft, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------- 條件分支
def select_target(review: ReviewResult) -> str:
    """核心條件判斷: Yes -> save_draft, No -> handle_review"""
    return "save_draft" if review.review_result == "Yes" else "handle_review"


# ---------------------------------------------------------------- 工作流程
def run_workflow(task: str) -> str:
    prompt = task
    last_reason = "未知原因"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"[第 {attempt}/{MAX_ATTEMPTS}] Evangelist 寫稿中...")
        draft = evangelist_agent(prompt)

        print("Reviewer 審稿中...")
        review = reviewer_agent(draft)
        last_reason = review.reason
        print(f"審稿結果: {review.review_result} - {review.reason}")

        if select_target(review) == "save_draft":
            path = publisher(review.draft_content)
            return f"已發布: {path}"

        prompt = (
            f"{task}\n\n上一版草稿審核未通過，原因：{review.reason}\n"
            "請修正後重新撰寫完整草稿。"
        )

    return f"Review failed after {MAX_ATTEMPTS} attempts: {last_reason}"


if __name__ == "__main__":
    task = (
        "You are an evangelist, you need to write a draft based on the following outline "
        "and the content provided in the link corresponding to each section.\n"
        "The provided outline content and related links are as follows:\n"
        + OUTLINE_Content
    )
    print(run_workflow(task))
    print("done")