import os

os.environ["DB_PATH"] = "/tmp/test_app.db"

from app import db, tools  # noqa: E402
from app.rag import NO_ANSWER, build_prompt, chunk_text, sources  # noqa: E402


def test_chunk_respects_size():
    text = "\n\n".join(["段落" * 100] * 5)
    chunks = chunk_text(text, size=300, overlap=50)
    assert chunks and all(len(c) <= 300 for c in chunks)


def test_prompt_and_sources_are_shared_by_chat_and_stream():
    hits = [{"source": "return_policy.md", "text": "拆封後不可退貨",
             "distance": 0.2, "rerank_score": 0.9}]
    prompt = build_prompt("可以退貨嗎？", hits)
    assert "<documents>" in prompt and "return_policy.md" in prompt
    assert "可以退貨嗎？" in prompt
    assert build_prompt("可以退貨嗎？", []).startswith(NO_ANSWER)
    assert sources(hits) == [{"id": 1, "source": "return_policy.md",
                              "distance": 0.2, "rerank_score": 0.9}]


def test_order_tool_and_injection_safe():
    db.init_db()
    with db.conn() as c:
        c.execute("INSERT OR REPLACE INTO orders VALUES ('T1','x','已出貨','2026-12-01',1)")
    assert tools.dispatch("get_order_status", {"order_id": "t1"})["status"] == "已出貨"
    assert "error" in tools.dispatch("get_order_status", {"order_id": "' OR 1=1 --"})


def test_unknown_tool():
    assert "error" in tools.dispatch("rm_rf", {})
