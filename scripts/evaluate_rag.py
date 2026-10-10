"""Đánh giá chất lượng RAG hỏi đáp nội quy trên bộ câu hỏi có đáp án.

Chạy với MongoDB Atlas Vector Search và Gemini thật (cùng biến môi trường như service):

    python scripts/evaluate_rag.py tests/evaluation/datasets/rag_eval_vi.jsonl

Mỗi dòng của file JSONL:

    {"id": "Q01", "question": "...", "expected_contains": ["23 giờ"], "must_refuse": false,
     "history": [["câu hỏi trước", "câu trả lời trước"]]}

- ``expected_contains``: đoạn văn bản phải xuất hiện trong chunk đúng (không phân biệt hoa thường).
- ``must_refuse``: true nếu tài liệu không có thông tin; câu trả lời phải không có căn cứ
  (grounded=false).
- ``history``: tùy chọn, các lượt hỏi đáp trước để kiểm tra câu hỏi nối tiếp.

Chỉ số:
- Truy xuất: Hit@k (chunk đúng nằm trong top-k) và MRR, tính trên câu hỏi đã viết lại
  nếu có lịch sử.
- Sinh: tỷ lệ câu có căn cứ dẫn đúng nguồn (citation chứa ``expected_contains``),
  tỷ lệ từ chối đúng, độ trễ P50/P95.

Câu hỏi đánh giá được lưu vào lịch sử hội thoại với ``user_id=rag-eval`` để dễ lọc/xóa.
Kết quả ghi ra ``tests/evaluation/rag_eval_report.json``.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.bootstrap.container import Container  # noqa: E402
from app.core.settings import get_settings  # noqa: E402
from app.modules.rag.application.dto import AskQuestionCommand  # noqa: E402
from app.modules.rag.infrastructure.providers import (  # noqa: E402
    GeminiEmbeddingProvider,
    GeminiLlmProvider,
)

REPORT_FILE = PROJECT_ROOT / "tests" / "evaluation" / "rag_eval_report.json"
EVAL_USER = "rag-eval"


def matches(text: str, expected: list[str]) -> bool:
    folded = " ".join(text.casefold().split())
    return any(" ".join(item.casefold().split()) in folded for item in expected)


def load_dataset(path: Path) -> list[dict]:
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip() and not line.lstrip().startswith("//"):
            item = json.loads(line)
            if not item.get("must_refuse") and not item.get("expected_contains"):
                raise ValueError(f"Line {number}: expected_contains is required unless must_refuse")
            items.append(item)
    return items


async def evaluate(dataset: Path, k: int) -> dict:
    settings = get_settings()
    container = Container(settings)
    await container.startup()
    if not container.ready or container.ask_question is None or container.repository is None:
        raise SystemExit(f"Service is not configured: {', '.join(container.missing_configuration)}")
    assert container.gemini_client is not None
    embeddings = GeminiEmbeddingProvider(
        container.gemini_client, settings.gemini_embedding_model, settings.embedding_dimensions
    )
    llm = GeminiLlmProvider(
        container.gemini_client,
        settings.gemini_llm_model,
        settings.llm_max_output_tokens,
        settings.llm_answer_temperature,
        settings.llm_answer_thinking_budget,
    )

    rows = []
    try:
        for item in load_dataset(dataset):
            history = "\n".join(
                f"Người dùng: {question}\nTrợ lý: {answer}"
                for question, answer in item.get("history", [])
            )
            retrieval_question = (
                await llm.rewrite_question(history, item["question"])
                if history
                else item["question"]
            )
            vector = await embeddings.embed_query(retrieval_question)
            retrieved = await container.repository.search(
                vector, max(k, settings.retrieval_limit), settings.retrieval_num_candidates
            )
            rank = next(
                (
                    index
                    for index, chunk in enumerate(retrieved[:k], start=1)
                    if matches(chunk.content, item.get("expected_contains", []))
                ),
                None,
            )

            conversation_id = None
            for question, answer in item.get("history", []):
                conversation_id = conversation_id or f"rag-eval-{item['id']}-{int(time.time())}"
                await container.repository.save_interaction(
                    conversation_id, EVAL_USER, question, answer, (), True
                )
            started = time.perf_counter()
            result = await container.ask_question.execute(
                AskQuestionCommand(
                    question=item["question"], conversation_id=conversation_id, user_id=EVAL_USER
                )
            )
            latency = time.perf_counter() - started
            rows.append(
                {
                    "id": item["id"],
                    "must_refuse": bool(item.get("must_refuse")),
                    "retrieval_question": retrieval_question,
                    "rank": rank,
                    "grounded": result.grounded,
                    "citation_correct": any(
                        matches(citation.excerpt, item.get("expected_contains", []))
                        for citation in result.citations
                    ),
                    "latency_s": round(latency, 3),
                    "answer": result.answer,
                }
            )
            print(f"{item['id']}: rank={rank} grounded={result.grounded} {latency:.1f}s")
    finally:
        await container.shutdown()

    answerable = [row for row in rows if not row["must_refuse"]]
    refusals = [row for row in rows if row["must_refuse"]]
    latencies = sorted(row["latency_s"] for row in rows)
    report = {
        "dataset": str(dataset),
        "questions": len(rows),
        "settings": {
            "k": k,
            "chunk_size": settings.chunk_size,
            "retrieval_limit": settings.retrieval_limit,
            "retrieval_min_score": settings.retrieval_min_score,
            "llm_model": settings.gemini_llm_model,
        },
        "retrieval": {
            f"hit_at_{k}": round(
                sum(r["rank"] is not None for r in answerable) / len(answerable), 3
            )
            if answerable
            else None,
            "mrr": round(sum(1 / r["rank"] for r in answerable if r["rank"]) / len(answerable), 3)
            if answerable
            else None,
        },
        "generation": {
            "grounded_with_correct_citation": round(
                sum(r["grounded"] and r["citation_correct"] for r in answerable) / len(answerable),
                3,
            )
            if answerable
            else None,
            "correct_refusal_rate": round(
                sum(not r["grounded"] for r in refusals) / len(refusals), 3
            )
            if refusals
            else None,
            "latency_p50_s": statistics.median(latencies) if latencies else None,
            "latency_p95_s": latencies[int(0.95 * (len(latencies) - 1))] if latencies else None,
        },
        "rows": rows,
    }
    REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("retrieval", "generation")}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(evaluate(args.dataset, args.k))


if __name__ == "__main__":
    main()
