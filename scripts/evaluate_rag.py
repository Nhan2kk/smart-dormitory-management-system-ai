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

Tùy chọn:
- ``--retrieval-only``: chỉ đo truy xuất (không gọi LLM trả lời) — hợp với hạn mức Gemini
  miễn phí (gemini-2.5-flash chỉ 5 lượt/phút); vẫn gọi LLM để viết lại câu hỏi có lịch sử.
- ``--limit N``: chỉ chạy N câu đầu. ``--delay S``: nghỉ S giây giữa các câu (tránh lỗi 429).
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
from app.core.exceptions import ExternalServiceError  # noqa: E402
from app.core.settings import get_settings  # noqa: E402
from app.modules.rag.application.dto import AskQuestionCommand  # noqa: E402
from app.modules.rag.infrastructure.providers import GeminiLlmProvider  # noqa: E402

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


def _score_stats(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "min": round(ordered[0], 4),
        "median": round(statistics.median(ordered), 4),
        "max": round(ordered[-1], 4),
    }


async def evaluate(
    dataset: Path, k: int, retrieval_only: bool = False, limit: int | None = None, delay: float = 0
) -> dict:
    settings = get_settings()
    container = Container(settings)
    await container.startup()
    if not container.ready or container.ask_question is None or container.repository is None:
        raise SystemExit(f"Service is not configured: {', '.join(container.missing_configuration)}")
    assert container.gemini_client is not None
    llm = GeminiLlmProvider(
        container.gemini_client,
        settings.gemini_llm_model,
        settings.llm_max_output_tokens,
        settings.llm_answer_temperature,
        settings.llm_answer_thinking_budget,
    )

    rows = []
    try:
        items = load_dataset(dataset)[:limit] if limit else load_dataset(dataset)
        for position, item in enumerate(items):
            if position and delay:
                await asyncio.sleep(delay)
            history = "\n".join(
                f"Người dùng: {question}\nTrợ lý: {answer}"
                for question, answer in item.get("history", [])
            )
            retrieval_question = item["question"]
            if history:
                try:
                    retrieval_question = await llm.rewrite_question(history, item["question"])
                except ExternalServiceError:
                    if not retrieval_only:
                        raise
                    # Hết hạn mức sinh văn bản: ghép câu hỏi trước để vẫn đo được truy xuất.
                    previous = item["history"][-1][0]
                    retrieval_question = f"{previous} {item['question']}"
                    print(f"{item['id']}: rewrite unavailable, using '{retrieval_question}'")
            # Đo đúng bước truy xuất mà service dùng (lọc điểm, bỏ trùng, xếp hạng lại...).
            retrieved = await container.ask_question.retrieve(retrieval_question)
            rank = next(
                (
                    index
                    for index, chunk in enumerate(retrieved[:k], start=1)
                    if matches(chunk.content, item.get("expected_contains", []))
                ),
                None,
            )

            top_score = retrieved[0].score if retrieved else None
            # Hạng của nguồn (trọn Điều/mục) chứa đáp án trong ngữ cảnh thực sự gửi cho LLM.
            sources = await container.ask_question.build_sources(retrieved)
            source_rank = next(
                (
                    index
                    for index, source in enumerate(sources, start=1)
                    if matches(source.content, item.get("expected_contains", []))
                ),
                None,
            )
            if retrieval_only:
                rows.append(
                    {
                        "id": item["id"],
                        "must_refuse": bool(item.get("must_refuse")),
                        "retrieval_question": retrieval_question,
                        "rank": rank,
                        "source_rank": source_rank,
                        "sources": len(sources),
                        "context_chars": sum(len(source.content) for source in sources),
                        "top_score": top_score,
                        "top_contents": [chunk.content[:120] for chunk in retrieved[:k]],
                    }
                )
                print(f"{item['id']}: rank={rank} source_rank={source_rank} top={top_score}")
                continue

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
                    "source_rank": source_rank,
                    "top_score": top_score,
                    "grounded": result.grounded,
                    # Nguồn được trích (cùng tài liệu + mục) có chứa đáp án trong toàn bộ nội dung.
                    "citation_correct": any(
                        matches(source.content, item.get("expected_contains", []))
                        for source in sources
                        for citation in result.citations
                        if (citation.document_id, citation.section)
                        == (source.document_id, source.section)
                    )
                    or any(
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
    latencies = sorted(row["latency_s"] for row in rows if "latency_s" in row)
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
            # Trên các nguồn đã gom/mở rộng: đáp án có nằm trong ngữ cảnh gửi LLM không.
            "context_hit": round(
                sum(r["source_rank"] is not None for r in answerable) / len(answerable), 3
            )
            if answerable
            else None,
            "context_mrr": round(
                sum(1 / r["source_rank"] for r in answerable if r["source_rank"]) / len(answerable),
                3,
            )
            if answerable
            else None,
        },
        "top_score": {
            "answerable": _score_stats(
                [r["top_score"] for r in answerable if r["top_score"] is not None]
            ),
            "must_refuse": _score_stats(
                [r["top_score"] for r in refusals if r["top_score"] is not None]
            ),
        },
        "generation": None
        if retrieval_only
        else {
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
    summary = {key: report[key] for key in ("retrieval", "top_score", "generation")}
    print(json.dumps(summary, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=0)
    args = parser.parse_args()
    asyncio.run(evaluate(args.dataset, args.k, args.retrieval_only, args.limit, args.delay))


if __name__ == "__main__":
    main()
