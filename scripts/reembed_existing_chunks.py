"""Add Gemini embeddings to existing document chunks without deleting OpenAI vectors."""

import argparse
import asyncio
from typing import Any

from pymongo import AsyncMongoClient

from app.core.settings import get_settings
from app.modules.rag.infrastructure.providers import GeminiEmbeddingProvider
from app.modules.rag.infrastructure.providers.gemini_client import create_gemini_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


async def migrate(batch_size: int) -> None:
    settings = get_settings()
    if (
        not settings.mongodb_uri.get_secret_value()
        or not settings.gemini_api_key.get_secret_value()
    ):
        raise SystemExit("Cần cấu hình MONGODB_URI và GEMINI_API_KEY trong .env.")
    if batch_size < 1:
        raise SystemExit("--batch-size phải lớn hơn 0.")

    mongo_client: AsyncMongoClient[Any] = AsyncMongoClient(
        settings.mongodb_uri.get_secret_value(), serverSelectionTimeoutMS=5000
    )
    gemini_client = create_gemini_client(settings)
    provider = GeminiEmbeddingProvider(
        gemini_client, settings.gemini_embedding_model, settings.embedding_dimensions
    )
    collection = mongo_client[settings.mongodb_database]["document_chunks"]
    query = {
        "status": {"$ne": "deleted"},
        "gemini_embedding": {"$exists": False},
    }
    migrated = 0
    try:
        while True:
            projection = {"_id": 1, "content": 1, "section": 1}
            cursor = collection.find(query, projection).limit(batch_size)
            chunks = [chunk async for chunk in cursor]
            if not chunks:
                break
            # Giống lúc ingest: nhúng kèm đường dẫn tiêu đề nếu đoạn có section.
            texts = [
                f"{chunk['section']}\n{chunk['content']}"
                if chunk.get("section")
                else chunk["content"]
                for chunk in chunks
            ]
            vectors = await provider.embed_documents(texts)
            for chunk, vector in zip(chunks, vectors, strict=True):
                await collection.update_one(
                    {"_id": chunk["_id"], "gemini_embedding": {"$exists": False}},
                    {"$set": {"gemini_embedding": vector}},
                )
                migrated += 1
            print(f"Đã tạo Gemini embedding cho {migrated} đoạn tài liệu.")
    finally:
        await gemini_client.aio.aclose()
        await mongo_client.close()


if __name__ == "__main__":
    asyncio.run(migrate(parse_args().batch_size))
