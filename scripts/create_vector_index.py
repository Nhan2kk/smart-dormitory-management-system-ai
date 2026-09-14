"""Create the MongoDB Atlas Vector Search index declared by service settings."""

import argparse
import time
from typing import Any

from pymongo import MongoClient
from pymongo.errors import PyMongoError
from pymongo.operations import SearchIndexModel

from app.core.settings import get_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    missing = settings.validate_runtime_secrets()
    if "MONGODB_URI" in missing:
        raise SystemExit("Thiếu MONGODB_URI trong tệp .env.")

    with MongoClient[Any](
        settings.mongodb_uri.get_secret_value(), serverSelectionTimeoutMS=5000
    ) as client:
        database = client[settings.mongodb_database]
        if "document_chunks" not in database.list_collection_names():
            database.create_collection("document_chunks")
        collection = database["document_chunks"]
        existing = list(collection.list_search_indexes(settings.mongodb_gemini_vector_index))
        if not existing:
            definition: dict[str, Any] = {
                "fields": [
                    {
                        "type": "vector",
                        "path": "gemini_embedding",
                        "numDimensions": settings.embedding_dimensions,
                        "similarity": "cosine",
                    },
                    {"type": "filter", "path": "status"},
                    {"type": "filter", "path": "document_id"},
                    {"type": "filter", "path": "document_version"},
                ]
            }
            model = SearchIndexModel(
                definition=definition,
                name=settings.mongodb_gemini_vector_index,
                type="vectorSearch",
            )
            collection.create_search_index(model=model)
            print(
                f"Đã tạo index {settings.mongodb_gemini_vector_index}; đang chờ trạng thái READY..."
            )
        else:
            print(
                f"Index {settings.mongodb_gemini_vector_index} đã tồn tại; "
                "đang kiểm tra trạng thái..."
            )

        deadline = time.monotonic() + max(args.wait_seconds, 0)
        while True:
            indexes = list(collection.list_search_indexes(settings.mongodb_gemini_vector_index))
            status = indexes[0].get("status") if indexes else "NOT_FOUND"
            print(f"trạng_thái={status}")
            if status == "READY":
                return
            if time.monotonic() >= deadline:
                raise SystemExit("Hết thời gian chờ Vector Search index sẵn sàng.")
            time.sleep(5)


if __name__ == "__main__":
    try:
        main()
    except PyMongoError:
        raise SystemExit(
            "Không thể kết nối hoặc tạo Vector Search index trên MongoDB Atlas. "
            "Hãy kiểm tra MONGODB_URI, Network Access và quyền của database user."
        ) from None
