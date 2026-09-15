"""RAG chat and document-management routes."""

from typing import Annotated

from fastapi import APIRouter, File, Form, Header, Response, UploadFile, status

from app.api.dependencies import ContainerDependency
from app.modules.rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentAvailabilityRequest,
    DocumentListResponse,
    DocumentResponse,
    DocumentSearchRequest,
    FeedbackRequest,
)
from app.modules.rag.application.dto import AskQuestionCommand, IngestDocumentCommand

router = APIRouter()


@router.post("/chat", response_model=ChatResponse, summary="Ask a regulation question")
async def ask_question(payload: ChatRequest, container: ContainerDependency) -> ChatResponse:
    assert container.ask_question is not None
    answer = await container.ask_question.execute(
        AskQuestionCommand(
            question=payload.question,
            conversation_id=payload.conversation_id,
            user_id=payload.user_id,
            response_tone=payload.response_tone,
            response_language=payload.response_language,
            allow_out_of_scope=payload.allow_out_of_scope,
            use_regulations=payload.use_regulations,
        )
    )
    return ChatResponse.from_entity(answer)


@router.post(
    "/interactions/{interaction_id}/feedback",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Rate a RAG answer",
)
async def add_feedback(
    interaction_id: str, payload: FeedbackRequest, container: ContainerDependency
) -> Response:
    assert container.add_feedback is not None
    await container.add_feedback.execute(interaction_id, payload.rating, payload.comment)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a regulation document",
)
async def upload_document(
    container: ContainerDependency,
    file: Annotated[UploadFile, File(description="PDF, DOCX, TXT or Markdown")],
    document_id: Annotated[str | None, Form()] = None,
    x_user_id: Annotated[str | None, Header()] = None,
) -> DocumentResponse:
    assert container.ingest_document is not None
    settings = container.settings
    content = await file.read(settings.max_upload_size_bytes + 1)
    await file.close()
    document = await container.ingest_document.execute(
        IngestDocumentCommand(
            filename=file.filename or "unnamed",
            content_type=file.content_type or "application/octet-stream",
            content=content,
            document_id=document_id,
            uploaded_by=x_user_id,
        )
    )
    return DocumentResponse.from_entity(document)


@router.post(
    "/documents/searchRequest",
    response_model=DocumentListResponse,
    summary="Search document versions",
)
async def list_documents(
    container: ContainerDependency,
    payload: DocumentSearchRequest,
) -> DocumentListResponse:
    assert container.list_documents is not None
    documents, total = await container.list_documents.execute(payload.limit, payload.offset)
    return DocumentListResponse(
        items=[DocumentResponse.from_entity(item) for item in documents],
        total=total,
        limit=payload.limit,
        offset=payload.offset,
    )


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and its vector chunks",
)
async def delete_document(document_id: str, container: ContainerDependency) -> Response:
    assert container.delete_document is not None
    await container.delete_document.execute(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.patch(
    "/documents/{document_id}/availability",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Include or exclude a document from RAG retrieval",
)
async def set_document_availability(
    document_id: str,
    payload: DocumentAvailabilityRequest,
    container: ContainerDependency,
) -> Response:
    assert container.set_document_availability is not None
    await container.set_document_availability.execute(document_id, payload.enabled)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
