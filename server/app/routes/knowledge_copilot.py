from __future__ import annotations

from io import BytesIO
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from pypdf import PdfReader

from ..auth import (
    get_current_user,
    get_user_embedding_config,
    get_user_model_config,
    get_user_reranker_config,
)
from ..services.knowledge_copilot import (
    answer_knowledge_question,
    delete_document,
    ingest_document,
    list_documents,
)


router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


class DocumentRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)
    sourceType: str = Field(default="manual", max_length=50)
    sourceUri: str = Field(default="", max_length=1000)
    category: str = Field(default="general", max_length=80)
    department: str = Field(default="", max_length=80)
    version: str = Field(default="1.0", max_length=50)
    status: str = Field(default="active", max_length=30)
    effectiveFrom: Optional[str] = None
    effectiveTo: Optional[str] = None
    aclGroups: list[str] = Field(default_factory=lambda: ["owner"])


class KnowledgeQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    sessionId: str = Field(default="knowledge", max_length=100)
    history: list[dict] = Field(default_factory=list, max_length=30)


@router.get("/documents")
async def knowledge_documents(user: dict = Depends(get_current_user)) -> dict:
    return {"documents": list_documents(user["id"])}


@router.post("/documents")
async def add_knowledge_document(
    body: DocumentRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    try:
        return ingest_document(
            user["id"],
            title=body.title,
            content=body.content,
            source_type=body.sourceType,
            source_uri=body.sourceUri,
            category=body.category,
            department=body.department,
            version=body.version,
            status=body.status,
            effective_from=body.effectiveFrom,
            effective_to=body.effectiveTo,
            acl_groups=body.aclGroups,
            embedding_config=get_user_embedding_config(user["id"]),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/documents/upload")
async def upload_knowledge_document(
    file: UploadFile = File(...),
    title: str = Form(""),
    category: str = Form("general"),
    version: str = Form("1.0"),
    department: str = Form(""),
    user: dict = Depends(get_current_user),
) -> dict:
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="文件不能超过 10MB")
    filename = file.filename or "document"
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix == "pdf":
        try:
            reader = PdfReader(BytesIO(raw))
            content = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="PDF 解析失败") from exc
    elif suffix in {"txt", "md", "markdown", "csv"}:
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = raw.decode("gb18030", errors="replace")
    else:
        raise HTTPException(status_code=400, detail="目前支持 TXT、Markdown、CSV 和 PDF")
    if not content.strip():
        raise HTTPException(status_code=400, detail="没有从文件中提取到文本")
    try:
        return ingest_document(
            user["id"],
            title=title.strip() or filename.rsplit(".", 1)[0],
            content=content,
            source_type=suffix or "file",
            source_uri=filename,
            category=category or "general",
            department=department,
            version=version or "1.0",
            embedding_config=get_user_embedding_config(user["id"]),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/documents/{document_id}")
async def remove_knowledge_document(
    document_id: str,
    user: dict = Depends(get_current_user),
) -> dict:
    if not delete_document(user["id"], document_id):
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"success": True}


@router.post("/query")
async def knowledge_query(
    body: KnowledgeQueryRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    return await answer_knowledge_question(
        user_id=user["id"],
        session_id=body.sessionId,
        question=body.question,
        history=body.history,
        model_config=get_user_model_config(user["id"]),
        embedding_config=get_user_embedding_config(user["id"]),
        reranker_config=get_user_reranker_config(user["id"]),
    )
