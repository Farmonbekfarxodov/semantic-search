import os

from django.conf import settings
from django.contrib import messages
from django.db import connection
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from search.models import Document
from search.services.indexer import submit_document_for_indexing
from search.services.search_engine import semantic_search


def _parse_document_id(raw_value: str | None) -> int | None:
    if not raw_value:
        return None
    try:
        value = int(raw_value)
        return value if value > 0 else None
    except (TypeError, ValueError):
        return None


def _is_valid_pdf(uploaded_file) -> tuple[bool, str]:
    filename = os.path.basename(uploaded_file.name or "")
    if not filename.lower().endswith(".pdf"):
        return False, f"«{filename}» PDF fayl emas (faqat .pdf ruxsat etilgan)."

    max_bytes = getattr(settings, "MAX_UPLOAD_SIZE_BYTES", 50 * 1024 * 1024)
    if uploaded_file.size > max_bytes:
        max_mb = getattr(settings, "MAX_UPLOAD_SIZE_MB", 50)
        return False, f"«{filename}» hajmi {max_mb} MB limitidan oshib ketdi."

    pos = uploaded_file.tell() if hasattr(uploaded_file, "tell") else 0
    header = uploaded_file.read(5)
    uploaded_file.seek(pos)
    if header != b"%PDF-":
        return False, f"«{filename}» haqiqiy PDF sarlavhasiga (%PDF-) ega emas."

    return True, ""


@require_GET
def index(request: HttpRequest) -> HttpResponse:
    has_query_param = "q" in request.GET
    query = (request.GET.get("q") or "").strip()
    selected_document_id = _parse_document_id(request.GET.get("document_id"))

    documents = list(Document.objects.all())
    ready_documents = [d for d in documents if d.status == Document.Status.READY]
    has_ready_documents = len(ready_documents) > 0

    results = []
    search_warning = ""
    searched = False

    if has_query_param:
        if not query:
            search_warning = "Iltimos, qidirish uchun so'z, ibora yoki gap kiriting."
        elif not has_ready_documents:
            searched = True
        else:
            searched = True
            results = semantic_search(query, document_id=selected_document_id)

    context = {
        "query": query,
        "selected_document_id": selected_document_id,
        "documents": documents,
        "ready_documents": ready_documents,
        "has_ready_documents": has_ready_documents,
        "results": results,
        "searched": searched,
        "search_warning": search_warning,
        "max_upload_size_mb": getattr(settings, "MAX_UPLOAD_SIZE_MB", 50),
    }
    return render(request, "search/index.html", context)


@require_POST
def upload_documents(request: HttpRequest) -> HttpResponse:
    files = request.FILES.getlist("files") or request.FILES.getlist("file")
    if not files:
        messages.error(request, "Yuklash uchun kamida bitta PDF fayl tanlang.")
        return redirect("search:index")

    uploaded_count = 0
    errors: list[str] = []

    for uploaded_file in files:
        valid, error_msg = _is_valid_pdf(uploaded_file)
        if not valid:
            errors.append(error_msg)
            continue

        title = os.path.basename(uploaded_file.name or "document.pdf")[:255]
        doc = Document.objects.create(
            title=title,
            file=uploaded_file,
            status=Document.Status.PENDING,
        )
        submit_document_for_indexing(doc.id)
        uploaded_count += 1

    if uploaded_count:
        messages.success(
            request,
            f"{uploaded_count} ta PDF fayl yuklandi va fonda indekslash navbatiga qo'yildi.",
        )
    for err in errors:
        messages.error(request, err)

    return redirect("search:index")


@require_POST
def delete_document(request: HttpRequest, doc_id: int) -> HttpResponse:
    doc = get_object_or_404(Document, pk=doc_id)
    title = doc.title

    if doc.file:
        try:
            doc.file.delete(save=False)
        except OSError:
            pass

    doc.delete()
    messages.success(request, f"«{title}» hujjati va uning barcha vektorlari o'chirildi.")
    return redirect("search:index")


@require_GET
def document_status(request: HttpRequest) -> JsonResponse:
    documents = Document.objects.all()
    payload = []
    has_active = False

    for doc in documents:
        if doc.status in (Document.Status.PENDING, Document.Status.PROCESSING):
            has_active = True
        local_dt = timezone.localtime(doc.created_at)
        payload.append(
            {
                "id": doc.id,
                "title": doc.title,
                "status": doc.status,
                "status_display": doc.get_status_display(),
                "error_message": doc.error_message,
                "page_count": doc.page_count,
                "chunk_count": doc.chunk_count,
                "created_at": local_dt.strftime("%d.%m.%Y %H:%M"),
            }
        )

    return JsonResponse({"documents": payload, "has_active": has_active})


@require_GET
def health_check(request: HttpRequest) -> JsonResponse:
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()
    except Exception as exc:
        return JsonResponse(
            {"status": "error", "database": str(exc)},
            status=503,
        )

    return JsonResponse({"status": "ok", "database": "connected"})


@require_GET
def api_search(request: HttpRequest) -> JsonResponse:
    query = (request.GET.get("q") or "").strip()
    if not query:
        return JsonResponse(
            {"error": "Qidiruv so'rovi (q) bo'sh bo'lmasligi kerak."},
            status=400,
        )

    document_id = _parse_document_id(request.GET.get("document_id"))
    results = semantic_search(query, document_id=document_id)

    return JsonResponse(
        {
            "query": query,
            "document_id": document_id,
            "count": len(results),
            "results": [
                {
                    "document_id": r.document_id,
                    "document_title": r.document_title,
                    "page_number": r.page_number,
                    "chunk_index": r.chunk_index,
                    "content": r.content,
                    "similarity": r.similarity,
                }
                for r in results
            ],
        }
    )
