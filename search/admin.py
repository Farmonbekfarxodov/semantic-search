from django.contrib import admin

from search.models import Document, DocumentChunk


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("id", "title", "status", "page_count", "chunk_count", "created_at")
    list_filter = ("status",)
    search_fields = ("title",)


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = ("id", "document", "page_number", "chunk_index")
    list_filter = ("document",)
