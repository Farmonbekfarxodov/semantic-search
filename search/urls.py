from django.urls import path

from search import views

app_name = "search"

urlpatterns = [
    path("", views.index, name="index"),
    path("documents/upload/", views.upload_documents, name="upload_documents"),
    path("documents/<int:doc_id>/delete/", views.delete_document, name="delete_document"),
    path("documents/status/", views.document_status, name="document_status"),
    path("health/", views.health_check, name="health_check"),
    path("api/search/", views.api_search, name="api_search"),
]
