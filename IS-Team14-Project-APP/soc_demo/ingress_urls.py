from django.urls import re_path

from .ingress import ingest

urlpatterns = [re_path(r"^.*$", ingest)]
