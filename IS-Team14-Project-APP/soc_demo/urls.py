from django.urls import path

from . import api

urlpatterns = [
    path("", api.dashboard),
    path("assets/<str:name>", api.assets),
    path("api/session", api.session),
    path("api/login", api.sign_in),
    path("api/logout", api.sign_out),
    path("api/overview", api.overview),
    path("api/gateway-mode", api.set_gateway_mode),
    path("api/thresholds", api.secbert_thresholds),
    path("api/events", api.events),
    path("api/events/clear", api.clear_events),
    path("api/events/<uuid:event_id>", api.event_detail),
    path("api/events/<uuid:event_id>/reviews", api.review),
    path("api/blocks", api.blocks),
    path("api/blocks/<int:block_id>/revoke", api.revoke),
]
