from django.db import migrations


def delete_mock_events(apps, schema_editor):
    if schema_editor.connection.vendor == "sqlite":
        schema_editor.execute("PRAGMA secure_delete=ON")
    Event = apps.get_model("soc_demo", "Event")
    Label = apps.get_model("soc_demo", "DetectionLabel")
    Review = apps.get_model("soc_demo", "Review")
    Block = apps.get_model("soc_demo", "Block")
    Audit = apps.get_model("soc_demo", "AuditEntry")
    database = schema_editor.connection.alias
    event_ids = list(Event.objects.using(database).filter(detector="mock").values_list("id", flat=True))
    for start in range(0, len(event_ids), 200):
        batch = event_ids[start:start + 200]
        targets = [str(value) for value in batch] + [value.hex for value in batch]
        Label.objects.using(database).filter(event_id__in=batch).delete()
        Review.objects.using(database).filter(event_id__in=batch).delete()
        Audit.objects.using(database).filter(action="review", target__in=targets).delete()
        Block.objects.using(database).filter(related_event_id__in=batch).update(related_event_id=None)
        Event.objects.using(database).filter(id__in=batch, detector="mock").delete()


class Migration(migrations.Migration):
    dependencies = [("soc_demo", "0003_event_gateway_mode")]
    operations = [migrations.RunPython(delete_mock_events)]
