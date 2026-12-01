from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("soc_demo", "0002_remove_block_soc_one_open_block_per_ip_and_more")]

    operations = [
        migrations.AddField(
            model_name="event",
            name="gateway_mode",
            field=models.CharField(
                choices=[("observe", "Observe"), ("enforce", "Enforce")],
                default="observe",
                max_length=8,
            ),
        ),
    ]
