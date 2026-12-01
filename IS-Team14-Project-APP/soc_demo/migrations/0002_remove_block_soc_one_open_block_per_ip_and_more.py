from django.conf import settings
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('soc_demo', '0001_initial'),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.RemoveConstraint(
            model_name='block',
            name='soc_one_open_block_per_ip',
        ),
        migrations.AddField(
            model_name='block',
            name='superseded',
            field=models.BooleanField(default=False),
        ),
        migrations.AddConstraint(
            model_name='block',
            constraint=models.UniqueConstraint(condition=models.Q(('revoked_at__isnull', True), ('superseded', False)), fields=('source_ip',), name='soc_one_open_block_per_ip'),
        ),
    ]
