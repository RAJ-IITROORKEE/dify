"""The auto-upgrade backfill on a database server, where a commit can end a cursor that is still open."""

from uuid import uuid4

from click.testing import CliRunner
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from commands.plugin import backfill_plugin_auto_upgrade
from models.account import TenantPluginAutoUpgradeCategory, TenantPluginAutoUpgradeStrategy


def test_backfill_finishes_although_every_tenant_commits(db_session_with_containers: Session) -> None:
    db_session_with_containers.add_all([TenantPluginAutoUpgradeStrategy(tenant_id=str(uuid4())) for _ in range(3)])
    db_session_with_containers.commit()

    result = CliRunner().invoke(backfill_plugin_auto_upgrade)

    assert result.exit_code == 0, result.exception
    assert "backfilled=3, created_rows=15, normalized=0, skipped=0, failed=0" in result.output
    row_count = db_session_with_containers.scalar(select(func.count()).select_from(TenantPluginAutoUpgradeStrategy))
    assert row_count == 3 * len(TenantPluginAutoUpgradeCategory)
