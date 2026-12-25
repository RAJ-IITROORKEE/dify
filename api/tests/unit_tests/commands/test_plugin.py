"""Regression tests for the plugin CLI transaction boundaries."""

import json
from uuid import uuid4

import click
import pytest
from click.testing import CliRunner
from sqlalchemy import event, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import QueuePool

import commands.plugin as plugin_commands
from commands.plugin import (
    backfill_plugin_auto_upgrade,
    setup_datasource_oauth_client,
    setup_system_trigger_oauth_client,
)
from core.tools.utils.system_encryption import decrypt_system_params, encrypt_system_params
from models.account import TenantPluginAutoUpgradeCategory, TenantPluginAutoUpgradeStrategy
from models.oauth import DatasourceOauthParamConfig
from models.trigger import TriggerOAuthSystemClient

type OAuthConfig = TriggerOAuthSystemClient | DatasourceOauthParamConfig

_COMMANDS = [
    pytest.param(setup_system_trigger_oauth_client, TriggerOAuthSystemClient, id="trigger"),
    pytest.param(setup_datasource_oauth_client, DatasourceOauthParamConfig, id="datasource"),
]
_PLUGIN_ID = "example/sample"
_PROVIDER = "oauth"
_PROVIDER_ID = f"{_PLUGIN_ID}/{_PROVIDER}"


def _config(model: type[OAuthConfig], plugin_id: str, provider: str, client_id: str) -> OAuthConfig:
    params = {"client_id": client_id}
    if model is TriggerOAuthSystemClient:
        return TriggerOAuthSystemClient(
            plugin_id=plugin_id, provider=provider, encrypted_oauth_params=encrypt_system_params(params)
        )
    return DatasourceOauthParamConfig(plugin_id=plugin_id, provider=provider, system_credentials=params)


def _client_id(config: OAuthConfig) -> str:
    if isinstance(config, TriggerOAuthSystemClient):
        return str(decrypt_system_params(config.encrypted_oauth_params)["client_id"])
    return str(config.system_credentials["client_id"])


@pytest.mark.parametrize(("command", "model"), _COMMANDS)
def test_oauth_setup_creates_and_replaces_only_the_requested_config(
    command: click.Command,
    model: type[OAuthConfig],
    sqlite_session_factory: sessionmaker[Session],
    sqlite_engine: Engine,
) -> None:
    """Real command execution commits one matching configuration and releases its session."""
    other_plugin = _config(model, "example/other", _PROVIDER, "other-plugin")
    other_provider = _config(model, _PLUGIN_ID, "other", "other-provider")
    with sqlite_session_factory.begin() as session:
        session.add_all([other_plugin, other_provider])

    runner = CliRunner()
    pool = sqlite_engine.pool
    assert isinstance(pool, QueuePool)
    first = runner.invoke(command, ["--provider", _PROVIDER_ID, "--client-params", json.dumps({"client_id": "first"})])
    assert first.exit_code == 0, first.exception
    assert "Deleted " not in first.output
    assert pool.checkedout() == 0
    with sqlite_session_factory() as session:
        created = session.scalars(select(model).where(model.plugin_id == _PLUGIN_ID, model.provider == _PROVIDER)).one()
        created_id = created.id
        assert _client_id(created) == "first"
        assert f"id: {created_id}" in first.output

    second = runner.invoke(
        command, ["--provider", _PROVIDER_ID, "--client-params", json.dumps({"client_id": "second"})]
    )
    assert second.exit_code == 0, second.exception
    assert "Deleted 1 existing oauth client params." in second.output
    assert pool.checkedout() == 0
    with sqlite_session_factory() as session:
        rows = {(row.plugin_id, row.provider): row for row in session.scalars(select(model))}
        assert len(rows) == 3
        replacement = rows[_PLUGIN_ID, _PROVIDER]
        assert replacement.id != created_id
        assert _client_id(replacement) == "second"
        assert f"id: {replacement.id}" in second.output
        assert rows[other_plugin.plugin_id, other_plugin.provider].id == other_plugin.id
        assert _client_id(rows[other_plugin.plugin_id, other_plugin.provider]) == "other-plugin"
        assert rows[other_provider.plugin_id, other_provider.provider].id == other_provider.id
        assert _client_id(rows[other_provider.plugin_id, other_provider.provider]) == "other-provider"


@pytest.mark.parametrize(("command", "model"), _COMMANDS)
def test_oauth_setup_rolls_back_replacement_when_insert_fails(
    command: click.Command,
    model: type[OAuthConfig],
    sqlite_session_factory: sessionmaker[Session],
    sqlite_engine: Engine,
) -> None:
    """A database failure after the delete leaves the previous configuration intact."""
    existing = _config(model, _PLUGIN_ID, _PROVIDER, "original")
    with sqlite_session_factory.begin() as session:
        session.add(existing)

    with sqlite_engine.begin() as connection:
        connection.exec_driver_sql(
            f"CREATE TRIGGER reject_oauth_insert BEFORE INSERT ON {model.__tablename__} "
            "BEGIN SELECT RAISE(ABORT, 'replacement rejected'); END"
        )

    result = CliRunner().invoke(
        command, ["--provider", _PROVIDER_ID, "--client-params", json.dumps({"client_id": "replacement"})]
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, IntegrityError)
    assert "replacement rejected" in str(result.exception)
    assert "setup successfully" not in result.output
    pool = sqlite_engine.pool
    assert isinstance(pool, QueuePool)
    assert pool.checkedout() == 0
    with sqlite_session_factory() as session:
        remaining = session.scalars(select(model)).one()
        assert remaining.id == existing.id
        assert _client_id(remaining) == "original"


@pytest.mark.parametrize(("command", "model"), _COMMANDS)
def test_oauth_setup_invalid_json_keeps_existing_config(
    command: click.Command,
    model: type[OAuthConfig],
    sqlite_session_factory: sessionmaker[Session],
    sqlite_engine: Engine,
) -> None:
    """Validation failure retains the stored configuration."""
    existing = _config(model, _PLUGIN_ID, _PROVIDER, "original")
    with sqlite_session_factory.begin() as session:
        session.add(existing)

    result = CliRunner().invoke(command, ["--provider", _PROVIDER_ID, "--client-params", "not-json"])
    assert result.exit_code == 0, result.exception
    assert "Error parsing client params:" in result.output
    pool = sqlite_engine.pool
    assert isinstance(pool, QueuePool)
    assert pool.checkedout() == 0
    with sqlite_session_factory() as session:
        remaining = session.scalars(select(model)).one()
        assert remaining.id == existing.id
        assert _client_id(remaining) == "original"


def _seed_legacy_strategies(session_factory: sessionmaker[Session], count: int) -> list[str]:
    """Give ``count`` tenants only the pre-category row and return their IDs in scan order."""
    tenant_ids = sorted(str(uuid4()) for _ in range(count))
    with session_factory.begin() as session:
        session.add_all([TenantPluginAutoUpgradeStrategy(tenant_id=tenant_id) for tenant_id in reversed(tenant_ids)])
    return tenant_ids


def _stored_categories(session_factory: sessionmaker[Session]) -> dict[str, set[TenantPluginAutoUpgradeCategory]]:
    stored: dict[str, set[TenantPluginAutoUpgradeCategory]] = {}
    with session_factory() as session:
        for row in session.scalars(select(TenantPluginAutoUpgradeStrategy)):
            stored.setdefault(row.tenant_id, set()).add(row.category)
    return stored


def test_auto_upgrade_backfill_reads_every_page_and_rolls_back_only_the_failed_tenant(
    sqlite_session_factory: sessionmaker[Session],
    sqlite_engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(plugin_commands, "_AUTO_UPGRADE_CANDIDATE_PAGE_SIZE", 2)
    tenant_ids = _seed_legacy_strategies(sqlite_session_factory, 5)
    rejected = tenant_ids[1]
    with sqlite_engine.begin() as connection:
        connection.exec_driver_sql(
            f"CREATE TRIGGER reject_backfill BEFORE INSERT ON {TenantPluginAutoUpgradeStrategy.__tablename__} "
            f"WHEN NEW.tenant_id = '{rejected}' BEGIN SELECT RAISE(ABORT, 'backfill rejected'); END"
        )
    pool = sqlite_engine.pool
    assert isinstance(pool, QueuePool)
    connections_in_use: list[int] = []
    event.listen(sqlite_engine, "commit", lambda _connection: connections_in_use.append(pool.checkedout()))

    result = CliRunner().invoke(backfill_plugin_auto_upgrade)

    assert result.exit_code == 0, result.exception
    assert "Found 5 candidate tenants." in result.output
    assert f"Failed tenant {rejected}: " in result.output
    assert "backfilled=4, created_rows=20, normalized=0, skipped=0, failed=1" in result.output
    # Only the tenant's own session holds a connection when it commits, so no candidate scan is left open.
    assert connections_in_use == [1, 1, 1, 1]
    assert pool.checkedout() == 0
    every_category = set(TenantPluginAutoUpgradeCategory)
    assert _stored_categories(sqlite_session_factory) == {
        tenant_id: {TenantPluginAutoUpgradeCategory.TOOL} if tenant_id == rejected else every_category
        for tenant_id in tenant_ids
    }
    with sqlite_session_factory() as session:
        unchanged = session.scalars(
            select(TenantPluginAutoUpgradeStrategy).where(TenantPluginAutoUpgradeStrategy.tenant_id == rejected)
        ).one()
        assert unchanged.upgrade_time_of_day == 0


def test_auto_upgrade_backfill_applies_the_limit_across_pages(
    sqlite_session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plugin_commands, "_AUTO_UPGRADE_CANDIDATE_PAGE_SIZE", 2)
    tenant_ids = _seed_legacy_strategies(sqlite_session_factory, 5)

    result = CliRunner().invoke(backfill_plugin_auto_upgrade, ["--limit", "3"])

    assert result.exit_code == 0, result.exception
    assert "Found 3 candidate tenants." in result.output
    stored = _stored_categories(sqlite_session_factory)
    backfilled = [tenant_id for tenant_id in tenant_ids if stored[tenant_id] == set(TenantPluginAutoUpgradeCategory)]
    assert backfilled == tenant_ids[:3]
