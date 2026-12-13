from __future__ import annotations

import json
import logging
from types import MappingProxyType

import pytest

from hermes_cli.plugins import (
    MAX_SYSTEM_PROMPT_SECTIONS_TOTAL_CHARS,
    PluginContext,
    PluginManager,
    PluginManifest,
    list_dropped_system_prompt_sections,
    resolve_system_prompt_section_max_chars,
    resolve_system_prompt_section_max_sections,
    resolve_system_prompt_section_total_chars,
)


def _context(manager: PluginManager, name: str = "example-plugin") -> PluginContext:
    return PluginContext(
        PluginManifest(name=name, key=name, source="user"),
        manager,
    )


def _isolated_plugins_config(tmp_path, monkeypatch, **plugins_cfg) -> None:
    """Bind HERMES_HOME to a throwaway home whose config.yaml carries *plugins_cfg*.

    Real config path, real merge: the resolvers must read what an operator actually writes, not
    a monkeypatched dict.
    """
    home = tmp_path / "hermes-home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({"plugins": plugins_cfg}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))


# ── Config registration + resolution ───────────────────────────────────────────


def test_config_defaults_register_the_section_budgets():
    """/config introspection sees the three keys, mirroring the historical hard caps."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    plugins_defaults = DEFAULT_CONFIG["plugins"]
    assert plugins_defaults["system_prompt_section_max_chars"] == 4_000
    assert plugins_defaults["system_prompt_section_total_chars"] == 8_000
    assert plugins_defaults["system_prompt_section_max_sections"] == 32


def test_section_budgets_default_to_the_hard_caps(tmp_path, monkeypatch):
    _isolated_plugins_config(tmp_path, monkeypatch)
    assert resolve_system_prompt_section_max_chars() == 4_000
    assert resolve_system_prompt_section_total_chars() == 8_000
    assert resolve_system_prompt_section_max_sections() == 32


def test_section_budgets_follow_the_config_override(tmp_path, monkeypatch):
    """24000 per-section / 64000 aggregate: three full-size sections now fit where 8000 dropped them."""
    _isolated_plugins_config(
        tmp_path, monkeypatch,
        system_prompt_section_max_chars=24_000,
        system_prompt_section_total_chars=64_000,
        system_prompt_section_max_sections=8,
    )
    assert resolve_system_prompt_section_max_chars() == 24_000
    assert resolve_system_prompt_section_total_chars() == 64_000
    assert resolve_system_prompt_section_max_sections() == 8

    manager = PluginManager()
    ctx = _context(manager)
    for section_id in ("example.one", "example.two", "example.three"):
        ctx.register_system_prompt_section(section_id, "z" * 4_000, max_chars=4_000)

    rendered = manager.render_system_prompt_sections({})
    # 3 x 4000 chars + framing exceeds the stock 8000 aggregate; the override lets all three in.
    assert [item.id for item in rendered] == ["example.one", "example.three", "example.two"]
    assert manager.dropped_system_prompt_sections() == []


def test_aggregate_budget_floors_at_the_per_section_budget(tmp_path, monkeypatch, caplog):
    """The #95908 clamp: a total below the per-section budget cannot starve a permitted section."""
    _isolated_plugins_config(
        tmp_path, monkeypatch,
        system_prompt_section_max_chars=12_000,
        system_prompt_section_total_chars=100,
    )
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert resolve_system_prompt_section_total_chars() == 12_000
    assert "below the per-section budget" in caplog.text

    manager = PluginManager()
    _context(manager).register_system_prompt_section("example.rules", "y" * 4_000, max_chars=4_000)
    rendered = manager.render_system_prompt_sections({})
    assert [item.id for item in rendered] == ["example.rules"]
    assert manager.dropped_system_prompt_sections() == []


def test_invalid_budgets_fall_back_to_the_defaults(tmp_path, monkeypatch, caplog):
    _isolated_plugins_config(
        tmp_path, monkeypatch,
        system_prompt_section_max_chars="not-a-number",
        system_prompt_section_total_chars="nope",
        system_prompt_section_max_sections=True,
    )
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert resolve_system_prompt_section_max_chars() == 4_000
        assert resolve_system_prompt_section_total_chars() == 8_000
        assert resolve_system_prompt_section_max_sections() == 32
    assert "is not an integer" in caplog.text


def test_zero_budget_is_rejected_as_ambiguous(tmp_path, monkeypatch, caplog):
    """0 is ambiguous between "no limit" and "drop everything" — rejected, pointer to -1."""
    _isolated_plugins_config(tmp_path, monkeypatch, system_prompt_section_max_chars=0)
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert resolve_system_prompt_section_max_chars() == 4_000
    assert "ambiguous" in caplog.text
    assert "use -1 for unlimited" in caplog.text


def test_budgets_below_one_clamp_to_the_minimum(tmp_path, monkeypatch, caplog):
    _isolated_plugins_config(tmp_path, monkeypatch, system_prompt_section_max_chars=-3)
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert resolve_system_prompt_section_max_chars() == 1
        # aggregate floors at the (clamped) per-section budget
        assert resolve_system_prompt_section_total_chars() == 8_000
    assert "below the minimum" in caplog.text


def test_unlimited_sentinel_resolves_and_uncaps_render(tmp_path, monkeypatch, caplog):
    """-1 = unlimited: resolvers pass the sentinel through and the render path honours it."""
    _isolated_plugins_config(
        tmp_path, monkeypatch,
        system_prompt_section_max_chars=-1,
        system_prompt_section_total_chars=-1,
        system_prompt_section_max_sections=-1,
    )
    assert resolve_system_prompt_section_max_chars() == -1
    assert resolve_system_prompt_section_total_chars() == -1
    assert resolve_system_prompt_section_max_sections() == -1

    # The registration ceiling is the facade constant (an upstream-API contract, not config);
    # lift it the sanctioned way so an oversized section can exist at all.
    import hermes_cli.plugins as plugins_mod
    monkeypatch.setattr(plugins_mod, "MAX_SYSTEM_PROMPT_SECTION_CHARS", 60_000)

    manager = PluginManager()
    ctx = _context(manager)
    oversized = "y" * 55_000  # over the stock 4000-char default the warn compares against
    ctx.register_system_prompt_section("example.big", oversized, max_chars=60_000)
    for section_id in ("example.one", "example.two", "example.three"):
        ctx.register_system_prompt_section(section_id, "z" * 4_000, max_chars=4_000)

    rendered = manager.render_system_prompt_sections({})
    # unlimited: all four sections render, nothing is dropped, and the oversized one warns
    assert [item.id for item in rendered] == [
        "example.big", "example.one", "example.three", "example.two"]
    assert manager.dropped_system_prompt_sections() == []
    assert "unlimited charges this every request" in caplog.text
    assert "example.big" in caplog.text


def test_unlimited_per_section_leaves_the_aggregate_explicit(tmp_path, monkeypatch):
    """The #95908 floor only applies between finite values: unlimited per-section must NOT
    silently uncap the aggregate — that stays an explicit operator choice."""
    _isolated_plugins_config(
        tmp_path, monkeypatch,
        system_prompt_section_max_chars=-1,
        system_prompt_section_total_chars=8_000,
    )
    assert resolve_system_prompt_section_total_chars() == 8_000


# ── Drop visibility ────────────────────────────────────────────────────────────


def test_per_section_budget_drops_are_recorded_and_deduped(tmp_path, monkeypatch, caplog):
    """A dropped section is recorded once (plugin, section, size, cap) and reported by /plugins."""
    _isolated_plugins_config(tmp_path, monkeypatch, system_prompt_section_max_chars=10)
    manager = PluginManager()
    ctx = _context(manager)
    ctx.register_system_prompt_section("example.rules", "0123456789ABCDE", max_chars=100)

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert manager.render_system_prompt_sections({}) == []
    assert "configured per-section budget" in caplog.text

    drops = manager.dropped_system_prompt_sections()
    assert drops == [{
        "plugin": "example-plugin",
        "section": "example.rules",
        "chars": 15,
        "cap": 10,
        "budget": "section_budget",
        "registered_max_chars": 100,
    }]

    # Renders happen every session/compaction: the record must NOT grow or reset.
    manager.render_system_prompt_sections({})
    assert manager.dropped_system_prompt_sections() == drops

    # The /plugins report reads the same store off the live manager.
    monkeypatch.setattr("hermes_cli.plugins._plugin_manager", manager, raising=False)
    monkeypatch.setattr(
        "hermes_cli.plugins.get_plugin_manager", lambda: manager, raising=False)
    assert list_dropped_system_prompt_sections() == drops


def test_section_count_budget_drops_are_recorded(tmp_path, monkeypatch, caplog):
    _isolated_plugins_config(tmp_path, monkeypatch, system_prompt_section_max_sections=1)
    manager = PluginManager()
    ctx = _context(manager)
    ctx.register_system_prompt_section("example.a", "a")
    ctx.register_system_prompt_section("example.b", "b")

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        rendered = manager.render_system_prompt_sections({})
    assert [item.id for item in rendered] == ["example.a"]
    assert "section-count" in caplog.text
    assert [(d["section"], d["budget"], d["cap"]) for d in manager.dropped_system_prompt_sections()] == [
        ("example.b", "sections", 1)
    ]


def test_list_plugins_carries_each_plugins_dropped_sections(tmp_path, monkeypatch):
    _isolated_plugins_config(tmp_path, monkeypatch, system_prompt_section_max_chars=10)
    manager = PluginManager()
    _context(manager).register_system_prompt_section("example.rules", "x" * 40, max_chars=100)
    manager.render_system_prompt_sections({})

    class _Loaded:
        manifest = PluginManifest(name="example-plugin", key="example-plugin", source="user")
        enabled = True
        tools_registered: dict = {}
        hooks_registered: dict = {}
        middleware_registered: dict = {}
        commands_registered: dict = {}
        error = None

    manager._plugins["example-plugin"] = _Loaded()
    info = manager.list_plugins()
    assert [entry["name"] for entry in info] == ["example-plugin"]
    assert [d["section"] for d in info[0]["dropped_sections"]] == ["example.rules"]


def test_plugins_slash_command_warns_about_dropped_sections(monkeypatch, capsys):
    """/plugins must SAY a section was dropped — silent drops are the bug (#92774)."""
    import hermes_cli.cli_loops_mixin as loops
    from hermes_cli import plugins_cmd

    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", list)
    monkeypatch.setattr(
        "hermes_cli.plugins.list_dropped_system_prompt_sections",
        lambda: [{
            "plugin": "example-plugin", "section": "example.rules", "chars": 500,
            "cap": 400, "budget": "total_chars", "registered_max_chars": 4000,
        }],
    )

    stub = loops.CLILoopsMixin.__new__(loops.CLILoopsMixin)
    loops.CLILoopsMixin._cmd_plugins(stub, "/plugins")
    out = capsys.readouterr().out
    assert "example.rules" in out
    assert "example-plugin" in out
    assert "500>400" in out
    assert "plugins.system_prompt_section_max_chars" in out


def test_registration_validates_stable_id_position_budget_and_duplicates():
    manager = PluginManager()
    ctx = _context(manager)

    for invalid_id in ("", "UPPER.case", "has space", "line\nbreak", "x" * 129):
        with pytest.raises(ValueError):
            ctx.register_system_prompt_section(invalid_id, "content")

    with pytest.raises(ValueError):
        ctx.register_system_prompt_section("example.rules", "content", position="priority-17")
    with pytest.raises(ValueError):
        ctx.register_system_prompt_section("example.rules", "content", max_chars=0)

    ctx.register_system_prompt_section("example.rules", "content")
    with pytest.raises(ValueError, match="already registered"):
        _context(manager, "other-plugin").register_system_prompt_section(
            "example.rules", "other content"
        )


def test_render_is_deterministic_bounded_and_session_info_is_read_only(caplog):
    manager = PluginManager()
    ctx = _context(manager)
    observed = []

    def render_b(info):
        observed.append(info)
        with pytest.raises(TypeError):
            info["session_id"] = "changed"
        return "B"

    ctx.register_system_prompt_section("example.z", render_b, max_chars=4)
    ctx.register_system_prompt_section("example.a", "A", max_chars=4)
    ctx.register_system_prompt_section("example.too-large", "12345", max_chars=4)

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        rendered = manager.render_system_prompt_sections({"session_id": "session-1"})

    assert [(item.id, item.content) for item in rendered] == [
        ("example.a", "A"),
        ("example.z", "B"),
    ]
    assert isinstance(observed[0], MappingProxyType)
    assert observed[0]["session_id"] == "session-1"
    assert "exceeded max_chars" in caplog.text


def test_render_fails_open_for_callback_failure_wrong_type_and_aggregate_budget(caplog):
    manager = PluginManager()
    ctx = _context(manager)

    def boom(_info):
        raise RuntimeError("plugin exploded")

    ctx.register_system_prompt_section("example.boom", boom)
    ctx.register_system_prompt_section("example.wrong", lambda _info: {"not": "text"})
    chunk = (MAX_SYSTEM_PROMPT_SECTIONS_TOTAL_CHARS // 2) - 200
    ctx.register_system_prompt_section("example.first", "a" * chunk, max_chars=chunk)
    ctx.register_system_prompt_section("example.second", "b" * chunk, max_chars=chunk)
    ctx.register_system_prompt_section("example.zzlast", "c" * 500, max_chars=500)

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        rendered = manager.render_system_prompt_sections({})

    assert [item.id for item in rendered] == ["example.first", "example.second"]
    assert "plugin exploded" in caplog.text
    assert "returned dict, not str" in caplog.text
    assert "aggregate" in caplog.text
