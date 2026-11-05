import pytest

from backend.core.models import Horizon
from backend.storage.db import init_db
from backend.strategies import registry as reg
from backend.strategies.base import Strategy


class _Demo(Strategy):
    strategy_id = "demo_strategy"
    horizon = Horizon.INTRADAY
    default_params = {"lookback": 20}

    def generate_signals(self, ctx):
        return []


@pytest.fixture
def configs_dir(tmp_path):
    return tmp_path / "configs"


@pytest.fixture
def vault_root(tmp_path):
    return tmp_path / "strategy_vault"


def test_load_params_missing_file_returns_empty(configs_dir):
    assert reg.load_params("nope", "v1", configs_dir) == {}


def test_save_and_load_params_round_trip(configs_dir):
    reg.save_params("demo_strategy", "v1", {"lookback": 20, "atr_mult": 1.5}, configs_dir)
    assert reg.load_params("demo_strategy", "v1", configs_dir) == {"lookback": 20, "atr_mult": 1.5}


def test_save_params_adds_new_version_without_touching_existing(configs_dir):
    reg.save_params("demo_strategy", "v1", {"lookback": 20}, configs_dir)
    reg.save_params("demo_strategy", "v2", {"lookback": 30}, configs_dir)
    assert reg.load_params("demo_strategy", "v1", configs_dir) == {"lookback": 20}
    assert reg.load_params("demo_strategy", "v2", configs_dir) == {"lookback": 30}
    assert reg.list_versions("demo_strategy", configs_dir) == ["v1", "v2"]


def test_build_strategy_merges_config_and_overrides(configs_dir):
    reg.save_params("demo_strategy", "v1", {"lookback": 20, "atr_mult": 1.5}, configs_dir)
    strat = reg.build_strategy(_Demo, "v1", configs_dir, overrides={"atr_mult": 2.0})
    assert strat.params == {"lookback": 20, "atr_mult": 2.0}
    assert strat.version == "v1"


def test_snapshot_is_immutable(vault_root):
    strat = _Demo(params={"lookback": 20}, version="v1")
    out_dir = reg.snapshot(strat, vault_root, status="RESEARCH", notes="first cut")
    assert (out_dir / "params.yaml").exists() and (out_dir / "meta.json").exists()
    with pytest.raises(FileExistsError):
        reg.snapshot(strat, vault_root)


def test_load_snapshot_round_trip(vault_root):
    strat = _Demo(params={"lookback": 20}, version="v1")
    reg.snapshot(strat, vault_root, status="PAPER", notes="promoted after backtest", parent_version=None)
    meta = reg.load_snapshot(vault_root, "demo_strategy", "v1")
    assert meta["status"] == "PAPER" and meta["params"] == {"lookback": 20}
    assert meta["code_hash"] == strat.config_hash()


def test_list_snapshots(vault_root):
    reg.snapshot(_Demo(params={}, version="v1"), vault_root)
    reg.snapshot(_Demo(params={"a": 1}, version="v2"), vault_root)
    assert reg.list_snapshots(vault_root, "demo_strategy") == ["v1", "v2"]
    assert reg.list_snapshots(vault_root, "nonexistent") == []


def test_register_version_and_get_status(tmp_path):
    conn = init_db(tmp_path / "algo.db")
    strat = _Demo(params={"lookback": 20}, version="v1")
    reg.register_version(conn, strat, status="RESEARCH")
    assert reg.get_status(conn, "demo_strategy", "v1") == "RESEARCH"
    reg.register_version(conn, strat, status="PAPER")   # promotion - same row updates in place
    assert reg.get_status(conn, "demo_strategy", "v1") == "PAPER"
    assert reg.get_status(conn, "demo_strategy", "v2") is None
