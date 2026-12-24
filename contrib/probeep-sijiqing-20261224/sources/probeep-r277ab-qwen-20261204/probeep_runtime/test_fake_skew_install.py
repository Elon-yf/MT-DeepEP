"""The controlled-skew injection must install or abort, never silently skip.

`sglang_fake_skew` held the whole mechanism but nothing called `install()`, so a
cell that asked for skew 100 routed normally and measured a uniform workload
under a hotspot label (2026-11-10).
"""

from __future__ import annotations

import inspect
import sys
import types

import pytest

import probeep_runtime.sglang_prefill as prefill


class Recorder:
    def __init__(self):
        self.installed = 0

    def install(self):
        self.installed += 1

    def current_skew(self):
        return 100


def test_without_the_switch_nothing_is_installed(monkeypatch):
    monkeypatch.delenv("PROBEEP_FAKE_SKEW", raising=False)
    assert prefill._install_fake_skew() is None


def test_the_switch_installs_and_reports(monkeypatch, capsys):
    recorder = Recorder()
    monkeypatch.setenv("PROBEEP_FAKE_SKEW", "100")
    monkeypatch.setitem(sys.modules, "sglang_fake_skew",
                        types.SimpleNamespace(
                            install=recorder.install,
                            current_skew=recorder.current_skew))
    assert prefill._install_fake_skew() is not None
    assert recorder.installed == 1
    assert "SGLANG_FAKE_SKEW_INSTALL" in capsys.readouterr().out


def test_a_broken_injection_aborts_instead_of_measuring_the_wrong_workload(
        monkeypatch):
    monkeypatch.setenv("PROBEEP_FAKE_SKEW", "100")

    def explode():
        raise AttributeError("topk_ids_logical_to_physical moved")

    monkeypatch.setitem(sys.modules, "sglang_fake_skew",
                        types.SimpleNamespace(install=explode))
    with pytest.raises(RuntimeError) as raised:
        prefill._install_fake_skew()
    assert "did not install" in str(raised.value)


def test_the_startup_patch_installs_the_injection_before_anything_else():
    """The model stack is unavailable without sglang, so check the ordering."""
    source = inspect.getsource(prefill.install)
    injection = source.index("_install_fake_skew()")
    assert injection < source.index("_install_deepep_auto_qps_override()")
    assert injection < source.index("importlib.import_module")
