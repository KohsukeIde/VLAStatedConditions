import importlib.metadata
import importlib.util
import os
import sys
import threading
from pathlib import Path

import pytest


# Repo-relative sys.path setup. This repo splits the state-study and
# adaptation code across several directories, so every one of them that a
# test imports from needs to be on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_DIRS = (
    REPO_ROOT / "experiments" / "states" / "analysis",
    REPO_ROOT / "experiments" / "states" / "scratch",
    REPO_ROOT / "experiments" / "states" / "export",
    REPO_ROOT / "experiments" / "states",
    REPO_ROOT / "experiments" / "adaptation" / "analysis",
    REPO_ROOT / "experiments" / "adaptation" / "normalization",
    REPO_ROOT / "experiments" / "adaptation" / "train",
)
for _dir in MODULE_DIRS:
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))


def pytest_addoption(parser):
    parser.addini("timeout_plugin_pin", "pytest-timeout package the suite was developed with", default="")
    # A clean environment may not have pytest-timeout. Register its one option so
    # collection stays portable; the fallback below uses the same thread deadline.
    if importlib.util.find_spec("pytest_timeout") is None:
        parser.addini("timeout_method", "timeout implementation", default="thread")


def pytest_configure(config):
    try:
        importlib.metadata.version("pytest-timeout")
        installed = True
    except importlib.metadata.PackageNotFoundError:
        installed = False
    config._confirmatory_timeout_fallback = not installed


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """Fail the process on deadline when pytest-timeout is unavailable.

    pytest-timeout's thread method is authoritative when installed. The local
    fallback exists only for environments without it: a daemon timer exits
    nonzero, so a hung test can neither continue nor pass silently.
    """

    if not getattr(item.config, "_confirmatory_timeout_fallback", False):
        yield
        return
    marker = item.get_closest_marker("timeout")
    if marker is None or not marker.args:
        yield
        return
    seconds = float(marker.args[0])

    def expire() -> None:
        sys.stderr.write(
            f"\nTEST TIMEOUT after {seconds:g}s: {item.nodeid}\n"
        )
        sys.stderr.flush()
        os._exit(124)

    timer = threading.Timer(seconds, expire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
