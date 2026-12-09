"""Scenario configuration and loading.

A scenario is a module (shipped under app/chaos/scenarios/, or any .py file)
that defines:

    CONFIG = ScenarioConfig(...)          # process topology, limits, pass bars
    async def run(h: Harness) -> None     # drives the system
    INVARIANTS = [...]                    # optional extra checks, RunData -> InvariantResult
    SKIP = {"drain_time", ...}            # optional built-in checks to skip
"""
from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

if TYPE_CHECKING:
    from .harness import Harness
    from .invariants import InvariantResult
    from .rundata import RunData

SCENARIOS_PACKAGE = "app.chaos.scenarios"
SCENARIOS_DIR = Path(__file__).resolve().parent / "scenarios"


@dataclass
class ScenarioConfig:
    workers: int = 1
    slots: int = 4
    lease_seconds: float = 60.0
    reaper_interval: float = 10.0
    max_attempts: int = 3
    # Applied to the fake LLM, and to the in-process gateway unless gateway_tpm_limit is set.
    tpm_limit: int = 2_000_000
    gateway_tpm_limit: Optional[int] = None
    pending_requeue_seconds: float = 600.0
    broker_visibility_timeout: int = 3600
    # Body for the fake's POST /_admin/profile (minus tpm_limit, which comes from above).
    fake_profile: dict[str, Any] = field(default_factory=dict)
    max_drain_seconds: Optional[float] = None
    max_429_ratio: float = 0.02
    timeout: float = 300.0
    expect_all_done: bool = True

    def worker_env(self) -> dict[str, str]:
        """Settings passed to every child process as environment variables."""
        return {
            "LEASE_SECONDS": str(self.lease_seconds),
            "REAPER_INTERVAL": str(self.reaper_interval),
            "MAX_ATTEMPTS": str(self.max_attempts),
            "LLM_TPM_LIMIT": str(self.gateway_tpm_limit or self.tpm_limit),
            "PENDING_REQUEUE_SECONDS": str(self.pending_requeue_seconds),
            "BROKER_VISIBILITY_TIMEOUT": str(self.broker_visibility_timeout),
            "WORKER_SLOTS": str(self.slots),
        }

    def profile_body(self) -> dict[str, Any]:
        return {"tpm_limit": self.tpm_limit, **self.fake_profile}


@dataclass
class Scenario:
    name: str
    config: ScenarioConfig
    run: Callable[["Harness"], Awaitable[None]]
    invariants: list[Callable[["RunData"], "InvariantResult"]] = field(default_factory=list)
    skip: set[str] = field(default_factory=set)
    doc: str = ""


def shipped_scenarios() -> list[str]:
    return sorted(p.stem for p in SCENARIOS_DIR.glob("*.py") if not p.stem.startswith("_"))


def _import(spec: str) -> ModuleType:
    path = Path(spec)
    if spec.endswith(".py") or path.is_file():
        if not path.is_file():
            raise SystemExit(f"Scenario file not found: {spec}")
        module_spec = importlib.util.spec_from_file_location(f"chaos_scenario_{path.stem}", path)
        if module_spec is None or module_spec.loader is None:
            raise SystemExit(f"Cannot load scenario from {spec}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module
    if spec not in shipped_scenarios():
        raise SystemExit(f"Unknown scenario {spec!r}; shipped: {', '.join(shipped_scenarios())}")
    return importlib.import_module(f"{SCENARIOS_PACKAGE}.{spec}")


def load_scenario(spec: str) -> Scenario:
    """Load a shipped scenario by name, or any scenario module by .py path."""
    module = _import(spec)
    config = getattr(module, "CONFIG", None)
    run = getattr(module, "run", None)
    if not isinstance(config, ScenarioConfig) or run is None:
        raise SystemExit(f"Scenario {spec!r} must define CONFIG = ScenarioConfig(...) and async def run(h)")
    return Scenario(
        name=Path(spec).stem,
        config=config,
        run=run,
        invariants=list(getattr(module, "INVARIANTS", [])),
        skip=set(getattr(module, "SKIP", set())),
        doc=(module.__doc__ or "").strip(),
    )
