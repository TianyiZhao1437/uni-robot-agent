"""Environment integration registration and session contracts."""

from __future__ import annotations

import importlib
from typing import Any

from uni_robot_agent.integrations.base import (
    EpisodeOutcome,
    IntegrationContext,
    IntegrationSession,
)

_INTEGRATION_REGISTRY: dict[str, Any] = {}
INTEGRATION_ENTRY_POINT_GROUP = "uni_robot_agent.integrations"


class _EntryPointIntegration:
    """A third-party integration loaded from an installed distribution's entry point."""

    def __init__(self, load: Any):
        self._load = load

    def get_integration_spec(self) -> Any:
        module = self._load()
        get_spec = getattr(module, "get_integration_spec", module)
        return get_spec()


def _entry_point(name: str) -> Any:
    from importlib.metadata import entry_points

    for point in entry_points(group=INTEGRATION_ENTRY_POINT_GROUP):
        if point.name == name:
            return _EntryPointIntegration(point.load)
    return None


def load_integration(name: str) -> Any:
    """Load an integration lazily and validate its session entry point."""
    if name not in _INTEGRATION_REGISTRY:
        # Integrations expose their session factories through one namespace; a distribution may
        # also register one under the ``uni_robot_agent.integrations`` entry point group.
        module_name = f"uni_robot_agent.integrations.{name}"
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            module = _entry_point(name)
            if module is None:
                raise ValueError(f"Integration {name!r} is not available in this installation") from error
        if not callable(getattr(module, "get_integration_spec", None)):
            raise ValueError(f"Integration {name!r} is not available in this installation")
        spec = module.get_integration_spec()
        if not callable(getattr(spec, "create_session", None)):
            raise AttributeError(f"Integration {name!r} does not provide create_session")
        _INTEGRATION_REGISTRY[name] = module
    return _INTEGRATION_REGISTRY[name]


__all__ = [
    "EpisodeOutcome", "IntegrationContext", "IntegrationSession",
    "load_integration",
]
