"""Auto-register plugins when their data files are present in plugin_data_dir.

No plugin ships today. The frost, drought, heat, phenology, coffee leaf rust,
groundwater and cooperative access plugins were retired in December 2026
(docs/PLUGIN.md, "Retired plugins"), and land tenure is prescribe context
(groundshift/core/context), not a plugin. Data files they left behind register
nothing. A new plugin adds its file pattern here.
"""

from pathlib import Path

from groundshift.plugins.registry import PluginRegistry


def build_plugin_registry(plugin_data_dir: Path) -> PluginRegistry:
    """A registry of every plugin whose data files are in plugin_data_dir: empty today,
    as no plugin ships."""
    return PluginRegistry()
