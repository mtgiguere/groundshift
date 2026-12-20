"""Auto-register plugins when their data files are present in plugin_data_dir.

The frost, drought, heat, phenology, coffee leaf rust and groundwater plugins
were retired in December 2026 (docs/PLUGIN.md, "Retired plugins"); data files
they left behind register nothing.
"""

from pathlib import Path

from groundshift.plugins.cooperative_infra import CooperativeInfraPlugin
from groundshift.plugins.land_tenure import LandTenurePlugin
from groundshift.plugins.registry import PluginRegistry


def build_plugin_registry(plugin_data_dir: Path) -> PluginRegistry:
    """Return a PluginRegistry populated with any plugin whose data files exist."""
    registry = PluginRegistry()

    if any(plugin_data_dir.glob("cooperative_infra_access*.nc")):
        registry.register(CooperativeInfraPlugin(plugin_data_dir))

    if any(plugin_data_dir.glob("land_tenure_security*.nc")):
        registry.register(LandTenurePlugin(plugin_data_dir))

    return registry
