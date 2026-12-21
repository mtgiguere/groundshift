from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.layer_data import LayerData
from groundshift.models.plugin_metadata import PluginMetadata
from groundshift.models.suitability_modifier import SuitabilityModifier
from groundshift.models.time_range import TimeRange
from groundshift.plugins.base import GroundshiftPlugin


def _scalar_da(value: float) -> xr.DataArray:
    return xr.DataArray(np.array([[value]]))


@pytest.fixture
def make_plugin():
    def _factory(
        plugin_id: str = "test_plugin",
        factor: float = 1.0,
        probability: float = 1.0,
        confidence: float = 1.0,
        threat_tier: str = "stress",
        phases: tuple[str, ...] = ("describe",),
    ) -> GroundshiftPlugin:
        meta = PluginMetadata(
            plugin_id=plugin_id,
            name=plugin_id,
            version="0.1.0",
            description="",
            author="Test",
            compatible_crops=["*"],
            data_sources=[],
            requires_network=False,
            phase_applicability=list(phases),
            threat_tier=threat_tier,
        )

        class _Plugin(GroundshiftPlugin):
            @property
            def metadata(self) -> PluginMetadata:
                return meta

            def validate_config(self, crop_profile: dict) -> bool:
                return True

            def fetch_data(self, region: BoundingBox, time_range: TimeRange) -> LayerData:
                return LayerData(
                    plugin_id=self.metadata.plugin_id,
                    region=region,
                    time_range=time_range,
                    data=_scalar_da(0.0),
                    metadata={},
                    provenance=f"{plugin_id} test layer",
                )

            def score(self, layer_data: LayerData, crop_profile: dict) -> SuitabilityModifier:
                return SuitabilityModifier(
                    plugin_id=self.metadata.plugin_id,
                    region=layer_data.region,
                    factor_value=_scalar_da(factor),
                    probability=_scalar_da(probability),
                    confidence=_scalar_da(confidence),
                    metadata={
                        "threat_tier": meta.threat_tier,
                        "custom_weight": meta.custom_weight,
                    },
                )

            def describe(self, score: SuitabilityModifier) -> str:
                return f"factor={factor}"

        return _Plugin()

    return _factory


@pytest.fixture(scope="session", autouse=True)
def _gaez_tables_lose_nothing(tmp_path_factory):
    """GAEZ v4's agro-climatic constraint tables are downloaded at setup, never in
    CI: unit tests read made-up ones that lose nothing (tests/unit/gaez_tables.py)."""
    from groundshift.core.envelope import agro_climatic
    from tests.unit.gaez_tables import profile_crop_cycles, write_tables

    directory = write_tables(tmp_path_factory.mktemp("gaez"), profile_crop_cycles())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(agro_climatic, "DATA_DIR", directory)
        yield directory


@pytest.fixture(autouse=True)
def _data_files_are_closed(tmp_path_factory):
    """Every reader closes the files it opens.

    A file left open is closed at interpreter shutdown, and on Windows that
    printed a blank "Error in sys.excepthook" pair for each one at the end of
    every CLI run. Readers load what they need and close the file; this checks
    it after every test for files under pytest's temporary directory.
    """
    yield
    from xarray.backends.file_manager import FILE_CACHE

    base = Path(tmp_path_factory.getbasetemp()).name
    left = [key for key in list(FILE_CACHE.keys()) if base in str(key)]
    FILE_CACHE.clear()
    assert not left, f"data files left open: {left}"
