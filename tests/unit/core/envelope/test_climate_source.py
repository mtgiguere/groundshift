import pytest

from groundshift.core.envelope.climate_source import ClimateDataSource


def test_a_source_that_does_not_name_its_data_cannot_be_used():
    # Provenance is part of the contract: every output must say which data
    # drove it, so a source without provenance() is incomplete.
    class Unnamed(ClimateDataSource):
        def fetch(self, variable, region, time_range):
            raise NotImplementedError

    with pytest.raises(TypeError, match="provenance"):
        Unnamed()
