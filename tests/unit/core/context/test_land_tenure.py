"""Land tenure as context beside prescribe's recommendations: cited, never scored."""

import json

import pytest

from groundshift.core.context.land_tenure import LandTenureContext
from groundshift.regions.resolver import Country

_DATA = {
    "source": "Prindex round two (2023-2024)",
    "url": "https://www.prindex.net/documents/763/20240910_public_R2_Round_2_csv.zip",
    "license": "CC BY-NC 4.0",
    "countries": {
        "ETH": {"insecure": 0.208, "adults": 914},
        "COL": {"insecure": 0.249, "adults": 953},
    },
}


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "prindex_2024_national.json").write_text(json.dumps(_DATA), encoding="utf-8")
    return tmp_path


def test_the_heading_says_what_is_measured_and_cites_it(data_dir):
    block = LandTenureContext(data_dir).block([Country("ETH", "Ethiopia")])
    assert block.heading == (
        "land tenure: adults who think it likely they could lose the right to use their "
        "home or other property against their will in the next five years (Prindex round "
        "two (2023-2024), CC BY-NC 4.0; national, not farmland only)"
    )


def test_a_country_gets_its_share_and_how_many_were_asked(data_dir):
    block = LandTenureContext(data_dir).block([Country("ETH", "Ethiopia")])
    assert block.lines == ["Ethiopia: 21% (914 adults surveyed)"]


def test_lines_follow_the_countries_given(data_dir):
    block = LandTenureContext(data_dir).block(
        [Country("COL", "Colombia"), Country("ETH", "Ethiopia")]
    )
    assert block.lines == [
        "Colombia: 25% (953 adults surveyed)",
        "Ethiopia: 21% (914 adults surveyed)",
    ]


def test_a_country_prindex_did_not_survey_says_so(data_dir):
    block = LandTenureContext(data_dir).block([Country("BLZ", "Belize")])
    assert block.lines == ["Belize: not surveyed"]


def test_missing_data_names_the_command_that_makes_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_land_tenure.py"):
        LandTenureContext(tmp_path).block([Country("ETH", "Ethiopia")])
