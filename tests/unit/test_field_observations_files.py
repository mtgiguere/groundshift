"""The repository's own field observations: every committed file passes the
format's checks, its licence lets it be shared, and the template a contributor
copies offers exactly the format's fields."""

from pathlib import Path

import yaml

from groundshift.core.observations.field_observations import (
    CAUSES,
    FILE_FIELDS,
    HOW_KNOWN,
    OBSERVATION_FIELDS,
    REQUIRED_FIELDS,
    SEEN,
    load_observations,
)

_FOLDER = Path(__file__).parents[2] / "field_observations"


def test_every_committed_observation_passes_the_checks():
    committed = [o for o in load_observations(_FOLDER) if not o.local]
    assert all(o.source for o in committed)  # load_observations raised on any other


def test_the_template_offers_the_formats_fields():
    template = yaml.safe_load((_FOLDER / "TEMPLATE.yaml").read_text(encoding="utf-8"))
    assert set(template) == set(FILE_FIELDS)
    (entry,) = template["observations"]
    assert set(REQUIRED_FIELDS) <= set(entry) <= set(OBSERVATION_FIELDS)


def test_the_template_passes_the_checks_as_it_stands(tmp_path):
    (tmp_path / "ethiopia").mkdir()
    (tmp_path / "ethiopia" / "copy.yaml").write_text(
        (_FOLDER / "TEMPLATE.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert len(load_observations(tmp_path)) == 1


def test_the_template_lists_every_choice():
    text = (_FOLDER / "TEMPLATE.yaml").read_text(encoding="utf-8")
    assert [v for v in (*SEEN, *CAUSES, *HOW_KNOWN) if v not in text] == []
