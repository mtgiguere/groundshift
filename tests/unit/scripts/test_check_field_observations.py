"""check_field_observations: a contributor checks a file before sending it."""

import pytest
import yaml

from scripts.check_field_observations import main


def _record(record_id, seen, **more):
    return {
        "id": record_id,
        "area": {"bbox": [38.1, 5.9, 38.4, 6.2]},
        "years": [2015, 2023],
        "seen": seen,
        "how_known": "field_visit",
        "recorded": "2026-12-01",
        "source": "A report",
        **more,
    }


def _write(path, records, licence="CC-BY-4.0"):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"contributor": "A Union", "licence": licence, "observations": records}
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")


def test_it_says_what_each_file_holds(tmp_path, capsys):
    _write(
        tmp_path / "ethiopia" / "a-union.yaml",
        [_record("one", "greening"), _record("two", "greening"), _record("three", "browning")],
    )
    _write(
        tmp_path / "local" / "ethiopia" / "b.yaml",
        [_record("x", "crop_declining", crop="tea")],
        "own",
    )
    main(["--folder", str(tmp_path)])
    assert capsys.readouterr().out.splitlines() == [
        "4 records in 2 files, 1 of them local (never committed):",
        "  ethiopia  a-union.yaml  A Union  CC-BY-4.0  3 records: greening 2, browning 1",
        "  ethiopia  b.yaml  A Union  own  local  1 record: crop_declining 1",
    ]


def test_one_record_is_one_record(tmp_path, capsys):
    _write(tmp_path / "ethiopia" / "a.yaml", [_record("one", "greening")])
    main(["--folder", str(tmp_path)])
    assert capsys.readouterr().out.splitlines()[0] == "1 record in 1 file:"


def test_with_no_files_it_says_how_to_add_one(tmp_path, capsys):
    main(["--folder", str(tmp_path)])
    assert "TEMPLATE.yaml" in capsys.readouterr().out


def test_a_refused_file_stops_it_saying_why(tmp_path):
    _write(tmp_path / "ethiopia" / "a.yaml", [_record("one", "worse")])
    with pytest.raises(SystemExit, match=r"^Refused: .*a\.yaml: record one: seen: worse"):
        main(["--folder", str(tmp_path)])
