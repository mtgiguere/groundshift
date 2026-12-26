"""Landsat's sensors compared on the download's kept scenes
(scripts/check_landsat_sensors.py; the pairing and fit are tested with
core/imagery/landsat_sensors.py)."""

import numpy as np

from scripts.check_landsat_sensors import check


def _write_year(directory, region, year, records):
    """A kept year, as download_landsat.py writes it, from (cell, ndvi, platform,
    month) records, one scene per record; red is 0.1 and nir makes the NDVI."""
    ndvi = np.array([r[1] for r in records], dtype=float)
    red = np.full(ndvi.size, 0.1, dtype=np.float32)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / f"landsat_scenes_{region}_{year}.npz",
        cells=np.array([r[0] for r in records], dtype=np.int32),
        red=red,
        nir=(red * (1 + ndvi) / (1 - ndvi)).astype(np.float32),
        scene=np.arange(ndvi.size, dtype=np.int32),
        scene_ids=np.array(
            [f"LX0{n % 10}_L2SP_168055_{year}{r[3]:02d}15_x_02_T1" for n, r in enumerate(records)]
        ),
        platforms=np.array([r[2] for r in records]),
        set_aside=np.array([], dtype=str),
    )


def test_each_overlap_year_and_the_fit_are_reported_beside_roy_et_al(tmp_path, capsys):
    records = []
    for cell, base in enumerate((0.2, 0.3, 0.4, 0.5)):
        records += [(cell, base, "landsat-7", 3)] * 2 + [(cell, base + 0.03, "landsat-8", 3)] * 2
    _write_year(tmp_path / "years", "box", 2015, records)
    check("box", tmp_path, min_scenes=2)
    out = capsys.readouterr().out
    assert "2015:     4 cell-months, OLI - ETM+ mean +0.0300" in out
    assert "OLI = +0.0300 + 1.0000 ETM+" in out
    assert "Roy 2016 least squares" in out
    assert "no year where both saw a cell often enough" in out  # TM and ETM+


def test_a_region_without_kept_scenes_says_how_to_get_them(tmp_path):
    import pytest

    with pytest.raises(SystemExit, match="download_landsat.py --region box"):
        check("box", tmp_path, min_scenes=2)
