# ETOPO1 elevation fixture

Altitude (m) of each 0.5° cell of the CRU TS climate fixture
(`tests/fixtures/cruts/`), for offline tests that place cells in GAEZ's thermal
climates (`tests/unit/science/`): the mean of ETOPO1's 1′ nodes in the cell, from
its lower edge up to but not including its upper edge, land only (nodes at or
above sea level).

**Source:** Amante, C. & Eakins, B.W. (2009) ETOPO1 1 Arc-Minute Global Relief
Model: Procedures, Data Sources and Analysis. NOAA Technical Memorandum NESDIS
NGDC-24, doi:10.7289/V5C8276M. Ice Surface version, read from NOAA's ERDDAP
server (dataset etopo180).

**Licence:** "The data may be used and redistributed for free but is not
intended for legal use, since it may contain inaccuracies." (the dataset's
licence statement). This covers the files in this folder only, not
Groundshift's code.

Rebuild: `python scripts/fixtures/build_etopo_fixture.py DOWNLOAD_DIR
tests/fixtures/cruts tests/fixtures/etopo`
