# CRU TS 4.10 climate fixture

Small clips of CRU TS 4.10 (Climatic Research Unit, University of East
Anglia): the 1981-2000 mean of each calendar month of minimum and maximum
temperature (°C), precipitation (mm/month), vapour pressure (kPa; CRU's hPa
divided by 10) and potential evapotranspiration (mm/day; CRU's Penman-Monteith,
Harris et al. 2020), 0.5° grid, around the places
listed in `scripts/fixtures/build_cruts_fixture.py`. Used by offline tests that
run the engine on real climate (`tests/unit/science/`).

**Source:** Harris, I., Osborn, T.J., Jones, P. & Lister, D. (2020) Version 4 of
the CRU TS monthly high-resolution gridded multivariate climate dataset.
Scientific Data 7, 109. https://doi.org/10.1038/s41597-020-0453-3. Data:
https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/

**Licence:** the CRU TS datasets are made available under the Open Database
License (http://opendatacommons.org/licenses/odbl/1.0/); rights in their
individual contents under the Database Contents License
(http://opendatacommons.org/licenses/dbcl/1.0/). These clips are a derived
database and are released under the same licences, with attribution to the
Climatic Research Unit, University of East Anglia. This licence covers the
files in this folder only, not Groundshift's code.

Rebuild: `python scripts/fixtures/build_cruts_fixture.py CRU_DIR tests/fixtures/cruts`
