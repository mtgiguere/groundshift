"""The climate envelope: how well a place's climate suits a crop, 0 to 1.

Sources supply climate variables (WorldClim normals and historical periods,
its CMIP6 projections, ERA5, an organisation's own data); crop profiles
(crop_profiles/*.yaml) set the limits; compute_envelope (climate_envelope.py)
scores one against the other, following FAO's GAEZ v4 and FAO-56 where it can.
"""
