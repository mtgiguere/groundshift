"""Satellite imagery for describe, read from GeoTIFFs the ingest scripts build.

Sentinel-2 NDVI gives the divergence from the climate score; Landsat gives the
NDVI trend. Neither changes the score. Prescribe's zone confidence counts the
Landsat trend in each zone's cells; the divergence is mapped, not counted
(core/opportunity/zone_confidence.py says why).
"""
