"""Calibration anchors: boxes around places a crop is known to grow, scored to check the model.

Each crop profile lists its anchors. An origin centre or production region that
scores below its role's floor raises an alert in the report; it does not stop
the run (docs/ARCHITECTURE.md, "Calibration Anchor Monitoring").
"""
