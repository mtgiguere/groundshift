"""The engine behind the CLI and the API.

The climate envelope (envelope/) scores a crop's climate; plugins, when any are
registered, modify that score (scorer.py, aggregator.py); the three phases
(phases/) run them. Around the scores: calibration anchors (calibration/), the
GAEZ v5 comparison (reference/), satellite imagery checks (imagery/),
prescribe's zones and alternative crops (opportunity/) and context (context/).
"""
