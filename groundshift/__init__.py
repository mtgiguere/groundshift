"""Groundshift: how well a place's climate suits a crop, now and under climate change.

A crop is scored 0 to 1 against its profile (crop_profiles/*.yaml), whose every
threshold cites a source, following FAO's GAEZ v4 and FAO-56 where it can, and
every output names the data and models it used. The pipeline runs in three
phases (core/phases): describe, predict and prescribe. Entry points: the
`groundshift` command (cli.py) and the HTTP API (api/).
"""
