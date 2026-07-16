"""Anchors pytest's rootdir on the repo root so `data`/`pipeline`/`model`/
`service` resolve during test collection regardless of how pytest is
invoked (bare `pytest <file>` vs `python -m pytest`) — without this, tests/
having no `__init__.py` makes pytest's default import mode insert only
`tests/` itself into sys.path, not the repo root.
"""
