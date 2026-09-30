# Configs

One YAML per experiment. `src/` never hardcodes a path or parameter; every value
arrives through a config. Every run records its config hash (see `src/config.py`).

`_base_shanghaitech.yaml` holds the values shared across steps. Step configs are
written as full standalone files (no include mechanism) so that a config hash
always covers everything a run used.
