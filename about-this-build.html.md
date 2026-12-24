# About this build

This documentation was built on **2026-12-24 05:19 UTC** from commit 5c5dd9c on branch master, for **peruse 0.0.14** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.14) is behind the latest release on PyPI (0.0.15): `pip install peruse` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 5c5dd9c5b5745dfde9a3047a0470a79357b7cdd3 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/peruse         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/peruse                                                                 |
| Run          | 51516243466                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 5c5dd9c5b5745dfde9a3047a0470a79357b7cdd3 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #006d62                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.15, newer than the documented version (0.0.14).

## Reproduce

```bash
git clone https://github.com/i2mint/peruse && cd peruse
git checkout 5c5dd9c5b5745dfde9a3047a0470a79357b7cdd3
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
