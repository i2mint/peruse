# About this build

This documentation was built on **2026-12-24 02:01 UTC** from commit 4d045d8 on branch master, for **peruse 0.0.13** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.13) is behind the latest release on PyPI (0.0.14): `pip install peruse` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 4d045d872b387ea67f3c354c0713fea604c98783 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/peruse         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/peruse                                                                 |
| Run          | 51487285727                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 4d045d872b387ea67f3c354c0713fea604c98783 (in the history of the built commit) |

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

Latest release: 0.0.14, newer than the documented version (0.0.13).

## Reproduce

```bash
git clone https://github.com/i2mint/peruse && cd peruse
git checkout 4d045d872b387ea67f3c354c0713fea604c98783
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
