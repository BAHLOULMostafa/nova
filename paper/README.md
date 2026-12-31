# The article

`nova.pdf`: *Nova: a small language for safe, fast array calculations on CPUs and GPUs*, by Mostafa BAHLOUL and Abdelilah ADIBA, with every result of the benchmarks in this repository.

## How it was made
The article was written by Claude, an AI model made by Anthropic: its text, its LaTeX, its tables and figures (`figures.py`),
and the benchmarks and code it reports. Mostafa BAHLOUL directed the work, chose what to study and checked the results,
and is responsible for the content. The article itself says this in its acknowledgements.

## What is here
| Path | What it is |
|---|---|
| `nova.pdf` | The article |
| `nova.tex`, `text/` | Its LaTeX source |
| `results/` | The raw output of every benchmark run it reports |
| `tables/`, `figures/` | Made from `results/` by `figures.py` |
| `figures.py` | Makes the tables and figures: `.venv-compare/small/bin/python paper/figures.py` |

To rebuild the PDF: run `figures.py`, then `tectonic -X compile nova.tex` in this folder (any LaTeX system also works).

## License
The article, its LaTeX source, its tables and figures, and the results in `results/` are under the
**Creative Commons Attribution 4.0 International license** (CC BY 4.0, see `LICENSE` in this folder):
you may share and adapt them, also commercially, if you give credit to the authors, link to the license and say what you changed.
`figures.py` is code, and like the rest of Nova it is under the Apache License 2.0 (`LICENSE` at the top of the repository).

To cite the software and the article, use the DOI [10.5281/zenodo.25811524](https://doi.org/10.5281/zenodo.25811524) or `CITATION.cff` at the top of the repository.
