# IEEE article

The organized source in this directory contains the English manuscript, bibliography, and public aggregate figures and tables. Run `latexmk -pdf main.tex` or `tectonic main.tex` here to compile the repository edition. The numerical inputs are in [tables](tables/). `python scripts/build_submission_results.py`, run from the repository root, rebuilds tables and figures from those verified records.

The illustrated academic version is in the local private `AquaVision-Submission/02_IEEE_Overleaf/` directory. It includes `Sources/`, `AquaVision_Smart_IEEE_FINAL_ACADEMIC.zip`, and its corresponding PDF. The ZIP has `main.tex` at its root. On Overleaf, choose **New Project → Upload Project**, select the ZIP and compile `main.tex` using pdfLaTeX. The included dataset pixels are subject to the source terms described in the [data handover guide](../docs/data_submission/README.md).

The old quantitative-only export remains available in the local archive `AquaVision-Archives/2026-12-15/Remise/Article_sans_pixels/`. The submission contains the illustrated edition.
