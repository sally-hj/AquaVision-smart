# IEEE report

The default academic submission archive is AquaVision_Smart_IEEE_Overleaf.zip. It contains main.tex at the ZIP root, the English sections, the generated LaTeX tables, the bibliography and all referenced numerical or schematic figures. In Overleaf, select New Project, Upload Project, choose the ZIP, select pdfLaTeX and compile main.tex. Invite the instructor with view-only access through Share. Use a reader account to verify access before sending the project URL.

A separate local review archive includes dataset panels. Those panels require confirmed redistribution rights and a restricted academic channel. The aggregate report and the default Overleaf archive have no source pixels.

The numerical sources are tables/verified_results.json and tables/trashcan_final.json. From the repository root, run python scripts/build_submission_results.py to regenerate figures and tables from the verified records. To repeat the final-result import, first run scripts/audit_trashcan_final.py on the private archived predictions and input and use build_submission_results.py with both --test-report and --audit-report. This audit recomputes statistics without model inference.

For local compilation, run latexmk -pdf main.tex or tectonic main.tex in this directory. BibTeX uses IEEEtran. The original test predictions and per-image receipts remain in controlled storage.
