# IEEE report

The illustrated academic archive is AquaVision_Smart_IEEE_FINAL_ACADEMIC.zip, assembled locally in 02_IEEE_Overleaf. It contains main.tex at the ZIP root, the English sections, the generated LaTeX tables, the bibliography and all referenced numerical or schematic figures. In Overleaf, select New Project, Upload Project, choose the ZIP, select pdfLaTeX and compile main.tex. Invite the instructor with view-only access through Share. Use a reader account to verify access before sending the project URL.

The illustrated archive contains genuine UIEB restoration comparisons and paired TrashCan source, restoration and detector examples. Confirm permission for the included dataset pixels before granting restricted reviewer access. AquaVision_Smart_IEEE_Overleaf.zip is the companion version with aggregate figures and no source pixels.

The numerical sources are tables/verified_results.json and tables/trashcan_final.json. From the repository root, run python scripts/build_submission_results.py to regenerate figures and tables from the verified records. To repeat the final-result import, first run scripts/audit_trashcan_final.py on the private archived predictions and input and use build_submission_results.py with both --test-report and --audit-report. This audit recomputes statistics without model inference.

For local compilation, run latexmk -pdf main.tex or tectonic main.tex in this directory. BibTeX uses IEEEtran. The original test predictions and per-image receipts remain in controlled storage.
