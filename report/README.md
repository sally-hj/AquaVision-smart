# IEEE report

The document entry point is main.tex. In Overleaf, choose New Project, then Upload Project, choose the prepared ZIP, and set main.tex as the main document. In the default public-safe source distribution the six scientific charts are PDF figures, derived from verified numerical records. The academic review copy includes the private panels if their permitted access has been confirmed.

The experiment aggregates in tables/verified_results.json feed the tables, charts and saved presentation outputs. Use python scripts/build_submission_results.py from the repository root to rebuild figures and tables. Use the same command with --test-report and the approved final-result ZIP to validate and import test aggregates. The private per-image archive stays outside Git. The report currently contains audited restoration and development results and states where TrashCan test results are pending.

Compile locally from this directory with latexmk -pdf main.tex or tectonic main.tex. The locally verified bundle uses Tectonic and IEEEtran. Run a clean recompile after importing results. The final test panels and report should be reviewed after importing the export.
