# Release Checklist

## Scientific Validity

- [ ] Run benchmark command with chosen mode and seed count.
- [ ] Verify results were regenerated in the current run.
- [ ] Confirm decoder comparison includes confidence intervals.
- [ ] Confirm significance table is present.
- [ ] Confirm pseudo-threshold table is present.

## Reproducibility

- [ ] Verify python dependencies from requirements.txt install cleanly.
- [ ] Verify run script executes without manual path edits.
- [ ] Confirm random seed count and qLDPC family are documented.

## Documentation Quality

- [ ] README includes run commands and output map.
- [ ] RESULTS_AND_DISCUSSION.md reflects latest run.
- [ ] arXiv draft paper.tex is updated with latest conclusions.

## Release Packaging

- [ ] Execute scripts/package_release.ps1.
- [ ] Confirm zip exists under release/.
- [ ] Confirm zip contains src, docs, scripts, and results.
