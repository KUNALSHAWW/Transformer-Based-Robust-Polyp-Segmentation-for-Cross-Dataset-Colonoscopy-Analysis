# Frozen confirmation run C1 v1.1 (registered 2026-12-04)

Files here are part of the frozen code commit:
- `dataset_fingerprint.json`: sha256 of every file of Kvasir-SEG, CVC-ClinicDB and PraNet_TestDataset (checked by the notebook before training; the notebook stops on any difference).
- Rule C1 v1.1 (primary): Protocol A, seeds 3-7, `base` vs `base_zoom_black`, fold assignment fixed (seed 42). d_s = pooled ColonDB+ETIS mean Dice of base_zoom_black minus base, fixed OOF threshold, 20-view ensemble.
  PASS only if all five d_s > 0 (exact one-sided paired sign test, p = 1/32); mean d_s >= +0.006 and median d_s >= +0.006; mean effect on ColonDB > 0 and on ETIS > 0; mean effect on Kvasir120 >= -0.005 and on ClinicDB612 >= -0.005.
  Supporting controls (never decisive): the same maps at common thresholds .45 and .50. Seeds 1-2 of base_zoom_black are supplementary and are NOT part of the decision. CVC-300 is excluded.
- Rule PG-1 (PolypGen external replication): see the docstring of `polypgen_primary_analysis.py`.
- PolypGen release: sha256 and expected stratum counts are in `polypgen.py` (ZIP_SHA256, EXPECTED_STRATA).
The training commit hash is written into the notebook (`CODE_COMMIT`) and into FREEZE_v1_1.md in the workspace (a commit cannot contain its own hash).
