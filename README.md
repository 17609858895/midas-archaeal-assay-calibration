# Archaeal assay calibration in full-scale anaerobic digesters

Analysis of paired universal V4 and archaeal V3–V5 measurements from MiDAS 5, with external validation on untreated sludge from the Australian study by Krohn et al.

## Inputs

Extract the MiDAS 5 data package (https://doi.org/10.6084/m9.figshare.24219199.v2). Set the environment variable MIDAS5_DATA to the directory containing DataS1_AD_metadata_231220.txt and the published ASV tables. The Australian run key contains the 15 untreated pairs from BioProject PRJNA1077478. Raw reads and third-party tools are obtained from their original hosts.

## Reproducing the analyses

Use Python 3.12 or a compatible environment (Python 3.11 or later for file hashing). Install the packages in requirements.txt. Run from the repository root. The first benchmark call includes general predictors. Keep the default output filenames because the external freeze checks the original held-out Australian predictions.

~~~sh
python scripts/prepare.py
python scripts/benchmark.py --scheme country --view mean --full
python scripts/benchmark.py --scheme country --view A_to_B
python scripts/transfer_controls.py --view mean
python scripts/transfer_controls.py --view A_to_B
python scripts/protocol_switch.py
python scripts/monitoring_evidence.py
python scripts/extra_estimators.py
python scripts/permutation.py
python scripts/sensitivity.py
python scripts/external_bacteria.py
~~~

For the optional city-based check run python scripts/benchmark.py --scheme city --view mean before python scripts/diagnostics.py. Country folds are the primary design.

## Cross-laboratory test

Run the following steps in order. The download validates full-quality SRA objects and extracts both mates. The Windows acquisition workflow uses SRA Toolkit 3.2.1 and the read-processing workflow uses Cutadapt 2.8 and USEARCH 11.0.667. On other systems put the SRA tools on PATH and pass local compatible executables via the processing script's --cutadapt and --usearch options. The primary test excludes Australia from model fitting. Results are written to results/krohn_external_scores.csv and results/krohn_external_summary.csv, with separate fields for scoring unit, taxonomy, category universe and training cohort.

~~~sh
python scripts/download_krohn_reads.py
python scripts/process_krohn_reads.py
python scripts/validate_krohn_archaea.py
~~~

One digester contributes one mean composition to the primary error. Smaller Bray–Curtis distances indicate closer agreement with the measured V3–V5 composition. The 15 technical pairs came from three digesters at two facilities. The source is Dueholm et al. (https://doi.org/10.1038/s41467-024-49641-y). The independent study is Krohn et al. (https://doi.org/10.1016/j.watres.2024.121354).
