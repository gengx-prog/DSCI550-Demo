# Task 3: Selected Q79 Model

This directory contains Zheyu Chen's selected **Q79_rolling_recent_adjusted** model after 100 historical experimental groups. Only the selected model's inference code, constituent checkpoints and evidence are retained. The teammate baseline outside this directory is unchanged.

## Results

| Period | Dates | Equal-date mean CORR |
| --- | ---: | ---: |
| Tuning: 2019-04-05 to 2022-09-30 | 183 | 0.0414132270 |
| Later prequential review: 2023-01-06 to 2026-07-31 | 187 | 0.0353758964 |

The selected model was retained under the frozen tuning-selection and chronological-anchor rules. It is not a claim that its historical later score is the largest number among every examined candidate. The final tuning-leading ensemble did not improve Q79's later mean and did not replace it. These results reuse historical development data; they do not establish live performance.

## Run the selected snapshot

Run the commands from this directory. Use Python 3.13 and install the dependencies in `requirements.txt`. Exact export verification used PyTorch 2.12.1 with CUDA 13.0 on an RTX 4080 SUPER. A CUDA-enabled PyTorch installation is recommended when reproducing the exact recorded numerical output; CPU execution is supported but is not asserted to be bit-identical across devices.

```powershell
python -m pip install -r requirements.txt
python scripts/predict.py --input C:/path/to/live.parquet --output C:/path/to/q79_submission.csv
```

The input must contain one complete stock cross-section, `date`, `numerai_ticker`, `feature_country`, and all 1,039 numeric features listed in `model.json`. Supply the current round's official live file when preparing a competition submission. Do not subsample stocks: ranks and exposure adjustments use the complete date. The output has exactly `numerai_ticker,prediction`, with finite percentile ranks in [0,1]. A JSON manifest records input/output hashes. The script refuses to overwrite an existing CSV and does not upload it.

**Included snapshot: 2026Q4 only.** The input date must fall in that quarter. A later quarter requires a newly trained and validated snapshot; the predictor rejects it rather than silently reusing an unsupported route. Historical quarter checkpoints are kept in the local research archive, not in this selected-version repository package.

## Model contents

Q79 is one composite signal. Its 11 checkpoints are necessary constituents, not 11 alternative model versions:

- Three original recipe boosters and two seed replicas form the fixed C2 tree rank ensemble.
- Two fixed-shape neural networks combine with C2 to produce the stable mixed S8 reference.
- Two rolling recent-tree boosters refresh the L3 component of the mixed R14 reference.
- Two rolling, gain-300-masked Pearson-tail neural networks supply the final neural donor.

The final recipe blends 75% refreshed mixed-reference rank and 25% neural-mean rank, applies country centering at strength 0.25 (minimum group 30), then continuous-feature ridge exposure adjustment at strength 0.5 (22 features, ridge 0.1). The mixed reference preserves the original gain-300 adjustment and its arithmetic. No targets are read during prediction. `model.json` fixes feature order, checkpoint SHA256 values, training windows and the complete recipe.

## Verification and evidence

The standalone extraction exactly reproduces the saved selected Q79 signals on five complete historical dates and on shuffled copies of those dates. Its archived 7,121-row CSV is byte-identical to the original Q79 archived-input regression CSV. Duplicate keys, empty input and unsupported-quarter input are rejected. See `evidence/standalone_verification.json`. That test uses the original historical quarter weights only to verify code extraction; the shipped weights remain the 2026Q4 snapshot.

- `TASK3_VERSION_NOTES.txt`: English version explanation and limitations.
- `evidence/Q79_per_date_CORR.csv`: selected-model historical date scores.
- `evidence/selected_model_metrics.json`: selection, validation and model provenance summary.
- `export_provenance.json`: source artifact and numerical-helper provenance.

The 65-business-day availability separation is a research assumption; true historical label/universe publication availability was not reconstructed from historical releases. Later dates are prequential review, not an untouched static holdout. No competition upload or main-branch change is performed by this package.
