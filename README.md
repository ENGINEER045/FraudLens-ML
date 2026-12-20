# FraudLens | Credit card fraud detection

A supervised classification project built with Python, scikit-learn, pandas and Flask. Compare classifiers, explore the trade-off between fraud caught and false alarms, and score single transactions or CSV batches locally.

**Educational demo.** The included 20,000 transactions are synthetic. No real card data, accounts, credentials or API keys are required. This project has no bank integration and cannot establish fraud or authorize payments.

![FraudLens test dashboard](docs/dashboard.png)

## Windows and VS Code

1. Extract the whole ZIP to a writable location. In VS Code, open the FraudLens-ML folder containing START.bat.
2. Use 64-bit Python 3.11 or 3.12. The launcher also checks 3.13 and 3.10. If installing Python, include the launcher and add Python to PATH.
3. Open Terminal > New Terminal and run the command below or double-click START.bat in File Explorer.

```powershell
.\START.bat
```

The launcher creates a separate .venv and downloads dependencies on first use. It trains both classifiers if there is no local model, then opens a local browser tab. Leave the terminal open. Copy the full http://127.0.0.1 address from the terminal if needed. Press Ctrl+C in the terminal to stop. Subsequent runs reuse the model and work offline.

With the Microsoft Python and Python Debugger extensions, select the .venv interpreter after setup and use F5. The included Windows debug profile also has a Retrain demo option, which replaces the locally saved model.

## Three-minute demo

1. **Overview** shows held-out test metrics and validation results. Move the cutoff slider near the bottom. Lowering the cutoff generally catches more fraud and sends more legitimate cases for review. The slider uses validation data and never changes the deployed cutoff.
2. **Check transaction** has Routine and Unusual presets for the demo schema. Select each and click Calculate score. Edit the amount ratio separately if you change the amount. The usual transaction amount is not supplied.
3. **Batch review** accepts data/sample_batch.csv. Score it and export all results. Row 1 means the first data row after the header. Scores are sorted highest first and the export retains the original row numbers. A review value of 1 means flagged. The dashboard previews up to 100 rows. Limits are 4 MB and 10,000 data rows per batch.
4. **Export metrics** saves the active report as JSON. A reference run is included in docs/demo_metrics.json.

## How the ML pipeline works

- data_tools.py generates fictional records with a fixed random seed. Risk factors overlap between classes. The label is sampled from a noisy nonlinear rule, so outcomes are not deterministic from the supplied inputs alone.
- train.py uses the first 60% of rows to fit, the next 20% to select the model and cutoff, and the final 20% for evaluation. Demo rows have no actual timeline. The optional Time schema is sorted by Time first. Prepare custom data in time order and check for duplicate transactions and leakage before fitting.
- Logistic regression uses training-only standardization and balanced class weights. Random forest uses 100 trees and balanced bootstrap weights. Only training data is used to fit the two classifiers.
- The winner has higher validation average precision (AP). AP summarizes the precision–recall curve over possible thresholds. Each candidate cutoff maximizes validation F2, which puts more weight on recall. A score at or above the selected cutoff triggers review. Scores are uncalibrated and should not be read as fraud probabilities.
- The dashboard reports the selected model on the untouched test rows. Precision is the share of alerts that are fraud. Recall is the share of fraud cases detected. F1 is the harmonic mean of precision and recall. The curve is downsampled for display, while metrics use all scores.
- app.py serves the dashboard on loopback. POST /score accepts one JSON object or raw CSV with header X-FraudLens set to local. GET /metrics.json returns the report. GET /template.csv gives the active feature header.

## Reference run on synthetic data

The demo contains 486 fraud labels among 20,000 transactions. In the reference run, logistic regression achieved 0.4248 validation AP versus 0.4219 for random forest. The selected cutoff was approximately 0.868. Library versions may affect results slightly.

| Held-out test set | Flagged | Below cutoff |
| --- | ---: | ---: |
| Fraud | 59 | 43 |
| Legitimate | 96 | 3,802 |

On 4,000 test rows, recall was 57.8%, precision 38.1%, AP 46.8% and ROC AUC 0.921. A model that clears everything would have 97.45% accuracy and catch zero fraud. This illustrates why accuracy alone is misleading. These results only describe the simulator. They do not establish real-world performance.

## Data dictionary

Use only fictional or approved anonymized numeric features. Never include card numbers, CVVs, PINs, names or account identifiers. The CSV header must match the active schema. Class is required for training and excluded for scoring.

| Field | Meaning |
| --- | --- |
| amount | Transaction amount in USD, nonnegative |
| hour | Local hour from 0 to 23 |
| distance_km | Distance from usual home location in kilometers |
| transactions_1h | Count of prior transactions in the past hour |
| amount_ratio | Amount divided by the historical usual amount |
| account_days | Age of account in whole days |
| new_device | 1 for an unrecognized device, otherwise 0 |
| international | 1 for international, otherwise 0 |
| online | 1 for online, otherwise 0 |
| Class | 1 for labeled fraud, 0 for legitimate |

## Retraining and testing

Stop the dashboard before replacing the model. After initial setup, run the commands you need in PowerShell.

```powershell
# Run the automated tests
.\.venv\Scripts\python.exe -m unittest -v

# Train on the included demo and launch the dashboard
.\.venv\Scripts\python.exe app.py --demo

# Train on a separate labeled CSV and then launch
.\.venv\Scripts\python.exe train.py --csv "C:\datasets\creditcard.csv"
.\.venv\Scripts\python.exe app.py
```

The second supported schema is Time, V1 through V28, Amount and Class. Supply your own authorized numeric CSV. Each split must contain both labels. The app automatically switches the inputs for this schema. The V columns are anonymized features and cannot be inferred from the demo's nine fields. For batch review use a separate file with the same features and no Class column. Only the synthetic sample ships with the project. Do not include external datasets in your GitHub repository.

Each successful training run replaces artifacts/model.joblib and artifacts/metrics.json. Keep a separate copy if you want to compare versions. Load only models you generate yourself. To recreate the included CSV files run data_tools.py, then retrain. On macOS or Linux use python3.12 -m venv .venv and .venv/bin/python -m pip install -r requirements.txt followed by .venv/bin/python app.py.

## Troubleshooting

- If a previous installation failed, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` from the project folder.
- If a library update makes a saved model incompatible, retrain using train.py with your original CSV or app.py --demo for the included demo.
- A CSV error usually means a missing field, an extra index column, a nonnumeric value or a training label mistakenly included for scoring. Download the header from Batch review.

## Portfolio and limitations

The repository includes a Windows CI workflow for testing on push and pull request, a screenshot, sample data, and a reference metrics report. Keep .venv and generated artifacts out of GitHub. The demo has no real customer histories, labels from investigators, delayed chargebacks or changing fraud patterns. A useful next experiment is to validate on authorized historical data with time-based splits and a fixed review capacity.
