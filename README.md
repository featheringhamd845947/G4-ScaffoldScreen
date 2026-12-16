# G4-ScaffoldScreen

This package reproduces the class-stratified scaffold split and the validation-selected ensemble for G-quadruplex stabilizer prioritization. The workflow ends at held-out model evaluation.

## Run

Use Python 3.12 in a fresh environment. The package was tested with Python 3.12.7 on Windows and CPU PyTorch. The requirements record the reproduction environment. The original training environment was only partially documented.

From the extracted directory run

~~~bash
python -m pip install -r requirements.txt
python reproduce.py
~~~

The default command starts from the two input CSV files, rebuilds the dataset, assigns scaffold groups and trains RF, XGBoost and GIN from scratch with seed 42. It selects the weights and threshold on the validation set, then evaluates the held-out test set. Reference probabilities serve only as verification targets in the optional modes.

| Command | Inputs and fitted models | Output |
|---|---|---|
| python reproduce.py | Rebuild data and fit all three models from scratch | runs/retrain |
| python reproduce.py --mode weights | Fixed split and all three supplied models | runs/weights |
| python reproduce.py --mode rebuild | Rebuild data, fit RF and XGBoost, use paper GIN | runs/rebuild |

The script writes a new directory for each run. For another run use a fresh path such as `python reproduce.py --output runs/second`. The code reads data relative to the script. Keep the extracted directory layout intact. Load the joblib checkpoint only from a trusted copy of the package.

## Data and split

The supplied G4LDB input contains 1,690 curated records with ligand identifiers and FRET measurements. The positive class uses maximum ΔTm strictly greater than 15 °C. The pipeline standardizes structures with RDKit, keeps the main fragment, neutralizes charges, canonicalizes tautomers and deduplicates. Of 678 qualifying rows, 29 failed standardization and 618 unique positive structures remained. The preprocessing report records the counts and the rejected rows are written separately.

The PubChem BioAssay input contains 2,485 SMILES. It lacks CID and AID fields. The archived source name pubchem_inactive denotes background controls whose inactivity was not verified in a uniform FRET assay. After deduplication, 2,331 unique structures remained. Removing 262 overlaps left 2,069 structures, from which 618 were sampled with seed 42. The processed CSV carries the original SMILES and available G4LDB IDs. The distributed inputs start at the curated CSV stage.

The split assigns Bemis–Murcko scaffold groups within each label using seed 42 plus the label. Acyclic molecules share the NO_SCAFFOLD marker. Each split is balanced. Training, validation and test sets contain 866, 186 and 184 compounds respectively. A scaffold can occur across sets through different labels. Train–validation, train–test and validation–test share 10, 6 and 1 scaffold keys respectively. The script checks every reconstructed row and its position against the stored dataset.

## Training and evaluation

RF and XGBoost use 2,048-bit Morgan fingerprints with radius 2. Both fit on 866 training rows. RF has 600 trees and XGBoost has 500 rounds. The GIN takes 34 atom features with 3 layers, 128 hidden units, sum pooling and 0.2 dropout. It uses Adam with learning rate 0.001, weight decay 0.00001, batch size 32 and early stopping after 10 epochs without a lower validation loss, up to 50 epochs. The original directory used a fusion label, but the saved architecture is GIN with no descriptor branch.

Validation accuracy determines the weights on a simplex grid with step 0.05 and the cutoff on 0.01 through 0.99 with step 0.01. The first optimum in RF, GIN and cutoff iteration order wins ties. The paper solution assigns RF 0, GIN 0.60 and XGBoost 0.40. A score of at least 0.55 predicts label 1. This yields validation accuracy 0.779570.

| Held-out measure | Paper ensemble |
|---|---:|
| ROC-AUC | 0.890241 |
| Average precision | 0.840705 |
| F1 | 0.857143 |
| MCC | 0.701646 |
| Accuracy | 0.847826 |
| TN / FP / FN / TP | 72 / 20 / 8 / 84 |

The supplied tree checkpoints were regenerated from the training split. The GIN checkpoint and training history come from the archived study run. The rebuild and weights modes verify each component against the archived predictions with an absolute tolerance of 0.00001. The validation and test reference files use the original within-split row order. The RF and XGBoost metrics here describe the train-only ensemble components. Separate baseline experiments that refit on training plus validation have a different protocol.

Fresh GIN optimization can vary with runtime, CPU parallelism and numerical precision. Retraining selects a new checkpoint and ensemble independently. The script uses four CPU threads for PyTorch. See [verification](verification/README.md) for observed results.

## Output files

Each run produces dataset.csv, split.json, validation_predictions.csv, test_predictions.csv, ensemble.json, metrics.json, roc.csv and pr.csv. The probability tables include SMILES, labels, individual probabilities, ensemble scores and calls. Average precision uses scikit-learn average_precision_score. Confusion matrices use actual classes as rows and predicted classes as columns, ordered 0 then 1. The final point of the precision–recall curve has no threshold.

Rebuilding also writes preprocessing.json, positive_failures.csv, rf.joblib and xgb.json. A fresh GIN run adds model.pt, config.json and training_history.json. The reference modes write max_probability_errors.json.

## Provenance and reuse

The archive includes curated G4LDB records, PubChem background structures, original split assignments, validation and test component predictions and the study GIN checkpoint. The data and code retain their respective ownership. The authors have deferred selection of a code license. SHA256SUMS records file digests for this release.
