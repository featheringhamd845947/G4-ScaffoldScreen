"""Rebuild the G4 dataset and reproduce the manuscript ensemble on CPU."""

from collections import defaultdict
from tempfile import TemporaryDirectory
import shutil
import joblib
from rdkit import RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import matthews_corrcoef, roc_curve, precision_recall_curve
from torch.utils.data import DataLoader, Dataset


ATOM_LIST = [
    "C",
    "N",
    "O",
    "S",
    "P",
    "F",
    "Cl",
    "Br",
    "I",
    "B",
    "Si",
    "Se",
    "other",
]
HYBRIDIZATION_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def one_hot_with_other(value, choices):
    vector = [0.0] * (len(choices) + 1)
    try:
        vector[choices.index(value)] = 1.0
    except ValueError:
        vector[-1] = 1.0
    return vector


def atom_features(atom: Chem.rdchem.Atom) -> List[float]:
    symbol = atom.GetSymbol()
    symbol_features = one_hot_with_other(symbol, ATOM_LIST[:-1])

    degree = [0.0] * 6
    degree[min(atom.GetDegree(), 5)] = 1.0

    formal_charge = float(atom.GetFormalCharge())
    num_hs = [0.0] * 5
    num_hs[min(atom.GetTotalNumHs(), 4)] = 1.0

    hybridization = one_hot_with_other(atom.GetHybridization(), HYBRIDIZATION_LIST)

    features = (
        symbol_features
        + degree
        + [formal_charge]
        + num_hs
        + hybridization
        + [
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            float(atom.GetMass()) / 200.0,
        ]
    )
    return features


@dataclass
class GraphData:
    x: torch.Tensor
    edge_index: torch.Tensor
    descriptors: torch.Tensor
    y: torch.Tensor


def smiles_to_graph(
    smiles: str, label: int, descriptors: List[float] | None = None
) -> GraphData:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    atoms = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(atoms, dtype=torch.float32)

    edges: List[Tuple[int, int]] = []
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtomIdx()
        a2 = bond.GetEndAtomIdx()
        edges.append((a1, a2))
        edges.append((a2, a1))

    if not edges:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    descriptor_tensor = torch.tensor(descriptors or [], dtype=torch.float32)
    y = torch.tensor([float(label)], dtype=torch.float32)
    return GraphData(x=x, edge_index=edge_index, descriptors=descriptor_tensor, y=y)


class MoleculeDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame):
        self.rows = dataframe.reset_index(drop=True)
        self.descriptor_columns = [
            col for col in self.rows.columns if col.startswith("desc_")
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> GraphData:
        row = self.rows.iloc[idx]
        descriptors = (
            row[self.descriptor_columns].astype(float).tolist()
            if self.descriptor_columns
            else None
        )
        return smiles_to_graph(
            row["smiles"], int(row["label"]), descriptors=descriptors
        )


def collate_graphs(batch: List[GraphData]):
    xs = []
    edge_indices = []
    ys = []
    descriptors = []
    batch_index = []
    node_offset = 0

    for graph_id, graph in enumerate(batch):
        num_nodes = graph.x.size(0)
        xs.append(graph.x)
        ys.append(graph.y)
        descriptors.append(graph.descriptors)
        batch_index.append(torch.full((num_nodes,), graph_id, dtype=torch.long))

        if graph.edge_index.numel() > 0:
            edge_indices.append(graph.edge_index + node_offset)
        node_offset += num_nodes

    x = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)
    descriptor_tensor = (
        torch.stack(descriptors, dim=0)
        if descriptors and descriptors[0].numel() > 0
        else torch.empty((len(batch), 0), dtype=torch.float32)
    )
    batch_tensor = torch.cat(batch_index, dim=0)
    if edge_indices:
        edge_index = torch.cat(edge_indices, dim=1)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    return x, edge_index, batch_tensor, descriptor_tensor, y


def global_add_pool(x: torch.Tensor, batch_index: torch.Tensor) -> torch.Tensor:
    num_graphs = int(batch_index.max().item()) + 1
    out = torch.zeros((num_graphs, x.size(1)), device=x.device)
    out.index_add_(0, batch_index, x)
    return out


class GINLayer(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.tensor(0.0))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            aggregated = torch.zeros_like(x)
        else:
            row, col = edge_index
            aggregated = torch.zeros_like(x)
            aggregated.index_add_(0, row, x[col])
        return self.mlp((1.0 + self.eps) * x + aggregated)


class MoleculeGIN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([GINLayer(hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList(
            [nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)]
        )
        self.dropout = dropout
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, batch_index, descriptors=None):
        x = self.input_proj(x)
        for layer, norm in zip(self.layers, self.norms):
            x = layer(x, edge_index)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        graph_embeddings = global_add_pool(x, batch_index)
        logits = self.classifier(graph_embeddings).squeeze(1)
        return logits


def compute_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "auprc": average_precision_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def run_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0

    for x, edge_index, batch_index, descriptors, y in loader:
        x = x.to(device)
        edge_index = edge_index.to(device)
        batch_index = batch_index.to(device)
        descriptors = descriptors.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x, edge_index, batch_index, descriptors)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        total_samples += y.size(0)

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_samples = 0
    all_y = []
    all_prob = []

    for x, edge_index, batch_index, descriptors, y in loader:
        x = x.to(device)
        edge_index = edge_index.to(device)
        batch_index = batch_index.to(device)
        descriptors = descriptors.to(device)
        y = y.to(device)

        logits = model(x, edge_index, batch_index, descriptors)
        loss = criterion(logits, y)
        prob = torch.sigmoid(logits)

        total_loss += loss.item() * y.size(0)
        total_samples += y.size(0)
        all_y.extend(y.cpu().numpy().tolist())
        all_prob.extend(prob.cpu().numpy().tolist())

    y_true = np.array(all_y)
    y_prob = np.array(all_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = compute_metrics(y_true, y_prob)
    metrics["loss"] = total_loss / max(total_samples, 1)
    metrics["confusion_matrix"] = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).tolist()
    metrics["num_samples"] = int(total_samples)
    metrics["y_true"] = y_true.tolist()
    metrics["y_prob"] = y_prob.tolist()
    metrics["y_pred"] = y_pred.tolist()
    return metrics


def parse_delta_tm_values(value) -> list[float]:
    values = []
    for part in str(value).split("|"):
        token = part.strip()
        if not token:
            continue
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def standardize_smiles(smiles: str) -> tuple[str | None, str | None]:
    raw = str(smiles).strip()
    if not raw:
        return None, "empty"

    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return None, "parse_failed"

    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = rdMolStandardize.FragmentParent(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        tautomer_enumerator = rdMolStandardize.TautomerEnumerator()
        tautomer_enumerator.SetMaxTautomers(100)
        tautomer_enumerator.SetMaxTransforms(100)
        try:
            mol = tautomer_enumerator.Canonicalize(mol)
        except Exception:
            # Keep the cleaned fragment parent if tautomer canonicalization is too costly.
            pass
        standardized = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        return standardized, None
    except Exception as exc:
        return None, f"standardize_failed:{type(exc).__name__}"


def prepare_positive(
    pos_raw: pd.DataFrame, positive_delta_tm_threshold: float
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    filtered_raw = pos_raw.copy()
    filtered_raw["delta_tm_values"] = filtered_raw["fret_delta_tm_all"].map(
        parse_delta_tm_values
    )
    filtered_raw["delta_tm_max"] = filtered_raw["delta_tm_values"].map(
        lambda values: max(values) if values else None
    )
    filtered_raw["is_positive_by_threshold"] = filtered_raw["delta_tm_max"].map(
        lambda value: value is not None and value > positive_delta_tm_threshold
    )
    selected_raw = filtered_raw[filtered_raw["is_positive_by_threshold"]].copy()

    records = []
    failures = []
    total = len(selected_raw)
    for idx, (_, row) in enumerate(selected_raw.iterrows(), start=1):
        raw_smiles = str(row["clean_smiles"]).strip()
        std_smiles, error = standardize_smiles(raw_smiles)
        record = {
            "raw_smiles": raw_smiles,
            "standardized_smiles": std_smiles,
            "label": 1,
            "source": "g4_positive",
            "clean_smiles_id": row.get("clean_smiles_id"),
            "ligand_count": row.get("ligand_count"),
            "ligand_ids": row.get("ligand_ids"),
            "delta_tm_max": row.get("delta_tm_max"),
            "fret_delta_tm_all": row.get("fret_delta_tm_all"),
        }
        if error is None:
            records.append(record)
        else:
            record["error"] = error
            failures.append(record)
        if idx % 250 == 0 or idx == total:
            print(f"[positive] processed {idx}/{total}", flush=True)

    df = pd.DataFrame(records)
    fail_df = pd.DataFrame(failures)
    if not df.empty:
        df = df.sort_values(
            ["standardized_smiles", "delta_tm_max", "clean_smiles_id"],
            ascending=[True, False, True],
        ).drop_duplicates(subset=["standardized_smiles"], keep="first")
    stats = {
        "positive_threshold": positive_delta_tm_threshold,
        "positive_raw_rows_total": int(len(pos_raw)),
        "positive_rows_passing_threshold": int(selected_raw.shape[0]),
        "positive_rows_failing_threshold": int(
            (~filtered_raw["is_positive_by_threshold"]).sum()
        ),
        "positive_rows_with_parseable_delta_tm": int(
            filtered_raw["delta_tm_max"].notna().sum()
        ),
    }
    return df.reset_index(drop=True), fail_df.reset_index(drop=True), stats


def prepare_negative(neg_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    failures = []
    total = len(neg_raw)
    for idx, (_, row) in enumerate(neg_raw.iterrows(), start=1):
        raw_smiles = str(row["PUBCHEM_EXT_DATASOURCE_SMILES"]).strip()
        std_smiles, error = standardize_smiles(raw_smiles)
        record = {
            "raw_smiles": raw_smiles,
            "standardized_smiles": std_smiles,
            "label": 0,
            "source": "pubchem_inactive",
        }
        if error is None:
            records.append(record)
        else:
            record["error"] = error
            failures.append(record)
        if idx % 250 == 0 or idx == total:
            print(f"[negative] processed {idx}/{total}", flush=True)

    df = pd.DataFrame(records)
    fail_df = pd.DataFrame(failures)
    if not df.empty:
        df = df.sort_values(["standardized_smiles", "raw_smiles"]).drop_duplicates(
            subset=["standardized_smiles"], keep="first"
        )
    return df.reset_index(drop=True), fail_df.reset_index(drop=True)


def compute_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "INVALID_SCAFFOLD"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    return scaffold if scaffold else "NO_SCAFFOLD"


def build_scaffold_groups(df: pd.DataFrame) -> dict[int, list[dict]]:
    grouped_by_label = {}
    for label, label_df in df.groupby("label"):
        scaffold_to_indices = defaultdict(list)
        for idx, smiles in zip(label_df.index, label_df["smiles"]):
            scaffold = compute_scaffold(smiles)
            scaffold_to_indices[scaffold].append(idx)

        groups = []
        for scaffold, indices in scaffold_to_indices.items():
            groups.append(
                {
                    "scaffold": scaffold,
                    "indices": indices,
                    "size": len(indices),
                }
            )
        grouped_by_label[int(label)] = groups
    return grouped_by_label


def greedy_assign(
    groups: list[dict], targets: dict[str, int], seed: int
) -> dict[str, list[int]]:
    rng = random.Random(seed)
    shuffled = groups[:]
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda x: x["size"], reverse=True)

    assigned = {"train": [], "valid": [], "test": []}
    counts = {"train": 0, "valid": 0, "test": 0}

    for group in shuffled:
        split = min(
            ("train", "valid", "test"),
            key=lambda name: (
                counts[name] / max(targets[name], 1),
                counts[name],
                name,
            ),
        )
        assigned[split].extend(group["indices"])
        counts[split] += group["size"]

    return assigned


def build_morgan_features(df: pd.DataFrame, radius: int, n_bits: int) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    features = np.zeros((len(df), n_bits), dtype=np.float32)
    for idx, smiles in enumerate(df["smiles"]):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES for Morgan fingerprint: {smiles}")
        fp = generator.GetFingerprint(mol)
        features[idx, :] = np.array(fp, dtype=np.float32)
    return features


def build_rf_model(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=600,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
        max_features="sqrt",
        min_samples_leaf=1,
    )


def build_xgb_model(seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_weight=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
    )


def accuracy_at_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> float:
    return float((((y_prob >= threshold).astype(int)) == y_true).mean())


def search_best_ensemble(valid_df: pd.DataFrame, step: int = 20) -> dict:
    y_true = valid_df["y_true"].to_numpy().astype(int)
    best = None
    for rf_units in range(step + 1):
        for gin_units in range(step - rf_units + 1):
            xgb_units = step - rf_units - gin_units
            w_rf = rf_units / step
            w_gin = gin_units / step
            w_xgb = xgb_units / step
            prob = (
                w_rf * valid_df["rf_prob"].to_numpy()
                + w_gin * valid_df["gin_prob"].to_numpy()
                + w_xgb * valid_df["xgb_prob"].to_numpy()
            )
            for i in range(1, 100):
                threshold = i / 100
                acc = accuracy_at_threshold(y_true, prob, threshold)
                if best is None or acc > best["valid_accuracy"]:
                    best = {
                        "valid_accuracy": acc,
                        "threshold": threshold,
                        "weights": {"rf": w_rf, "gin": w_gin, "xgb": w_xgb},
                    }
    return best


def metrics(labels, probabilities, threshold):
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    return dict(
        roc_auc=roc_auc_score(labels, probabilities),
        average_precision=average_precision_score(labels, probabilities),
        accuracy=accuracy_score(labels, predicted),
        precision=precision_score(labels, predicted, zero_division=0),
        recall=recall_score(labels, predicted, zero_division=0),
        f1=f1_score(labels, predicted, zero_division=0),
        mcc=matthews_corrcoef(labels, predicted),
        confusion_matrix=confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    )


def combine(frame, ensemble):
    weights = ensemble["weights"]
    return (
        weights["rf"] * frame.rf_prob
        + weights["gin"] * frame.gin_prob
        + weights["xgb"] * frame.xgb_prob
    )


ROOT = Path(__file__).resolve().parent
CPU = torch.device("cpu")


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def rebuild(output):
    raw = ROOT / "data/raw"
    positives, failures, stats = prepare_positive(
        pd.read_csv(raw / "g4_fret_clean_data_smiles_dedup.csv"), 15
    )
    background, invalid = prepare_negative(pd.read_csv(raw / "inactive_smiles.csv"))
    conflicts = background.standardized_smiles.isin(positives.standardized_smiles)
    selected = background.loc[~conflicts].sample(n=len(positives), random_state=42)
    data = pd.concat([positives, selected], ignore_index=True).rename(
        columns={"standardized_smiles": "smiles"}
    )
    data["scaffold"] = data.smiles.map(compute_scaffold)
    data["split"] = ""
    for label, groups in build_scaffold_groups(data).items():
        n = int((data.label == label).sum())
        targets = {"train": round(n * 0.7), "valid": round(n * 0.15)}
        targets["test"] = n - sum(targets.values())
        for name, indices in greedy_assign(groups, targets, 42 + label).items():
            data.loc[indices, "split"] = name
    stats.update(
        positive_failures=len(failures),
        positive_unique=len(positives),
        background_failures=len(invalid),
        background_unique=len(background),
        background_overlaps_removed=int(conflicts.sum()),
    )
    write_json(output / "preprocessing.json", stats)
    failures.to_csv(output / "positive_failures.csv", index=False)
    data.insert(3, "raw_smiles", data.pop("raw_smiles"))
    return data


def check_split(data, output):
    frozen = pd.read_csv(ROOT / "data/processed/dataset.csv")
    pd.testing.assert_frame_equal(data, frozen, check_dtype=False, check_exact=True)
    if not data.smiles.is_unique or len(data) != 1236:
        raise ValueError("Expected 1,236 unique compounds")
    parts = {
        key: data.loc[data.split == key].reset_index(drop=True)
        for key in ("train", "valid", "test")
    }
    sizes = {key: len(frame) for key, frame in parts.items()}
    if sizes != {"train": 866, "valid": 186, "test": 184}:
        raise ValueError(sizes)
    overlaps = {
        a + "_" + b: len(set(parts[a].scaffold) & set(parts[b].scaffold))
        for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]
    }
    write_json(output / "split.json", dict(sizes=sizes, scaffold_overlaps=overlaps))
    data.to_csv(output / "dataset.csv", index=False)
    return parts


def loader(frame, batch_size, shuffle=False):
    return DataLoader(
        MoleculeDataset(frame),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_graphs,
    )


def fit_gin(parts, model, folder):
    train = loader(parts["train"], 32, True)
    valid = loader(parts["valid"], 32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    best = float("inf")
    history = []
    best_epoch = 0
    for epoch in range(1, 51):
        loss = run_epoch(model, train, optimizer, CPU)
        validation_loss = evaluate(model, valid, CPU)["loss"]
        history.append(dict(epoch=epoch, train_loss=loss, valid_loss=validation_loss))
        if validation_loss < best:
            best = validation_loss
            best_epoch = epoch
            torch.save(model.state_dict(), folder / "model.pt")
        print(f"Epoch {epoch}  validation loss {validation_loss:.6f}", flush=True)
        if epoch - best_epoch >= 10:
            break
    write_json(folder / "training_history.json", history)
    write_json(
        folder / "config.json",
        dict(
            model_type="gin",
            input_dim=34,
            hidden_dim=128,
            num_layers=3,
            dropout=0.2,
            best_epoch=best_epoch,
        ),
    )


def models(parts, mode, output):
    rf = build_rf_model(42)
    xgb = build_xgb_model(42)
    gin = MoleculeGIN(34, 128, 3, 0.2)
    gin_path = ROOT / "models/gin"
    if mode == "weights":
        rf = joblib.load(ROOT / "models/ensemble/rf.joblib")
        xgb.load_model(ROOT / "models/ensemble/xgb.json")
    else:
        train = parts["train"]
        features = build_morgan_features(train, 2, 2048)
        rf.fit(features, train.label)
        xgb.fit(features, train.label)
        joblib.dump(rf, output / "rf.joblib")
        xgb.save_model(output / "xgb.json")
        if mode == "retrain":
            gin_path = output
            fit_gin(parts, gin, output)
    gin.load_state_dict(
        torch.load(gin_path / "model.pt", map_location=CPU, weights_only=True)
    )
    return rf, xgb, gin


def predict(frame, components):
    rf, xgb, gin = components
    features = build_morgan_features(frame, 2, 2048)
    return pd.DataFrame(
        dict(
            smiles=frame.smiles,
            y_true=frame.label,
            rf_prob=rf.predict_proba(features)[:, 1],
            xgb_prob=xgb.predict_proba(features)[:, 1],
            gin_prob=evaluate(gin, loader(frame, 256), CPU)["y_prob"],
        )
    )


def verify_scores(predictions, filename):
    archived = pd.read_csv(ROOT / "reference/ensemble" / filename)
    np.testing.assert_array_equal(predictions.y_true, archived.y_true)
    errors = {}
    for col in ("rf_prob", "gin_prob", "xgb_prob"):
        np.testing.assert_allclose(predictions[col], archived[col], rtol=0, atol=1e-5)
        errors[col] = float((predictions[col] - archived[col]).abs().max())
    return errors


def run(args, output):
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(4)
    set_seed(42)
    if args.mode == "weights":
        data = pd.read_csv(ROOT / "data/processed/dataset.csv")
    else:
        data = rebuild(output)
    parts = check_split(data, output)
    components = models(parts, args.mode, output)
    valid = predict(parts["valid"], components)
    selected = search_best_ensemble(valid, step=20)
    test = predict(parts["test"], components)
    for name, frame in [("validation", valid), ("test", test)]:
        frame["ensemble_prob"] = combine(frame, selected)
        frame["predicted_label"] = (
            frame.ensemble_prob >= selected["threshold"]
        ).astype(int)
        frame.to_csv(output / f"{name}_predictions.csv", index=False)
    scores = {
        name: metrics(test.y_true, test[name + "_prob"], 0.5)
        for name in ("rf", "gin", "xgb")
    }
    scores["ensemble"] = metrics(test.y_true, test.ensemble_prob, selected["threshold"])
    fpr, tpr, cutoffs = roc_curve(test.y_true, test.ensemble_prob)
    pd.DataFrame(dict(fpr=fpr, tpr=tpr, threshold=cutoffs)).to_csv(
        output / "roc.csv", index=False
    )
    precision, recall, cutoffs = precision_recall_curve(test.y_true, test.ensemble_prob)
    pd.DataFrame(
        dict(precision=precision, recall=recall, threshold=np.append(cutoffs, np.nan))
    ).to_csv(output / "pr.csv", index=False)
    if args.mode != "retrain":
        discrepancies = dict(
            validation=verify_scores(valid, "validation_predictions.csv"),
            test=verify_scores(test, "test_predictions_for_ensemble.csv"),
        )
        if (
            selected["weights"] != {"rf": 0, "gin": 0.6, "xgb": 0.4}
            or selected["threshold"] != 0.55
        ):
            raise ValueError("Validation selection differs from the archived run")
        if scores["ensemble"]["confusion_matrix"] != [[72, 20], [8, 84]]:
            raise ValueError("Test decisions differ from the archived run")
        write_json(output / "max_probability_errors.json", discrepancies)
    write_json(output / "metrics.json", scores)
    write_json(output / "ensemble.json", selected)
    print(
        json.dumps(
            dict(mode=args.mode, selection=selected, test=scores["ensemble"]), indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["retrain", "weights", "rebuild"], default="retrain"
    )
    parser.add_argument("--output", type=Path, help="New destination directory")
    args = parser.parse_args()
    destination = args.output or ROOT / "runs" / args.mode
    if destination.exists():
        parser.error("Output exists. Use --output with a fresh directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as stage:
        output = Path(stage) / "complete"
        output.mkdir()
        run(args, output)
        output.rename(destination)
    print("Saved", destination)


if __name__ == "__main__":
    main()
