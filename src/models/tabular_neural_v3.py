"""Training-only tokenization and compact PyTorch tabular classifiers.

No target encodings, preprocessing fitted outside the supplied fit partition,
or implicit validation split. Unknown=0 is trained via categorical dropout;
actual null=1 is distinct from legitimate empty strings and literal NONE.
"""
import copy
import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

SKEW_COLUMNS = {"ctxV3_amount_1", "ctxV3_amount_2", "featA_elapsed_seconds",
                "featB_mean_step_seconds", "featB_max_step_seconds"}


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


class TabularEncoder:
    def __init__(self, categorical):
        self.categorical = list(categorical)

    def fit(self, X):
        self.columns = list(X)
        self.numerical = [c for c in X if c not in self.categorical]
        # Observed values only, never pandas .cat.categories (source-level metadata).
        self.vocabularies = {
            c: {value: i+2 for i, value in enumerate(sorted(set(X[c].dropna().astype(object))))}
            for c in self.categorical
        }
        numeric = self._numeric(X)
        self.medians = np.nanmedian(numeric, axis=0)
        self.medians = np.where(np.isfinite(self.medians), self.medians, 0.)
        numeric = np.where(np.isfinite(numeric), numeric, self.medians)
        self.means = numeric.mean(axis=0)
        self.scales = numeric.std(axis=0)
        self.scales[self.scales < 1e-8] = 1.
        return self

    def _numeric(self, X):
        numeric = X[self.numerical].to_numpy(dtype=np.float64, copy=True)
        numeric[~np.isfinite(numeric)] = np.nan
        for i, column in enumerate(self.numerical):
            if column in SKEW_COLUMNS:
                numeric[:, i] = np.sign(numeric[:, i]) * np.log1p(np.abs(numeric[:, i]))
        return numeric

    def transform(self, X):
        if list(X) != self.columns:
            raise ValueError("Input feature schema/order differs from fitted encoder")
        cats = np.column_stack([
            X[c].astype(object).map(lambda v: 1 if pd.isna(v) else self.vocabularies[c].get(v, 0)).to_numpy(dtype=np.int64)
            for c in self.categorical
        ])
        numeric = self._numeric(X)
        numeric = np.where(np.isfinite(numeric), numeric, self.medians)
        # Fixed bound, not a validation-derived winsorization threshold.
        numeric = np.clip((numeric-self.means)/self.scales, -10., 10.).astype(np.float32)
        if not np.isfinite(numeric).all():
            raise ValueError("Nonfinite encoded numerical feature")
        return torch.from_numpy(cats), torch.from_numpy(numeric)

    @property
    def cardinalities(self):
        return [len(self.vocabularies[c])+2 for c in self.categorical]

    def state(self):
        return {"columns": self.columns, "categorical": self.categorical, "numerical": self.numerical,
                "vocabularies": self.vocabularies, "medians": self.medians.tolist(),
                "means": self.means.tolist(), "scales": self.scales.tolist(),
                "skew_transform": "signed log1p on declared amount/time columns", "numeric_clip": [-10, 10],
                "unknown_index": 0, "null_index": 1}


class EntityEmbeddingMLP(nn.Module):
    def __init__(self, cardinalities, numeric_count, dropout=.2, **unused):
        super().__init__()
        dimensions = [min(16, max(2, int(np.ceil(np.sqrt(n))))) for n in cardinalities]
        self.embeddings = nn.ModuleList([nn.Embedding(n, d) for n, d in zip(cardinalities, dimensions)])
        width = sum(dimensions)+numeric_count
        self.network = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(),
                                     nn.LayerNorm(128), nn.Dropout(dropout), nn.Linear(128, 64),
                                     nn.GELU(), nn.LayerNorm(64), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, categorical, numeric):
        features = [embedding(categorical[:, i]) for i, embedding in enumerate(self.embeddings)]
        return self.network(torch.cat(features+[numeric], dim=1)).squeeze(-1)


class CompactFTTransformer(nn.Module):
    """Per-feature learned categorical/numeric tokens, CLS and pre-norm attention.

    A compact FT-style implementation, not a pretrained or exact paper reference
    implementation. One attention block, two heads and token width 16 by default.
    """
    def __init__(self, cardinalities, numeric_count, dropout=.15, token_dim=16, **unused):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(n, token_dim) for n in cardinalities])
        self.numeric_weight = nn.Parameter(torch.randn(numeric_count, token_dim)*.02)
        self.numeric_bias = nn.Parameter(torch.zeros(numeric_count, token_dim))
        self.cls = nn.Parameter(torch.randn(1, 1, token_dim)*.02)
        layer = nn.TransformerEncoderLayer(d_model=token_dim, nhead=2, dim_feedforward=64,
                                           dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 32), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, categorical, numeric):
        cats = torch.stack([embedding(categorical[:, i]) for i, embedding in enumerate(self.embeddings)], dim=1)
        nums = numeric.unsqueeze(-1)*self.numeric_weight+self.numeric_bias
        tokens = torch.cat([self.cls.expand(len(numeric), -1, -1), cats, nums], dim=1)
        return self.head(self.transformer(tokens)[:, 0]).squeeze(-1)


@torch.no_grad()
def predict(model, encoded, batch_size=1024):
    model.eval()
    cats, nums = encoded
    return torch.cat([model(cats[i:i+batch_size], nums[i:i+batch_size]).sigmoid()
                      for i in range(0, len(cats), batch_size)]).cpu().numpy()


def fit_network(X, y, config, categorical, evaluation=None, fixed_epochs=None):
    """Inner eval drives early stopping only; final fit uses frozen epoch budget."""
    seed_everything(config.get("seed", 42))
    start = perf_counter()
    encoder = TabularEncoder(categorical).fit(X)
    encoded = encoder.transform(X)
    y = np.asarray(y, dtype=np.float32)
    labels = torch.from_numpy(y)
    class_ratio = float((len(y)-y.sum())/y.sum())
    positive_weight = np.sqrt(class_ratio) if config["imbalance"] == "sqrt" else 1.
    architecture = EntityEmbeddingMLP if config["architecture"] == "entity" else CompactFTTransformer
    model = architecture(encoder.cardinalities, len(encoder.numerical), **config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, dtype=torch.float32))
    if evaluation is not None:
        eval_X, eval_y = evaluation
        eval_encoded = encoder.transform(eval_X)
        eval_y = np.asarray(eval_y)
        eval_labels = torch.tensor(eval_y, dtype=torch.float32)
    generator = torch.Generator().manual_seed(config.get("seed", 42))
    history, best_state, best_ap, best_epoch, stale = [], None, -np.inf, 0, 0
    epochs = fixed_epochs if fixed_epochs is not None else config["max_epochs"]
    early_stopped = False
    for epoch in range(1, epochs+1):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        total_loss = 0.
        for positions in order.split(config["batch_size"]):
            cats, nums = encoded[0][positions], encoded[1][positions]
            # Train explicit UNK embeddings instead of leaving them untrained.
            # Do not mask actual nulls; legitimate empty strings remain normal categories.
            drop = (torch.rand(cats.shape, generator=generator) < config["categorical_dropout"]) & cats.ne(1)
            cats = cats.masked_fill(drop, 0)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(cats, nums), labels[positions])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite neural training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total_loss += float(loss.detach())*len(positions)
        record = {"epoch": epoch, "training_weighted_bce": total_loss/len(y)}
        if evaluation is not None:
            scores = predict(model, eval_encoded)
            ap = float(average_precision_score(eval_y, scores))
            probabilities = torch.from_numpy(scores).clamp(1e-7, 1-1e-7)
            unweighted_loss = nn.functional.binary_cross_entropy(probabilities, eval_labels)
            record.update(evaluation_ap=ap, evaluation_unweighted_bce=float(unweighted_loss))
            if epoch == 1 or epoch % 5 == 0:
                record["training_ap_no_dropout"] = float(average_precision_score(y, predict(model, encoded)))
            if ap > best_ap+config["min_delta"]:
                best_ap, best_epoch, stale = ap, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if stale >= config["patience"]:
                early_stopped = True
        history.append(record)
        if early_stopped:
            break
    if evaluation is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    duration = perf_counter()-start
    info = {"training_seconds_including_preprocessing_and_inner_monitoring": duration,
            "epochs_completed": len(history), "best_epoch": best_epoch,
            "early_stopped": early_stopped, "budget_exhausted": evaluation is not None and not early_stopped,
            "convergence_status": "early-stopping plateau" if early_stopped else
                ("epoch cap reached; convergence not established" if evaluation is not None else
                 "fixed training-only-selected epoch budget; no outer early stopping"),
            "positive_loss_weight": float(positive_weight), "history": history,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "categorical_cardinalities_including_unknown_null": encoder.cardinalities,
            "final_training_loss_finite": np.isfinite(history[-1]["training_weighted_bce"])}
    info["final_training_loss_finite"] = bool(info["final_training_loss_finite"])
    return model, encoder, info
