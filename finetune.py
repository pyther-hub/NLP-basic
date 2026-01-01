import os
import json
import random
import math
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.cuda.amp import autocast, GradScaler

# =========================================================
# CONFIGURATION
# =========================================================
class Config:
    experiment_name = "deberta_text_classification_exp1"

    # paths
    train_csv = "train.csv"              # full training CSV
    val_csv = "validation.csv"           # real validation CSV
    save_dir = f"runs/{experiment_name}"

    # model
    model_name = "microsoft/deberta-base"
    num_labels = 3

    # training
    epochs = 5
    train_batch_size = 64
    eval_batch_size = 64
    lr = 2e-5
    warmup_ratio = 0.1
    weight_decay = 0.01
    max_length = 256
    early_stop_patience = 2

    # device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    fp16 = True

    # seed
    seed = 42


# =========================================================
# UTILITIES
# =========================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# =========================================================
# DATASET
# =========================================================
class TextDataset(Dataset):
    def __init__(self, df, tokenizer, max_length, label2id=None):
        self.texts = df["text"].tolist()
        self.labels = df["label"].tolist() if "label" in df.columns else None
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label2id = label2id

        if self.labels is not None and not np.issubdtype(type(self.labels[0]), np.integer):
            assert label2id is not None
            self.labels = [label2id[l] for l in self.labels]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# =========================================================
# MODEL WRAPPER
# =========================================================
class DebertaClassifier(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            num_labels=cfg.num_labels
        )

    def forward(self, **batch):
        return self.model(**batch)


# =========================================================
# TRAINER
# =========================================================
class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        ensure_dir(cfg.save_dir)

        with open(os.path.join(cfg.save_dir, "config.json"), "w") as f:
            json.dump(cfg.__dict__, f, indent=4)

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model = DebertaClassifier(cfg).to(cfg.device)

        self.optimizer = AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        self.scaler = GradScaler(enabled=cfg.fp16)

        self.history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}

    def create_dataloaders(self):
        df_train = pd.read_csv(self.cfg.train_csv)
        df_val_full = pd.read_csv(self.cfg.val_csv)

        labels = sorted(df_train["label"].unique().tolist())
        self.label2id = {l: i for i, l in enumerate(labels)}
        self.id2label = {i: l for l, i in self.label2id.items()}

        df_val, df_devtest = train_test_split(df_val_full, test_size=0.5, stratify=df_val_full["label"])

        self.devtest_df = df_devtest.copy()

        train_ds = TextDataset(df_train, self.tokenizer, self.cfg.max_length, self.label2id)
        val_ds = TextDataset(df_val, self.tokenizer, self.cfg.max_length, self.label2id)

        self.train_loader = DataLoader(train_ds, batch_size=self.cfg.train_batch_size, shuffle=True)
        self.val_loader = DataLoader(val_ds, batch_size=self.cfg.eval_batch_size, shuffle=False)

        total_steps = len(self.train_loader) * self.cfg.epochs
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

    def train_epoch(self):
        self.model.train()
        total_loss = 0

        for batch in self.train_loader:
            batch = {k: v.to(self.cfg.device) for k, v in batch.items()}
            self.optimizer.zero_grad()

            with autocast(enabled=self.cfg.fp16):
                outputs = self.model(**batch)
                loss = outputs.loss

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    def evaluate(self):
        self.model.eval()
        total_loss = 0
        preds = []
        trues = []

        with torch.no_grad():
            for batch in self.val_loader:
                labels = batch["labels"].to(self.cfg.device)
                batch = {k: v.to(self.cfg.device) for k, v in batch.items()}

                with autocast(enabled=self.cfg.fp16):
                    outputs = self.model(**batch)
                    loss = outputs.loss
                    logits = outputs.logits

                total_loss += loss.item()
                preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
                trues.extend(labels.cpu().tolist())

        report = classification_report(trues, preds, output_dict=True, zero_division=0)
        macro_f1 = report["macro avg"]["f1-score"]

        return total_loss / len(self.val_loader), macro_f1

    def fit(self):
        best_f1 = -1
        patience = 0

        for epoch in range(self.cfg.epochs):
            train_loss = self.train_epoch()
            val_loss, macro_f1 = self.evaluate()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_macro_f1"].append(macro_f1)

            print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, macro_f1={macro_f1:.4f}")

            if macro_f1 > best_f1:
                best_f1 = macro_f1
                patience = 0
                torch.save(self.model.state_dict(), os.path.join(self.cfg.save_dir, "best_model.pt"))
            else:
                patience += 1
                if patience >= self.cfg.early_stop_patience:
                    break

        self.plot_training_curves()

    def plot_training_curves(self):
        plt.figure()
        plt.plot(self.history["train_loss"], label="Train Loss")
        plt.plot(self.history["val_loss"], label="Val Loss")
        plt.legend()
        plt.savefig(os.path.join(self.cfg.save_dir, "loss_curve.png"))
        plt.close()


# =========================================================
# INFERENCE & EVALUATION
# =========================================================
class InferenceEngine:
    def __init__(self, cfg, label2id, id2label):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

        self.model = DebertaClassifier(cfg)
        self.model.load_state_dict(torch.load(os.path.join(cfg.save_dir, "best_model.pt")))
        self.model.to(cfg.device)
        self.model.eval()

        self.label2id = label2id
        self.id2label = id2label

    def run(self, csv_path):
        df = pd.read_csv(csv_path)
        dataset = TextDataset(df, self.tokenizer, self.cfg.max_length, self.label2id)
        loader = DataLoader(dataset, batch_size=self.cfg.eval_batch_size)

        preds = []
        probs = []

        with torch.no_grad():
            for batch in loader:
                labels = batch.get("labels", None)
                batch_t = {k: v.to(self.cfg.device) for k, v in batch.items() if k != "labels"}

                with autocast(enabled=self.cfg.fp16):
                    outputs = self.model(**batch_t)
                    logits = outputs.logits
                    p = torch.softmax(logits, dim=-1)

                preds.extend(torch.argmax(p, dim=-1).cpu().tolist())
                probs.extend(p.cpu().tolist())

        df_out = df.copy()
        df_out["pred"] = [self.id2label[p] for p in preds]
        for i in range(self.cfg.num_labels):
            df_out[f"prob_class_{i}"] = [x[i] for x in probs]

        if "label" in df.columns:
            true = [self.label2id[l] if l in self.label2id else l for l in df["label"]]
            pred = preds

            report = classification_report(true, pred, target_names=[str(x) for x in self.label2id.keys()])
            print(report)

            self.plot_roc_auc(true, probs)

            with open(os.path.join(self.cfg.save_dir, "classification_report.txt"), "w") as f:
                f.write(report)

        df_out.to_csv(os.path.join(self.cfg.save_dir, "inference_results.csv"), index=False)

        return df_out

    def plot_roc_auc(self, y_true, probas):
        y_bin = label_binarize(y_true, classes=list(range(self.cfg.num_labels)))
        probas = np.array(probas)

        for i in range(self.cfg.num_labels):
            fpr, tpr, _ = roc_curve(y_bin[:, i], probas[:, i])
            roc_auc = auc(fpr, tpr)

            plt.figure()
            plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
            plt.legend()
            plt.savefig(os.path.join(self.cfg.save_dir, f"roc_auc_class_{i}.png"))
            plt.close()


# =========================================================
# MAIN
# =========================================================
def main():
    cfg = Config()
    set_seed(cfg.seed)

    trainer = Trainer(cfg)
    trainer.create_dataloaders()
    trainer.fit()

    infer = InferenceEngine(cfg, trainer.label2id, trainer.id2label)
    results = infer.run(cfg.val_csv)
    print(results.head())


if __name__ == "__main__":
    main()
