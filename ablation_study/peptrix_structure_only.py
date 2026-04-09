import glob
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import wandb
from pytorch_lightning.loggers import WandbLogger

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from Bio import SeqIO
from pytorch_lightning.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score, classification_report, matthews_corrcoef, roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data, Dataset
from torch_geometric.nn import GATConv, global_mean_pool
from torchmetrics.classification import BinaryAccuracy, BinaryF1Score, BinaryMatthewsCorrCoef


# ==========================================================================================
# 1. CORE MODEL DEFINITIONS
# ==========================================================================================
class StructurePredictor(nn.Module):
    def __init__(self, num_labels: int, hidden_dim: int = 128, num_gnn_layers: int = 2):
        super().__init__()
        # Embed the 21 possible amino acids into a hidden dimension
        self.aa_embedding = nn.Embedding(21, hidden_dim)
        
        self.gnn_layers = nn.ModuleList([
            GATConv(hidden_dim, hidden_dim) for _ in range(num_gnn_layers)
        ])
        
        self.classifier = nn.Linear(hidden_dim, num_labels)

    def forward(self, peptide_graphs: Batch) -> torch.Tensor:
        node_features = self.aa_embedding(peptide_graphs.x)
        struct_embeds = node_features
        
        for gnn_layer in self.gnn_layers:
            struct_embeds = F.gelu(gnn_layer(struct_embeds, peptide_graphs.edge_index))
            
        # Pool node embeddings into a single graph embedding
        struct_rep = global_mean_pool(struct_embeds, peptide_graphs.batch)
        logits = self.classifier(struct_rep)
        return logits


# ==========================================================================================
# 2. DATA HANDLING (PDB DIRECTLY)
# ==========================================================================================
def parse_pdb_file(pdb_path: Path) -> np.ndarray:
    try:
        coords = []
        with open(pdb_path, "r") as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        return np.array(coords)
    except Exception as e:
        return np.array([])

def create_graph_from_coords(coords: np.ndarray) -> Data:
    num_residues = len(coords)
    rows, cols = [], []
    if num_residues > 1:
        from scipy.spatial.distance import pdist, squareform
        dist_matrix = squareform(pdist(coords))
        adj_matrix = dist_matrix < 8.0
        np.fill_diagonal(adj_matrix, 0)
        rows, cols = np.where(adj_matrix)
        
    return Data(
        x=torch.arange(num_residues) % 21,
        edge_index=torch.tensor(np.array([rows, cols]), dtype=torch.long),
    )

class StructureDataset(Dataset):
    def __init__(self, samples: List[Dict], label_map: Dict[str, int], pdb_dir: Path):
        self.samples = samples
        self.label_map = label_map
        self.pdb_dir = pdb_dir

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        seq_index = sample["seq_index"]
        pdb_file = self.pdb_dir / f"seq{seq_index}.pdb"

        if not pdb_file.exists(): return None
        coords = parse_pdb_file(pdb_file)
        if coords.shape[0] != len(sample["sequence"]): return None

        graph = create_graph_from_coords(coords)
        label_vector = torch.zeros(len(self.label_map))
        for label in sample["labels"]:
            if label in self.label_map:
                label_vector[self.label_map[label]] = 1
                
        return {
            "id": sample["id"],
            "graph": graph,
            "labels": label_vector,
        }

def safe_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch: return None
    
    graphs = [item["graph"] for item in batch]
    labels = torch.stack([item["labels"] for item in batch])
    ids = [item["id"] for item in batch]
    return {
        "ids": ids,
        "graphs": Batch.from_data_list(graphs),
        "labels": labels,
    }

class StructureDataModule(pl.LightningDataModule):
    def __init__(self, data_dir: Path, pdb_dir: Path, batch_size: int = 4, num_workers: int = 4):
        super().__init__()
        self.data_dir = data_dir
        self.pdb_dir = pdb_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: Optional[str] = None):
        all_peptides, self.label_map = self._load_data(self.data_dir)
        if not all_peptides:
            self.train_dataset = None
            return
            
        self.num_labels = len(self.label_map)

        y_labels = [str(sample["labels"]) for sample in all_peptides]

        train_val, self.test_peptides, y_train_val, _ = train_test_split(
            all_peptides, 
            y_labels, 
            test_size=0.2, 
            stratify=y_labels, 
            random_state=42
        )

        train, val = train_test_split(
            train_val, 
            test_size=0.125, 
            stratify=y_train_val, 
            random_state=42
        )
        
        self.train_dataset = StructureDataset(train, self.label_map, self.pdb_dir)
        self.val_dataset = StructureDataset(val, self.label_map, self.pdb_dir)
        self.test_dataset = StructureDataset(self.test_peptides, self.label_map, self.pdb_dir)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=safe_collate_fn, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, collate_fn=safe_collate_fn, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, collate_fn=safe_collate_fn, num_workers=self.num_workers)

    def _load_data(self, root_dir):
        data_samples, unique_labels = [], set()
        for f_path in glob.glob(os.path.join(root_dir, "seqs.fasta")):
            class_path = os.path.join(root_dir, "classes.txt")
            if not os.path.exists(class_path): continue
            
            with open(class_path) as handle:
                class_lines = handle.read().strip().split("\n")
            fasta_sequences = list(SeqIO.parse(f_path, "fasta"))
            
            if len(fasta_sequences) != len(class_lines): continue
            
            for i, (record, class_line) in enumerate(zip(fasta_sequences, class_lines)):
                labels = [label.strip() for label in class_line.strip().split(",") if label.strip()]
                peptide_id = record.id.strip()
                if not labels or not peptide_id: continue
                
                unique_labels.update(labels)
                data_samples.append({
                    "id": peptide_id,
                    "sequence": str(record.seq),
                    "labels": labels,
                    "seq_index": i + 1,
                })
        return data_samples, {label: i for i, label in enumerate(sorted(list(unique_labels)))}


# ==========================================================================================
# 3. PYTORCH LIGHTNING SYSTEM
# ==========================================================================================
class StructureLightning(pl.LightningModule):
    def __init__(self, num_labels, label_map, learning_rate=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.label_map = label_map
        self.model = StructurePredictor(num_labels)
        self.criterion = nn.BCEWithLogitsLoss()

        self.train_acc = BinaryAccuracy()
        self.val_acc = BinaryAccuracy()
        self.val_f1 = BinaryF1Score()
        self.val_mcc = BinaryMatthewsCorrCoef()

    def forward(self, graphs):
        return self.model(graphs)

    def training_step(self, batch, batch_idx):
        if batch is None: return None
        graphs = batch["graphs"].to(self.device)
        labels = batch["labels"].to(self.device)
        logits = self(graphs)
        loss = self.criterion(logits, labels)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=graphs.num_graphs)
        self.log("train_acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if batch is None: return None
        graphs = batch["graphs"].to(self.device)
        labels = batch["labels"].to(self.device)
        logits = self(graphs)
        loss = self.criterion(logits, labels)

        preds = torch.sigmoid(logits)
        self.val_acc(preds, labels)
        self.val_f1(preds, labels)
        self.val_mcc(preds, labels)

        self.log("val_loss", loss, on_epoch=True, prog_bar=True, batch_size=graphs.num_graphs)
        self.log("val_acc", self.val_acc, on_epoch=True, prog_bar=True)
        self.log("val_f1", self.val_f1, on_epoch=True, prog_bar=True)
        self.log("val_mcc", self.val_mcc, on_epoch=True, prog_bar=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        if batch is None: return None
        graphs = batch["graphs"].to(self.device)
        logits = self(graphs)
        return {"preds": torch.sigmoid(logits), "labels": batch["labels"]}

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)


# ==========================================================================================
# 4. MAIN SCRIPT
# ==========================================================================================
if __name__ == "__main__":
    torch.set_float32_matmul_precision("medium")
    pl.seed_everything(42, workers=True)

    PARENT_DATA_DIR = Path("./Subset")
    PDB_SOURCE_DIR = Path("./Structures")
    OUTPUT_DIR = Path("./UpdatedFiguresInitial_StructureOnly")
    NUM_EPOCHS = 10
    BATCH_SIZE = 16
    NUM_WORKERS = 16
    TOOL_NAME = "GAT"

    sub_datasets = sorted([d for d in PARENT_DATA_DIR.iterdir() if d.is_dir()])
    all_reports_df = []

    for sub_dataset_path in sub_datasets:
        sub_dataset_name = sub_dataset_path.name
        if sub_dataset_name != "nep_neuropipred":
            continue
        print(f"\n--- 🏗️ Processing Structure-Only: {sub_dataset_name} ---")
        start_time_train = time.time()

        dataset_pdb_dir = PDB_SOURCE_DIR / sub_dataset_name
        datamodule = StructureDataModule(data_dir=sub_dataset_path, pdb_dir=dataset_pdb_dir, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
        datamodule.setup()
        if not datamodule.train_dataset: continue

        model = StructureLightning(num_labels=datamodule.num_labels, label_map=datamodule.label_map)
        checkpoint_callback = ModelCheckpoint(dirpath=OUTPUT_DIR / "models" / sub_dataset_name, filename="best-model", save_top_k=1, monitor="val_loss", mode="min")

        train_logger = WandbLogger(
            project="PepTriX-paper-benchmark-power", # Common project for all tools
            settings=wandb.Settings(x_stats_sampling_interval=1.0),
            name=f"{TOOL_NAME}_{sub_dataset_name}_train_epochs_{NUM_EPOCHS}",
            group=sub_dataset_name, # Groups train/test visually in UI
            job_type="train",
            config={
                "tool_name": TOOL_NAME,
                "dataset_name": sub_dataset_name,
                "epochs": NUM_EPOCHS,
                "batch_size": BATCH_SIZE,
            }
        )
        
        trainer = pl.Trainer(accelerator="auto", devices="auto", max_epochs=NUM_EPOCHS, callbacks=[checkpoint_callback], default_root_dir=OUTPUT_DIR / "logs", logger=train_logger)
        trainer.fit(model, datamodule)
        final_time_train = time.time()
        wandb.log({"run_time": str(final_time_train - start_time_train)})
        wandb.finish()
        start_time_test = time.time()

        best_model_path = checkpoint_callback.best_model_path
        best_model_for_eval = StructureLightning.load_from_checkpoint(best_model_path, map_location=torch.device("cuda")) if best_model_path else model

        test_logger = WandbLogger(
            project="PepTriX-paper-benchmark-power",
            settings=wandb.Settings(x_stats_sampling_interval=1.0),
            name=f"{TOOL_NAME}_{sub_dataset_name}_test_epochs_{NUM_EPOCHS}",
            group=sub_dataset_name, 
            job_type="test",
            config={
                "tool_name": TOOL_NAME,
                "dataset_name": sub_dataset_name,
                "phase": "inference",
                "epochs": NUM_EPOCHS,
                "batch_size": BATCH_SIZE
            }
        )

        cpu_trainer = pl.Trainer(accelerator="gpu", devices=1, logger=test_logger)
        test_outputs = cpu_trainer.predict(best_model_for_eval, datamodule.test_dataloader())
        final_time_test = time.time()
        
        if test_outputs and any(test_outputs):
            all_preds = torch.cat([x["preds"] for x in test_outputs if x is not None]).cpu().numpy()
            all_true = torch.cat([x["labels"] for x in test_outputs if x is not None]).cpu().numpy()
            binary_preds = (all_preds > 0.5).astype(int)

            report_dict = classification_report(all_true, binary_preds, target_names=list(datamodule.label_map.keys()), output_dict=True, zero_division=0)
            report_df = pd.DataFrame(report_dict).transpose().reset_index().rename(columns={"index": "class"})
            report_df["dataset"] = sub_dataset_name
            all_reports_df.append(report_df)

            test_acc = accuracy_score(all_true.flatten(), binary_preds.flatten())
            test_mcc = matthews_corrcoef(all_true.flatten(), binary_preds.flatten())
            test_roc_auc = roc_auc_score(all_true, all_preds, average="macro")
            test_pr_auc = average_precision_score(all_true, all_preds, average="macro")
            

            wandb.log({
                "acc": test_acc,
                "mcc": test_mcc,
                "pr_auc_macro": test_pr_auc,
                "f1_macro": f1_score(all_true.flatten(), binary_preds.flatten(), average="macro"),
                "roc_auc_macro": test_roc_auc,
                "run_time": final_time_test - start_time_test
            })

        
        wandb.finish()

    if all_reports_df:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        final_report = pd.concat(all_reports_df)
        final_report.to_csv(OUTPUT_DIR / "structure_classification_reports.csv", index=False)
        print("✅ Structure-only script complete.")