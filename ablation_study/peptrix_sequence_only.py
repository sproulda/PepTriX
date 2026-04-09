import glob
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import wandb
from pytorch_lightning.loggers import WandbLogger

import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
from Bio import SeqIO
from pytorch_lightning.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score, classification_report, matthews_corrcoef, roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, EsmModel
from torchmetrics.classification import BinaryAccuracy, BinaryF1Score, BinaryMatthewsCorrCoef



# ==========================================================================================
# 1. CORE MODEL DEFINITIONS
# ==========================================================================================
class SequencePredictor(nn.Module):
    def __init__(self, num_labels: int, Tokenizer: str, fine_tune_esm: bool = False):
        super().__init__()
        self.sequence_encoder = EsmModel.from_pretrained(Tokenizer)
        self.fine_tune_esm = fine_tune_esm
        
        if not self.fine_tune_esm:
            for param in self.sequence_encoder.parameters():
                param.requires_grad = False
                
        self.esm_embed_dim = self.sequence_encoder.config.hidden_size
        self.classifier = nn.Linear(self.esm_embed_dim, num_labels)

    def forward(self, seq_tokens: dict) -> torch.Tensor:
        if self.fine_tune_esm:
            seq_embeds = self.sequence_encoder(**seq_tokens).last_hidden_state
        else:
            with torch.no_grad():
                seq_embeds = self.sequence_encoder(**seq_tokens).last_hidden_state
                
        # Use the first token [CLS] representation for classification
        seq_rep = seq_embeds[:, 0, :]
        logits = self.classifier(seq_rep)
        return logits


# ==========================================================================================
# 2. DATA HANDLING
# ==========================================================================================
class SequenceDataset(Dataset):
    def __init__(self, samples: List[Dict], label_map: Dict[str, int]):
        self.samples = samples
        self.label_map = label_map

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        label_vector = torch.zeros(len(self.label_map))
        for label in sample["labels"]:
            if label in self.label_map:
                label_vector[self.label_map[label]] = 1
                
        return {
            "id": sample["id"],
            "sequence": sample["sequence"],
            "labels": label_vector
        }

def collate_fn(batch):
    sequences = [item["sequence"] for item in batch]
    labels = torch.stack([item["labels"] for item in batch])
    ids = [item["id"] for item in batch]
    return {
        "ids": ids,
        "sequences": sequences,
        "labels": labels,
    }

class SequenceDataModule(pl.LightningDataModule):
    def __init__(self, data_dir: Path, tokenizer, batch_size: int = 4, num_workers: int = 4):
        super().__init__()
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: Optional[str] = None):
        all_peptides, self.label_map = self._load_data(self.data_dir)
        if not all_peptides:
            self.train_dataset = None
            return
            
        self.num_labels = len(self.label_map)
        y_labels = [str(sample["labels"]) for sample in all_peptides]

        train_val, self.test_peptides, y_train_val, _ = train_test_split(all_peptides, y_labels, test_size=0.2, random_state=42, stratify=y_labels)
        train, val = train_test_split(train_val, test_size=0.125, random_state=42, stratify=y_train_val)
        
        self.train_dataset = SequenceDataset(train, self.label_map)
        self.val_dataset = SequenceDataset(val, self.label_map)
        self.test_dataset = SequenceDataset(self.test_peptides, self.label_map)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, collate_fn=collate_fn, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, collate_fn=collate_fn, num_workers=self.num_workers)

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
                })
        return data_samples, {label: i for i, label in enumerate(sorted(list(unique_labels)))}


# ==========================================================================================
# 3. PYTORCH LIGHTNING SYSTEM
# ==========================================================================================
class SequenceLightning(pl.LightningModule):
    def __init__(self, num_labels, label_map, Tokenizer, learning_rate=1e-5):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.label_map = label_map
        self.model = SequencePredictor(num_labels, fine_tune_esm=True, Tokenizer=Tokenizer)
        self.criterion = nn.BCEWithLogitsLoss()

        self.train_acc = BinaryAccuracy()
        self.val_acc = BinaryAccuracy()
        self.val_f1 = BinaryF1Score()
        self.val_mcc = BinaryMatthewsCorrCoef()

    def forward(self, seq_tokens):
        return self.model(seq_tokens)

    def training_step(self, batch, batch_idx):
        tokens = tokenizer(batch["sequences"], return_tensors="pt", padding=True, truncation=True, max_length=1022).to(self.device)
        labels = batch["labels"].to(self.device)
        logits = self(tokens)
        loss = self.criterion(logits, labels)

        preds = torch.sigmoid(logits)
        self.train_acc(preds.flatten(), labels.flatten())

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=len(batch["sequences"]))

        self.log("train_acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        tokens = tokenizer(batch["sequences"], return_tensors="pt", padding=True, truncation=True, max_length=1022).to(self.device)
        labels = batch["labels"].to(self.device)
        logits = self(tokens)
        loss = self.criterion(logits, labels)

        preds = torch.sigmoid(logits)
        self.val_acc(preds.flatten(), labels.flatten())
        self.val_f1(preds.flatten(), labels.flatten())
        self.val_mcc(preds.flatten(), labels.flatten())

        self.log("val_acc", self.val_acc, on_epoch=True, prog_bar=True)
        self.log("val_f1", self.val_f1, on_epoch=True, prog_bar=True)
        self.log("val_mcc", self.val_mcc, on_epoch=True, prog_bar=True)

        self.log("val_loss", loss, on_epoch=True, prog_bar=True, batch_size=len(batch["sequences"]))

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        tokens = tokenizer(batch["sequences"], return_tensors="pt", padding=True, truncation=True, max_length=1022).to(self.device)
        logits = self(tokens)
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
    OUTPUT_DIR = Path("./UpdatedFiguresInitial_SequenceOnly")
    NUM_EPOCHS = 10
    BATCH_SIZE = 16
    NUM_WORKERS = 16
    TOOL_NAME = "ESM-2"
    TOKENIZER = "facebook/esm2_t33_650M_UR50D"

    if not PARENT_DATA_DIR.exists():
        (PARENT_DATA_DIR / "Antimicrobial_Peptides").mkdir(parents=True)
        with open(PARENT_DATA_DIR / "Antimicrobial_Peptides" / "seqs.fasta", "w") as f:
            f.write(">AMP_1\nGLWSKIKEVGKEAAKAAAKAAGKAALGAVSEAV\n>AMP_2\nRKSNLRRIKKGIHIIKKYG\n>AMP_3_inactive\nADEFGHILMNPQSTVWY\n")
        with open(PARENT_DATA_DIR / "Antimicrobial_Peptides" / "classes.txt", "w") as f:
            f.write("antimicrobial, hemolytic\nantimicrobial\ninactive\n")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    sub_datasets = sorted([d for d in PARENT_DATA_DIR.iterdir() if d.is_dir()])
    all_reports_df = []

    for sub_dataset_path in sub_datasets:
        sub_dataset_name = sub_dataset_path.name
        if sub_dataset_name != "nep_neuropipred":
            continue
        print(f"\n--- 🧬 Processing Sequence-Only: {sub_dataset_name} ---")
        start_time_train = time.time()
        datamodule = SequenceDataModule(
            data_dir=sub_dataset_path,
             tokenizer=tokenizer, 
             batch_size=BATCH_SIZE, 
             num_workers=NUM_WORKERS)
        datamodule.setup()
        if not datamodule.train_dataset: continue

        model = SequenceLightning(
            num_labels=datamodule.num_labels, 
            label_map=datamodule.label_map,
            Tokenizer=TOKENIZER)
        checkpoint_callback = ModelCheckpoint(
            dirpath=OUTPUT_DIR / "models" / sub_dataset_name, 
            filename="best-model", 
            save_top_k=1, 
            monitor="val_loss", 
            mode="min")
        
        train_logger = WandbLogger(
            project="<project-name>",
            settings=wandb.Settings(x_stats_sampling_interval=1.0),
            name=f"{TOOL_NAME}_{sub_dataset_name}_train_epochs_{NUM_EPOCHS}",
            group=sub_dataset_name, # Groups train/test visually in UI
            job_type="train",
            config={
                "tool_name": TOOL_NAME,
                "dataset_name": sub_dataset_name,
                "epochs": NUM_EPOCHS,
                "batch_size": BATCH_SIZE,
                "esm_model": TOKENIZER.split("_")[2]
            }
        )
        
        trainer = pl.Trainer(
            accelerator="auto", 
            devices="auto", 
            max_epochs=NUM_EPOCHS, 
            callbacks=[checkpoint_callback], 
            default_root_dir=OUTPUT_DIR / "logs", 
            logger=train_logger, 
            strategy='ddp_find_unused_parameters_true')
    
        print(f"   Fine-tuning model for {NUM_EPOCHS} epochs...")
        trainer.fit(model, datamodule)
        final_time_train = time.time()
        wandb.log({"run_time": final_time_train - start_time_train})
        wandb.finish()
        start_time_test = time.time()
        

        print("\n   Loading best model for final evaluation on test set...")

        best_model_path = checkpoint_callback.best_model_path
        if not best_model_path:
            print(
                "   No best model was saved. Evaluating last model. Results may be suboptimal."
            )
            best_model_for_eval = model
        else:
            best_model_for_eval = SequenceLightning.load_from_checkpoint(
                best_model_path, map_location=torch.device("cuda")
            )
        
        test_logger = WandbLogger(
            project="<project-name>",
            settings=wandb.Settings(x_stats_sampling_interval=1.0),
            name=f"{TOOL_NAME}_{sub_dataset_name}_test_epochs_{NUM_EPOCHS}",
            group=sub_dataset_name, 
            job_type="test",
            config={
                "tool_name": TOOL_NAME,
                "dataset_name": sub_dataset_name,
                "phase": "inference",
                "epochs": NUM_EPOCHS,
                "batch_size": BATCH_SIZE,
                "esm_model": TOKENIZER.split("_")[2]
            }
        )

        cpu_trainer = pl.Trainer(accelerator="gpu", devices=1, logger=test_logger)
        test_outputs = cpu_trainer.predict(best_model_for_eval, datamodule.test_dataloader())
        final_time_test = time.time()
        
        if test_outputs:
            all_preds = torch.cat([x["preds"] for x in test_outputs]).cpu().numpy()
            all_true = torch.cat([x["labels"] for x in test_outputs]).cpu().numpy()
            binary_preds = (all_preds > 0.5).astype(int)

            report_dict = classification_report(all_true, binary_preds, target_names=list(datamodule.label_map.keys()), output_dict=True, zero_division=0)
            report_df = pd.DataFrame(report_dict).transpose().reset_index().rename(columns={"index": "class"})
            report_df["dataset"] = sub_dataset_name
            all_reports_df.append(report_df)
            print(
                f"   📈 Evaluation complete. Accuracy (Subset): {accuracy_score(all_true, binary_preds):.4f}"
            )

            test_acc = accuracy_score(all_true.flatten(), binary_preds.flatten())
            test_mcc = matthews_corrcoef(all_true.flatten(), binary_preds.flatten())
            test_roc_auc = roc_auc_score(all_true, all_preds, average="macro")
            test_pr_auc = average_precision_score(all_true, all_preds, average="macro")
            
            wandb.log({
                "acc": test_acc,
                "mcc": test_mcc,
                "f1_macro": f1_score(all_true.flatten(), binary_preds.flatten(), average="macro"),
                "roc_auc_macro": test_roc_auc,
                "pr_auc_macro": test_pr_auc,
                "run_time": final_time_test - start_time_test
            })
        wandb.finish()

    if all_reports_df:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        final_report = pd.concat(all_reports_df)
        final_report.to_csv(OUTPUT_DIR / "sequence_classification_reports.csv", index=False)
        print("✅ Sequence-only script complete.")