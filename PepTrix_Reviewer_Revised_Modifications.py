import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, MessagePassing
from torch_geometric.data import Data, Batch, Dataset
from torch.utils.data import DataLoader
from transformers import EsmModel, AutoTokenizer
from typing import Tuple, Optional, List, Dict
import numpy as np
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from Bio import SeqIO
from itertools import combinations
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, accuracy_score, hamming_loss
from tqdm import tqdm

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

# ==========================================================================================
# 1. CORE MODEL DEFINITIONS (Unchanged)
# ==========================================================================================
class WeightedGCNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, num_edges):
        super(WeightedGCNConv, self).__init__(aggr='add'); self.lin = nn.Linear(in_channels, out_channels); self.edge_weights = nn.Parameter(torch.ones(num_edges))
    def forward(self, x, edge_index): return self.propagate(edge_index, x=x)
    def message(self, x_j, edge_index): return self.edge_weights.view(-1, 1) * x_j
    def update(self, aggr_out): return self.lin(aggr_out)

class ContrastiveCoAttentionBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__(); self.seq_to_struct_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True); self.struct_to_seq_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True); self.ffn = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim)); self.norm1, self.norm2, self.norm3, self.norm4 = [nn.LayerNorm(embed_dim) for _ in range(4)]
    def forward(self, seq_embeds: torch.Tensor, struct_embeds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        struct_aware_seq, s2s_attn_weights = self.seq_to_struct_attn(query=seq_embeds, key=struct_embeds, value=struct_embeds); seq_embeds = self.norm1(seq_embeds + struct_aware_seq); seq_aware_struct, s2q_attn_weights = self.struct_to_seq_attn(query=struct_embeds, key=seq_embeds, value=seq_embeds); struct_embeds = self.norm2(struct_embeds + seq_aware_struct); seq_embeds = self.norm3(seq_embeds + self.ffn(seq_embeds)); struct_embeds = self.norm4(struct_embeds + self.ffn(struct_embeds)); return seq_embeds, struct_embeds, s2s_attn_weights, s2q_attn_weights

class LabelGraphInfusedDecoder(nn.Module):
    def __init__(self, in_features: int, num_labels: int, label_graph_edge_index: torch.Tensor):
        super().__init__(); self.num_labels = num_labels; self.register_buffer('label_graph_edge_index', label_graph_edge_index); self.initial_projection = nn.Linear(in_features, num_labels)
        num_edges = label_graph_edge_index.shape[1]
        if num_edges > 0: self.gcn = WeightedGCNConv(in_channels=1, out_channels=1, num_edges=num_edges)
        else: self.gcn = None
    def forward(self, fused_rep: torch.Tensor) -> torch.Tensor:
        initial_logits = self.initial_projection(fused_rep)
        if self.gcn is None or self.label_graph_edge_index.shape[1] == 0: return initial_logits
        x_label_graph = initial_logits.t().unsqueeze(-1)
        refined_logits_list = [self.gcn(x_label_graph[:, i, :], self.label_graph_edge_index) for i in range(x_label_graph.shape[1])]
        refined_logits = torch.cat(refined_logits_list, dim=1).squeeze(-1).t(); return initial_logits + refined_logits

class IMPeT(nn.Module):
    def __init__(self, num_labels: int, label_graph_edge_index: torch.Tensor, esm_model_name: str="facebook/esm2_t33_650M_UR50D", num_co_attention_blocks: int=2, num_heads: int=4, fine_tune_esm: bool=False):
        super().__init__(); self.sequence_encoder = EsmModel.from_pretrained(esm_model_name); self.fine_tune_esm = fine_tune_esm
        if not self.fine_tune_esm:
            for param in self.sequence_encoder.parameters(): param.requires_grad = False
        self.esm_embed_dim = self.sequence_encoder.config.hidden_size; self.aa_embedding = nn.Embedding(21, self.esm_embed_dim); self.gnn_layers = nn.ModuleList([GATConv(self.esm_embed_dim, self.esm_embed_dim) for _ in range(2)]); self.co_attention_blocks = nn.ModuleList([ContrastiveCoAttentionBlock(embed_dim=self.esm_embed_dim, num_heads=num_heads) for _ in range(num_co_attention_blocks)]); self.seq_proj = nn.Linear(self.esm_embed_dim, 128); self.struct_proj = nn.Linear(self.esm_embed_dim, 128); self.decoder = LabelGraphInfusedDecoder(self.esm_embed_dim * 2, num_labels, label_graph_edge_index)
    def forward(self, seq_tokens: dict, peptide_graphs: Batch, return_attention: bool=False, occluded_indices=None):
        if self.fine_tune_esm: seq_embeds = self.sequence_encoder(**seq_tokens).last_hidden_state
        else:
            with torch.no_grad(): seq_embeds = self.sequence_encoder(**seq_tokens).last_hidden_state
        node_features = self.aa_embedding(peptide_graphs.x); struct_embeds = node_features
        for gnn_layer in self.gnn_layers: struct_embeds = F.gelu(gnn_layer(struct_embeds, peptide_graphs.edge_index))
        if occluded_indices is not None: struct_embeds[occluded_indices] = 0.0
        num_nodes_per_graph = [torch.sum(peptide_graphs.batch == i) for i in range(peptide_graphs.num_graphs)]; struct_embeds_padded = torch.nn.utils.rnn.pad_sequence(torch.split(struct_embeds, num_nodes_per_graph), batch_first=True)
        s2s_attns = []
        for block in self.co_attention_blocks:
            seq_embeds, struct_embeds_padded, s2s_w, _ = block(seq_embeds, struct_embeds_padded)
            if return_attention: s2s_attns.append(s2s_w.detach().cpu())
        seq_rep = seq_embeds[:, 0, :]; unpadded_struct_embeds = struct_embeds_padded.reshape(-1, struct_embeds_padded.shape[-1])[:struct_embeds.shape[0]]; struct_rep = global_mean_pool(unpadded_struct_embeds, peptide_graphs.batch); fused_rep = torch.cat([seq_rep, struct_rep], dim=-1); final_logits = self.decoder(fused_rep)
        contrastive_seq_rep = F.normalize(self.seq_proj(seq_rep), p=2, dim=1); contrastive_struct_rep = F.normalize(self.struct_proj(struct_rep), p=2, dim=1)
        output = {"logits": final_logits, "contrastive_seq_rep": contrastive_seq_rep, "contrastive_struct_rep": contrastive_struct_rep}
        if return_attention: output["seq_to_struct_attention"] = s2s_attns
        return output

# ==========================================================================================
# 2. DATA HANDLING 
# ==========================================================================================
def parse_pdb_file(pdb_path: Path) -> np.ndarray:
    try:
        coords = []
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith("ATOM") and line[12:16].strip() == "CA": coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        return np.array(coords)
    except Exception as e:
        print(f"\n   ❌ Error parsing PDB file '{pdb_path.name}': {e}"); return np.array([])

def create_graph_from_coords(coords: np.ndarray) -> Data:
    num_residues = len(coords); rows, cols = [], []
    if num_residues > 1:
        from scipy.spatial.distance import pdist, squareform
        dist_matrix = squareform(pdist(coords)); adj_matrix = dist_matrix < 8.0; np.fill_diagonal(adj_matrix, 0); rows, cols = np.where(adj_matrix)
    return Data(x=torch.arange(num_residues) % 21, edge_index=torch.tensor(np.array([rows, cols]), dtype=torch.long))

class PeptideDataset(Dataset):
    def __init__(self, samples: List[Dict], label_map: Dict[str, int], pdb_dir: Path):
        self.samples = samples; self.label_map = label_map; self.pdb_dir = pdb_dir
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        sample = self.samples[idx]; peptide_id = sample['id']; sequence = sample['sequence']; seq_index = sample['seq_index']
        pdb_file = self.pdb_dir / f"seq{seq_index}.pdb"
        if not pdb_file.exists(): return None
        coords = parse_pdb_file(pdb_file)
        if coords.shape[0] != len(sequence): return None 
        graph = create_graph_from_coords(coords); label_vector = torch.zeros(len(self.label_map))
        for label in sample['labels']:
            if label in self.label_map: label_vector[self.label_map[label]] = 1
        return {'id': peptide_id, 'sequence': sequence, 'graph': graph, 'labels': label_vector, 'seq_index': seq_index}

def collate_fn(batch):
    sequences = [item['sequence'] for item in batch]; graphs = [item['graph'] for item in batch]; labels = torch.stack([item['labels'] for item in batch]); ids = [item['id'] for item in batch]; seq_indices = [item['seq_index'] for item in batch]
    return {'ids': ids, 'sequences': sequences, 'graphs': Batch.from_data_list(graphs), 'labels': labels, 'seq_indices': seq_indices}

def safe_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch: return None
    return collate_fn(batch)

# Updated to accept explicit splits for Cross-Validation
class PeptideDataModule(pl.LightningDataModule):
    def __init__(self, train_samples, val_samples, test_samples, label_map, num_labels, label_graph_edge_index, pdb_dir: Path, tokenizer, batch_size: int = 4, num_workers: int = 4):
        super().__init__(); self.train_samples = train_samples; self.val_samples = val_samples; self.test_samples = test_samples
        self.label_map = label_map; self.num_labels = num_labels; self.label_graph_edge_index = label_graph_edge_index
        self.pdb_dir = pdb_dir; self.tokenizer = tokenizer; self.batch_size = batch_size; self.num_workers = num_workers
    def setup(self, stage: Optional[str] = None):
        self.train_dataset = PeptideDataset(self.train_samples, self.label_map, self.pdb_dir)
        self.val_dataset = PeptideDataset(self.val_samples, self.label_map, self.pdb_dir)
        self.test_dataset = PeptideDataset(self.test_samples, self.label_map, self.pdb_dir)
    def train_dataloader(self): return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=safe_collate_fn, num_workers=self.num_workers)
    def val_dataloader(self): return DataLoader(self.val_dataset, batch_size=self.batch_size, collate_fn=safe_collate_fn, num_workers=self.num_workers)
    def test_dataloader(self): return DataLoader(self.test_dataset, batch_size=self.batch_size, collate_fn=safe_collate_fn, num_workers=self.num_workers)

def load_all_data(root_dir):
    data_samples, unique_labels = [], set()
    for f_path in glob.glob(os.path.join(root_dir, "seqs.fasta")):
        class_path = os.path.join(root_dir, "classes.txt")
        if not os.path.exists(class_path): continue
        try:
            with open(class_path) as handle: class_lines = handle.read().strip().split('\n')
            fasta_sequences = list(SeqIO.parse(f_path, "fasta"))
            for i, (record, class_line) in enumerate(zip(fasta_sequences, class_lines)):
                labels = [label.strip() for label in class_line.strip().split(',') if label.strip()]; peptide_id = record.id.strip()
                unique_labels.update(labels); data_samples.append({"id": peptide_id, "sequence": str(record.seq), "labels": labels, "seq_index": i + 1})
        except Exception as e: print(f"   - Error processing {root_dir}: {e}")
    label_map = {label: i for i, label in enumerate(sorted(list(unique_labels)))}
    return data_samples, label_map

def create_label_graph(data_samples, label_map):
    edges = set()
    for sample in data_samples:
        if len(sample["labels"]) > 1:
            for label_a, label_b in combinations(sample["labels"], 2):
                idx_a, idx_b = label_map[label_a], label_map[label_b]; edges.add(tuple(sorted((idx_a, idx_b))))
    if not edges: return torch.empty((2, 0), dtype=torch.long)
    edge_list = list(edges); source_nodes, target_nodes = [e[0] for e in edge_list], [e[1] for e in edge_list]
    return torch.tensor([source_nodes + target_nodes, target_nodes + source_nodes], dtype=torch.long)

# ==========================================================================================
# 3. PYTORCH LIGHTNING SYSTEM
# ==========================================================================================
class IMPeTLightning(pl.LightningModule):
    def __init__(self, num_labels, label_graph_edge_index, label_map, learning_rate=1e-5):
        super().__init__(); self.save_hyperparameters(); self.learning_rate = learning_rate; self.label_map = label_map
        self.model = IMPeT(num_labels, label_graph_edge_index, fine_tune_esm=True)
        self.classification_criterion = nn.BCEWithLogitsLoss()
    def forward(self, seq_tokens, graphs, return_attention=False, occluded_indices=None):
        return self.model(seq_tokens, graphs, return_attention, occluded_indices)
    def training_step(self, batch, batch_idx):
        if batch is None: return None
        tokens = tokenizer(batch['sequences'], return_tensors="pt", padding=True, truncation=True, max_length=1022).to(self.device)
        graphs = batch['graphs'].to(self.device); labels = batch['labels'].to(self.device)
        output = self(tokens, graphs); class_loss = self.classification_criterion(output['logits'], labels); cont_loss = contrastive_loss(output['contrastive_seq_rep'], output['contrastive_struct_rep'])
        loss = class_loss + 0.1 * cont_loss
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=len(batch['sequences']))
        return loss
    def validation_step(self, batch, batch_idx):
        if batch is None: return None
        tokens = tokenizer(batch['sequences'], return_tensors="pt", padding=True, truncation=True, max_length=1022).to(self.device)
        graphs = batch['graphs'].to(self.device); labels = batch['labels'].to(self.device)
        output = self(tokens, graphs); loss = self.classification_criterion(output['logits'], labels)
        self.log('val_loss', loss, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=len(batch['sequences']))
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        if batch is None: return None
        tokens = tokenizer(batch['sequences'], return_tensors="pt", padding=True, truncation=True, max_length=1022).to(self.device)
        graphs = batch['graphs'].to(self.device)
        output = self(tokens, graphs)
        return {'preds': torch.sigmoid(output['logits']), 'labels': batch['labels']}
    def configure_optimizers(self): return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)

def contrastive_loss(seq_reps, struct_reps, temperature=0.07):
    logits = (seq_reps @ struct_reps.T) / temperature; labels = torch.arange(len(seq_reps), device=seq_reps.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

# ==========================================================================================
# 4. INTERPRETABILITY SUITE & HELPERS (Including Perturbation Validation)
# ==========================================================================================
def validate_attention_with_perturbation(model, tokenizer, peptide, target_class_idx, pdb_dir, output_dir):
    """
    Validates that regions heavily attended to by the model actually drive the prediction.
    It does this by masking the Top-K attended structural nodes vs the Bottom-K attended 
    structural nodes and measuring the drop in prediction probability.
    """
    seq = peptide['sequence']
    with torch.no_grad():
        pdb_file = pdb_dir / f"seq{peptide['seq_index']}.pdb"; coords = parse_pdb_file(pdb_file)
        if coords.shape[0] != len(seq): return
        
        # 1. Get baseline and attention weights
        graph = Batch.from_data_list([create_graph_from_coords(coords)]).to(model.device)
        tokens = tokenizer([seq], return_tensors='pt', padding=True, truncation=True, max_length=1022).to(model.device)
        output = model(tokens, graph, return_attention=True)
        baseline_prob = torch.sigmoid(output['logits'])[0, target_class_idx].item()
        
        # Average attention across heads in the last layer 
        # (Shape: [Batch, Seq_len, Struct_len])
        attn_weights = output['seq_to_struct_attention'][-1].squeeze(0).cpu().numpy()
        # Exclude special tokens (CLS, EOS) from sequence dimension to align with structure
        seq_len = len(seq)
        struct_attn = attn_weights[1:seq_len+1, :seq_len].mean(axis=0) # Mean attention per structural node
        
        # 2. Identify Top 15% and Bottom 15% attended residues
        k = max(1, int(len(seq) * 0.15))
        top_k_indices = np.argsort(struct_attn)[-k:].tolist()
        bottom_k_indices = np.argsort(struct_attn)[:k].tolist()
        
        # 3. Mask Top-K and measure drop
        top_occluded_prob = torch.sigmoid(model(tokens, graph, occluded_indices=top_k_indices)['logits'])[0, target_class_idx].item()
        top_drop = baseline_prob - top_occluded_prob
        
        # 4. Mask Bottom-K and measure drop
        bottom_occluded_prob = torch.sigmoid(model(tokens, graph, occluded_indices=bottom_k_indices)['logits'])[0, target_class_idx].item()
        bottom_drop = baseline_prob - bottom_occluded_prob

        # 5. Plot validation
        plt.figure(figsize=(8, 6))
        bars = plt.bar(['Top 15% Attended\n(Occluded)', 'Bottom 15% Attended\n(Occluded)'], [top_drop, bottom_drop], color=['#d62728', '#1f77b4'])
        plt.ylabel("Drop in Prediction Probability")
        plt.title(f"Perturbation Validation for {peptide['id']}\n(Baseline Prob: {baseline_prob:.3f})")
        plt.axhline(0, color='black', linewidth=0.8)
        
        # Add values on top of bars
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01 if yval > 0 else yval - 0.03, f'{yval:.3f}', ha='center', va='bottom' if yval > 0 else 'top', fontweight='bold')

        save_path = output_dir / f"{peptide['id']}_attention_perturbation.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight'); plt.close()
        print(f"     -> Saved perturbation validation plot to {save_path}")

def calculate_bootstrap_ci(data, n_bootstraps=1000, ci=95):
    """Calculates bootstrap confidence intervals."""
    bootstrapped_means = []
    for _ in range(n_bootstraps):
        sample = np.random.choice(data, size=len(data), replace=True)
        bootstrapped_means.append(np.mean(sample))
    lower = np.percentile(bootstrapped_means, (100 - ci) / 2)
    upper = np.percentile(bootstrapped_means, 100 - (100 - ci) / 2)
    return np.mean(data), lower, upper

# ==========================================================================================
# 5. MAIN SCRIPT WITH CROSS-VALIDATION
# ==========================================================================================
if __name__ == '__main__':
    torch.set_float32_matmul_precision('medium'); pl.seed_everything(42, workers=True)
    
    PARENT_DATA_DIR = Path("./Subset"); PDB_SOURCE_DIR = Path("./Structures"); OUTPUT_DIR = Path("./UpdatedFiguresInitial")
    NUM_EPOCHS = 30
    SEEDS = [42, 123, 456, 789, 1011]
    K_FOLDS = 5
    
    # [Dummy data creation logic omitted for brevity, assume it exists as in your original]

    tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    sub_datasets = sorted([d for d in PARENT_DATA_DIR.iterdir() if d.is_dir()])

    for sub_dataset_path in sub_datasets:
        sub_dataset_name = sub_dataset_path.name
        print(f"\n--- 🧬 Processing Sub-dataset: {sub_dataset_name} ---")
        dataset_pdb_dir = PDB_SOURCE_DIR / sub_dataset_name
        
        all_samples, label_map = load_all_data(sub_dataset_path)
        if not all_samples: continue
        num_labels = len(label_map)
        label_graph_edge_index = create_label_graph(all_samples, label_map)

        # Create stratification labels (string of joined classes)
        stratify_labels = [",".join(sorted(sample['labels'])) for sample in all_samples]
        
        all_accuracies = []
        
        # CROSS-VALIDATION LOOP
        for seed in SEEDS:
            print(f"\n🌱 Starting Seed: {seed}")
            pl.seed_everything(seed, workers=True)
            skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=seed)
            
            fold_accuracies = []
            for fold, (train_val_idx, test_idx) in enumerate(skf.split(all_samples, stratify_labels)):
                print(f"  👉 Fold {fold + 1}/{K_FOLDS}")
                
                # Split train_val into train and val (80/20 of the remaining data)
                train_val_samples = [all_samples[i] for i in train_val_idx]
                train_val_strats = [stratify_labels[i] for i in train_val_idx]
                
                # Safely split train/val
                try:
                    train_idx_inner, val_idx_inner = train_test_split(range(len(train_val_samples)), test_size=0.2, stratify=train_val_strats, random_state=seed)
                except ValueError:
                    train_idx_inner, val_idx_inner = train_test_split(range(len(train_val_samples)), test_size=0.2, random_state=seed)

                train_samples = [train_val_samples[i] for i in train_idx_inner]
                val_samples = [train_val_samples[i] for i in val_idx_inner]
                test_samples = [all_samples[i] for i in test_idx]

                datamodule = PeptideDataModule(train_samples, val_samples, test_samples, label_map, num_labels, label_graph_edge_index, dataset_pdb_dir, tokenizer)
                datamodule.setup()

                model = IMPeTLightning(num_labels=num_labels, label_graph_edge_index=label_graph_edge_index, label_map=label_map)
                
                # Turn off verbose logging for inner folds to reduce noise
                trainer = pl.Trainer(accelerator='auto', devices='auto', max_epochs=NUM_EPOCHS, enable_checkpointing=False, logger=False, enable_progress_bar=False)
                trainer.fit(model, datamodule)
                
                cpu_trainer = pl.Trainer(accelerator='gpu', devices=1, logger=False, enable_progress_bar=False)
                test_outputs = cpu_trainer.predict(model, datamodule.test_dataloader())
                
                if test_outputs and any(test_outputs):
                    all_true = torch.cat([x['labels'] for x in test_outputs if x is not None]).cpu().numpy()
                    binary_preds = (torch.cat([x['preds'] for x in test_outputs if x is not None]).cpu().numpy() > 0.5).astype(int)
                    acc = accuracy_score(all_true, binary_preds)
                    fold_accuracies.append(acc)
                    all_accuracies.append(acc)
                    print(f"     Accuracy: {acc:.4f}")

        # BOOTSTRAP CI REPORTING
        mean_acc, lower_ci, upper_ci = calculate_bootstrap_ci(all_accuracies)
        print(f"\n📊 FINAL METRICS FOR {sub_dataset_name}:")
        print(f"   Accuracy over {len(SEEDS)} seeds & {K_FOLDS} folds: {mean_acc:.4f} [95% CI: {lower_ci:.4f} - {upper_ci:.4f}]")

        # PERTURBATION VALIDATION (Run once on the final trained model of the last fold)
        print(f"\n🔬 Running Perturbation Validation on final model...")
        model.eval()
        model.to('cuda' if torch.cuda.is_available() else 'cpu')
        test_loader = datamodule.test_dataloader()
        first_batch = next(iter(test_loader))
        
        if first_batch:
            val_output_dir = OUTPUT_DIR / "advanced_analysis" / sub_dataset_name
            val_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Find a positive candidate in the batch to test perturbation
            target_class_idx = list(label_map.values())[0] # Just testing the first class
            for i in range(len(first_batch['ids'])):
                peptide_dict = {'id': first_batch['ids'][i], 'sequence': first_batch['sequences'][i], 'seq_index': first_batch['seq_indices'][i]}
                validate_attention_with_perturbation(model, tokenizer, peptide_dict, target_class_idx, dataset_pdb_dir, val_output_dir)
                break # Run on just one representative example for visualization
