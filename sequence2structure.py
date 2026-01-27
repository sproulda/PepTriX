import os
import torch
from transformers import EsmForProteinFolding

# --- CONFIGURATION ---
MODEL_PATH = "facebook/esmfold_v1"
PARENT_DIR = "./Subset"   # folder containing subfolders with .fasta files
STRUCTURES_DIR = "Structures"          # root folder for outputs
os.makedirs(STRUCTURES_DIR, exist_ok=True)

# --- DEVICE SELECTION ---
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

dtype = torch.float16 if device.type == "cuda" else torch.float32
print(f"[INFO] Using device: {device}, dtype: {dtype}")

# --- LOAD MODEL ---
model = EsmForProteinFolding.from_pretrained(MODEL_PATH, torch_dtype=dtype)
model = model.eval().to(device)

# --- FASTA READER ---
def read_fasta_sequences(fasta_path):
    """Reads all sequences from a FASTA file."""
    sequences, current_seq = [], []
    with open(fasta_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_seq:
                    sequences.append("".join(current_seq))
                    current_seq = []
            else:
                current_seq.append(line)
        if current_seq:
            sequences.append("".join(current_seq))
    return sequences

# --- MAIN LOOP ---
for subdir, _, files in os.walk(PARENT_DIR):
    for fasta_file in files:
        if fasta_file.endswith(".fasta"):
            fasta_path = os.path.join(subdir, fasta_file)

            # dataset name = subfolder name
            dataset_name = os.path.basename(subdir)
            dataset_outdir = os.path.join(STRUCTURES_DIR, dataset_name)
            os.makedirs(dataset_outdir, exist_ok=True)

            # read sequences
            sequences = read_fasta_sequences(fasta_path)
            print(f"[INFO] Found {len(sequences)} sequence(s) in dataset '{dataset_name}'")

            # process each sequence
            for i, seq in enumerate(sequences, start=1):
                try:
                    with torch.no_grad():
                        pdb_str = model.infer_pdb(seq)

                    # save pdb
                    save_path = os.path.join(dataset_outdir, f"seq{i}.pdb")
                    with open(save_path, "w") as f:
                        f.write(pdb_str)

                    print(f"[✓] Saved: {save_path}")
                except Exception as e:
                    print(f"[❌] Failed for {dataset_name}, seq{i}: {e}")
