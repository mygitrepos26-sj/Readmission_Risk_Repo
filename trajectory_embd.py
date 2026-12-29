
# Load admissions file
df = pd.read_excel("final_admissions.xlsx")
# Drop admissions with LOS <= 2
df_filtered = df[df["LOS"] > 2].reset_index(drop=True)
# Save filtered file
df_filtered.to_excel("final_admissions1.xlsx", index=False)
print(f"Original admissions: {len(df)}")
print(f"Remaining admissions (LOS > 2): {len(df_filtered)}")

import pandas as pd
import numpy as np
import ast
import random

"""# Data Loading"""

emb_df = pd.read_excel("with_note_embedding/final-Q&A_based_Note_embeddings.xlsx")
adm_df = pd.read_excel("final_admissions.xlsx")

emb_df.head(5)

adm_df.head(5)

"""# Data Preprocessing"""

emb_df["embedding"] = emb_df["Embedding"].apply(ast.literal_eval)

EMB_DIM = len(emb_df["embedding"].iloc[0])
print(EMB_DIM)

emb_groups = emb_df.groupby("HADM_ID")

emb_groups.head(5)

def build_admission_sequence(hadm_id, emb_group, los, emb_dim):
   """
   Returns:
     embeddings: (T, D)
     deltas: (T,)
     mask: (T,)  -> 1 if observed, 0 if missing
   """
   day_to_emb = {
       row.DAY: np.array(row.embedding)
       for _, row in emb_group.iterrows()
   }
   embeddings = []
   deltas = []
   mask = []
   prev_day = None
   for day in range(1, los + 1):
       if day in day_to_emb:
           emb = day_to_emb[day]
           m = 1
       else:
           emb = np.zeros(emb_dim)
           m = 0
       if prev_day is None:
           delta = 0
       else:
           delta = day - prev_day
       embeddings.append(emb)
       deltas.append(delta)
       mask.append(m)
       if m == 1:
           prev_day = day
   return (
       np.stack(embeddings),
       np.array(deltas),
       np.array(mask)
   )

admission_data = {}
for _, row in adm_df.iterrows():
   hadm_id = row.HADM_ID
   los = int(row.LOS)
   if hadm_id not in emb_groups.groups:
       continue
   emb_group = emb_groups.get_group(hadm_id)
   emb, delta, mask = build_admission_sequence(
       hadm_id, emb_group, los, EMB_DIM
   )
   admission_data[hadm_id] = {
       "HADM_ID": hadm_id,
       "emb": emb,
       "delta": delta,
       "mask": mask
   }

len(admission_data.keys())

admission_data[199855]

"""# Train/Val Split"""

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

hadm_ids = list(admission_data.keys())
train_ids, val_ids = train_test_split(
   hadm_ids,
   test_size=0.2,
   random_state=42
)
train_data = {k: admission_data[k] for k in train_ids}
val_data   = {k: admission_data[k] for k in val_ids}
print(len(train_data), len(val_data))

class AdmissionTrainDataset(Dataset):
   def __init__(self, data, max_prefix=3):
       self.data = list(data.values())
       self.max_prefix = max_prefix
   def __len__(self):
       return len(self.data)
   def __getitem__(self, idx):
       item = self.data[idx]
       emb = torch.tensor(item["emb"], dtype=torch.float)
       delta = torch.tensor(item["delta"], dtype=torch.float)
       mask = torch.tensor(item["mask"], dtype=torch.float)
       T = emb.shape[0]
       max_k = min(self.max_prefix, T)
       # -----------------------------
       # CRITICAL FIX: mask-aware prefix
       # -----------------------------
       valid_idx = torch.where(mask == 1)[0]
       if len(valid_idx) == 0:
           raise RuntimeError("Admission has no valid observed days")
       # Case 1: at least one valid day occurs within max_prefix
       valid_within = valid_idx[valid_idx < max_k]
       if len(valid_within) > 0:
           last_valid_pos = valid_within.max().item()
           k = torch.randint(
               low=last_valid_pos + 1,
               high=max_k + 1,
               size=(1,)
           ).item()
       else:
           # Case 2: first valid day occurs after max_prefix
           # Extend prefix to include first valid observation
           first_valid_pos = valid_idx.min().item()
           k = first_valid_pos + 1
       prefix_emb = emb[:k]
       prefix_delta = delta[:k]
       prefix_mask = mask[:k]
       # FINAL SAFETY CHECK
       assert prefix_mask.sum() > 0, "Prefix is fully masked — this should never happen"
       return {
           "hadm_id": item["HADM_ID"],
           "full_emb": emb,
           "full_delta": delta,
           "full_mask": mask,
           "prefix_emb": prefix_emb,
           "prefix_delta": prefix_delta,
           "prefix_mask": prefix_mask,
       }

class AdmissionValDataset(Dataset):
   def __init__(self, data, prefix_len=2):
       self.data = list(data.values())
       self.prefix_len = prefix_len
   def __len__(self):
       return len(self.data)
   def __getitem__(self, idx):
       item = self.data[idx]
       emb = torch.tensor(item["emb"], dtype=torch.float)
       delta = torch.tensor(item["delta"], dtype=torch.float)
       mask = torch.tensor(item["mask"], dtype=torch.float)
       T = emb.shape[0]
       k = min(self.prefix_len, T)
       # -------- FIX: ensure prefix has ≥1 valid timestep --------
       if mask[:k].sum() == 0:
           valid_idx = torch.where(mask == 1)[0]
           if len(valid_idx) == 0:
               raise RuntimeError("Admission has no valid observed days")
           k = valid_idx.min().item() + 1
       prefix_emb = emb[:k]
       prefix_delta = delta[:k]
       prefix_mask = mask[:k]
       # Safety check (can remove later)
       assert prefix_mask.sum() > 0, "Validation prefix is fully masked"
       return {
           "hadm_id": item["HADM_ID"],
           "full_emb": emb,
           "full_delta": delta,
           "full_mask": mask,
           "prefix_emb": prefix_emb,
           "prefix_delta": prefix_delta,
           "prefix_mask": prefix_mask,
       }

def collate_fn(batch):
   def pad(key, padding_value=0.0):
       return pad_sequence(
           [b[key] for b in batch],
           batch_first=True,
           padding_value=padding_value
       )
   out = {
       "hadm_id": [b["hadm_id"] for b in batch],
       "full_emb": pad("full_emb", 0.0),
       "full_delta": pad("full_delta", 0.0),
       "full_mask": pad("full_mask", 0.0),
       "prefix_emb": pad("prefix_emb", 0.0),
       "prefix_delta": pad("prefix_delta", 0.0),
       "prefix_mask": pad("prefix_mask", 0.0),
   }
   # -------- sanity checks --------
   assert (out["full_mask"].sum(dim=1) > 0).all(), \
       "Found full sequence with all-masked timesteps"
   assert (out["prefix_mask"].sum(dim=1) > 0).all(), \
       "Found prefix with all-masked timesteps"
   return out

train_loader = DataLoader(
   AdmissionTrainDataset(train_data),
   batch_size=16,
   shuffle=True,
   collate_fn=collate_fn
)
val_loader = DataLoader(
   AdmissionValDataset(val_data),
   batch_size=16,
   shuffle=False,
   collate_fn=collate_fn
)

class TimeEmbedding(nn.Module):
   def __init__(self, dim):
       super().__init__()
       self.net = nn.Sequential(
           nn.Linear(1, dim),
           nn.ReLU(),
           nn.Linear(dim, dim)
       )
   def forward(self, delta):
       return self.net(delta.unsqueeze(-1))

class MaskEmbedding(nn.Module):
   def __init__(self, dim):
       super().__init__()
       self.emb = nn.Embedding(2, dim)
   def forward(self, mask):
       return self.emb(mask.long())

class TemporalTransformer(nn.Module):
   def __init__(self, dim, n_heads=4, n_layers=4):
       super().__init__()
       self.time_emb = TimeEmbedding(dim)
       self.mask_emb = MaskEmbedding(dim)
       encoder_layer = nn.TransformerEncoderLayer(
           d_model=dim,
           nhead=n_heads,
           batch_first=True
       )
       self.encoder = nn.TransformerEncoder(
           encoder_layer,
           num_layers=n_layers
       )
       self.query = nn.Parameter(torch.randn(dim))
   def forward(self, emb, delta, mask):
       """
       emb:   (B, T, D)
       delta: (B, T)
       mask:  (B, T)   with values {0,1}
       """
       x = emb + self.time_emb(delta) + self.mask_emb(mask)
       key_padding_mask = (mask == 0)
       h = self.encoder(
           x,
           src_key_padding_mask=key_padding_mask
       )  # (B, T, D)
       # -------- FIX: mask-aware attention pooling --------
       scores = torch.matmul(h, self.query)          # (B, T)
       scores = scores.masked_fill(mask == 0, -1e9)  # mask padded steps
       attn = torch.softmax(scores, dim=1)
       attn = attn * mask                             # zero out padded
       attn = attn / (attn.sum(dim=1, keepdim=True) + 1e-8)
       adm_emb = torch.sum(h * attn.unsqueeze(-1), dim=1)
       return adm_emb

"""# prefix-to-full Contrastive Loss"""

def contrastive_loss(x, y, temperature=0.1):
   """
   x, y: (B, D) embeddings
   """
   x = F.normalize(x, dim=1)
   y = F.normalize(y, dim=1)
   logits = torch.matmul(x, y.T) / temperature
   labels = torch.arange(x.size(0)).to(x.device)
   return F.cross_entropy(logits, labels)

"""# Implement Temporal Augmentation"""

def random_day_drop(emb, delta, mask, drop_prob=0.2, min_len=3):
   """
   emb:   (T, D)
   delta: (T,)
   mask:  (T,)  with values {0,1}
   """
   # Only keep originally valid (observed) days
   valid_indices = [i for i in range(len(mask)) if mask[i] == 1]
   if len(valid_indices) < min_len:
       # Extremely rare (LOS > 2), but safety first
       valid_indices = valid_indices
   keep_indices = []
   for i in valid_indices:
       if random.random() > drop_prob:
           keep_indices.append(i)
   # Enforce minimum length
   if len(keep_indices) < min_len:
       keep_indices = valid_indices[:min_len]
   emb_new = emb[keep_indices]
   delta_new = delta[keep_indices]
   # 🔑 CRITICAL FIX: augmented mask must be all ones
   mask_new = torch.ones(len(keep_indices), dtype=torch.float32, device=emb.device)
   return emb_new, delta_new, mask_new

def jitter_delta(delta, noise_std=0.1):
   noise = torch.randn_like(delta) * noise_std
   delta_new = delta + noise
   delta_new = torch.clamp(delta_new, min=0)
   return delta_new

def temporal_augment(batch, drop_prob=0.2, min_len=3):
   emb = batch["full_emb"]     # (B, T, D)
   delta = batch["full_delta"] # (B, T)
   mask = batch["full_mask"]   # (B, T)
   emb_aug, delta_aug, mask_aug = [], [], []
   B = emb.size(0)
   device = emb.device
   for i in range(B):
       e, d, m = random_day_drop(
           emb[i], delta[i], mask[i],
           drop_prob=drop_prob,
           min_len=min_len
       )
       # Optional but recommended
       d = jitter_delta(d)
       emb_aug.append(e)
       delta_aug.append(d)
       mask_aug.append(m)
   return emb_aug, delta_aug, mask_aug

def pad_augmented(emb_list, delta_list, mask_list):
   emb_pad = pad_sequence(emb_list, batch_first=True, padding_value=0.0)
   delta_pad = pad_sequence(delta_list, batch_first=True, padding_value=0.0)
   mask_pad = pad_sequence(mask_list, batch_first=True, padding_value=0.0)
   return emb_pad, delta_pad, mask_pad

"""# Model traning"""

device = "cuda" if torch.cuda.is_available() else "cpu"
model = TemporalTransformer(dim=EMB_DIM).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 5
lambda_aug = 0.2
best_val_loss = float("inf")
best_epoch = -1
checkpoint_path = "best_temporal_transformer.pt"

for epoch in range(1, num_epochs + 1):
   # =========================
   # Training
   # =========================
   model.train()
   train_loss_total = 0.0
   train_pf_total = 0.0
   train_aug_total = 0.0
   train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]")
   for batch in train_bar:
       for k in batch:
           if k != "hadm_id":
               batch[k] = batch[k].to(device)
       # ----- Prefix–Full loss -----
       e_full = model(
           batch["full_emb"],
           batch["full_delta"],
           batch["full_mask"]
       )
       e_prefix = model(
           batch["prefix_emb"],
           batch["prefix_delta"],
           batch["prefix_mask"]
       )
       loss_pf = contrastive_loss(e_prefix, e_full)
       # ----- Temporal augmentation loss -----
       emb_aug1, delta_aug1, mask_aug1 = temporal_augment(batch)
       emb_aug2, delta_aug2, mask_aug2 = temporal_augment(batch)
       emb_aug1, delta_aug1, mask_aug1 = pad_augmented(
           emb_aug1, delta_aug1, mask_aug1
       )
       emb_aug2, delta_aug2, mask_aug2 = pad_augmented(
           emb_aug2, delta_aug2, mask_aug2
       )
       emb_aug1 = emb_aug1.to(device)
       delta_aug1 = delta_aug1.to(device)
       mask_aug1 = mask_aug1.to(device)
       emb_aug2 = emb_aug2.to(device)
       delta_aug2 = delta_aug2.to(device)
       mask_aug2 = mask_aug2.to(device)
       e_aug1 = model(emb_aug1, delta_aug1, mask_aug1)
       e_aug2 = model(emb_aug2, delta_aug2, mask_aug2)
       loss_aug = contrastive_loss(e_aug1, e_aug2)
       # ----- Total loss -----
       loss = loss_pf + lambda_aug * loss_aug
       optimizer.zero_grad()
       loss.backward()
       torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
       optimizer.step()
       train_loss_total += loss.item()
       train_pf_total += loss_pf.item()
       train_aug_total += loss_aug.item()
       train_bar.set_postfix({
           "loss": f"{loss.item():.4f}",
           "pf": f"{loss_pf.item():.4f}",
           "aug": f"{loss_aug.item():.4f}"
       })
   avg_train_loss = train_loss_total / len(train_loader)
   avg_train_pf = train_pf_total / len(train_loader)
   avg_train_aug = train_aug_total / len(train_loader)
   # =========================
   # Validation
   # =========================
   model.eval()
   val_loss_total = 0.0
   with torch.no_grad():
       for batch in val_loader:
           for k in batch:
               if k != "hadm_id":
                   batch[k] = batch[k].to(device)
           e_full = model(
               batch["full_emb"],
               batch["full_delta"],
               batch["full_mask"]
           )
           e_prefix = model(
               batch["prefix_emb"],
               batch["prefix_delta"],
               batch["prefix_mask"]
           )
           loss_val = contrastive_loss(e_prefix, e_full)
           val_loss_total += loss_val.item()
   avg_val_loss = val_loss_total / len(val_loader)
   # =========================
   # Save best checkpoint
   # =========================
   if avg_val_loss < best_val_loss:
       best_val_loss = avg_val_loss
       best_epoch = epoch
       torch.save(
           {
               "epoch": epoch,
               "model_state_dict": model.state_dict(),
               "optimizer_state_dict": optimizer.state_dict(),
               "val_loss": avg_val_loss,
           },
           checkpoint_path
       )
       print(f" Best model saved at epoch {epoch} (Val Loss = {avg_val_loss:.4f})")
   # =========================
   # Epoch summary
   # =========================
   print(
       f"\nEpoch {epoch}/{num_epochs} Summary\n"
       f"  Train Loss       : {avg_train_loss:.4f}\n"
       f"    ├─ Prefix–Full : {avg_train_pf:.4f}\n"
       f"    └─ Augmentation: {avg_train_aug:.4f}\n"
       f"  Val Loss         : {avg_val_loss:.4f}\n"
       f"{'-'*60}"
   )
print(
   f"\nTraining completed.\n"
   f"Best model from epoch {best_epoch} "
   f"with validation loss {best_val_loss:.4f}"
)

"""# Test"""

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TemporalTransformer(
   dim=EMB_DIM,
   n_heads=4,
   n_layers=4
).to(device)
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print(
   f"Loaded model from epoch {checkpoint['epoch']} "
   f"(val loss = {checkpoint['val_loss']:.4f})"
)

class AdmissionTestDataset(Dataset):
   def __init__(self, data, prefix_len=2):
       self.data = list(data.values())
       self.prefix_len = prefix_len
   def __len__(self):
       return len(self.data)
   def __getitem__(self, idx):
       item = self.data[idx]
       emb = torch.tensor(item["emb"], dtype=torch.float)
       delta = torch.tensor(item["delta"], dtype=torch.float)
       mask = torch.tensor(item["mask"], dtype=torch.float)
       T = emb.shape[0]
       k = min(self.prefix_len, T)
       # -------- FIX: ensure prefix has ≥1 valid timestep --------
       if mask[:k].sum() == 0:
           valid_idx = torch.where(mask == 1)[0]
           if len(valid_idx) == 0:
               raise RuntimeError("Admission has no valid observed days")
           k = valid_idx.min().item() + 1
       prefix_emb = emb[:k]
       prefix_delta = delta[:k]
       prefix_mask = mask[:k]
       # Safety check (can remove later)
       assert prefix_mask.sum() > 0, "Validation prefix is fully masked"
       return {
           "hadm_id": item["HADM_ID"],
           "full_emb": emb,
           "full_delta": delta,
           "full_mask": mask,
           "prefix_emb": prefix_emb,
           "prefix_delta": prefix_delta,
           "prefix_mask": prefix_mask,
       }

# def test_collate_fn(batch):
#    return {
#        "hadm_id": [b["hadm_id"] for b in batch],
#        "emb": pad_sequence([b["emb"] for b in batch], batch_first=True, padding_value=0.0),
#        "delta": pad_sequence([b["delta"] for b in batch], batch_first=True, padding_value=0.0),
#        "mask": pad_sequence([b["mask"] for b in batch], batch_first=True, padding_value=0.0),
#    }

def test_collate_fn(batch):
   def pad(key, padding_value=0.0):
       return pad_sequence(
           [b[key] for b in batch],
           batch_first=True,
           padding_value=padding_value
       )
   out = {
       "hadm_id": [b["hadm_id"] for b in batch],
       "full_emb": pad("full_emb", 0.0),
       "full_delta": pad("full_delta", 0.0),
       "full_mask": pad("full_mask", 0.0),
       "prefix_emb": pad("prefix_emb", 0.0),
       "prefix_delta": pad("prefix_delta", 0.0),
       "prefix_mask": pad("prefix_mask", 0.0),
   }
   return out

len(admission_data)

test_dataset = AdmissionTestDataset(admission_data)
test_loader = torch.utils.data.DataLoader(
   test_dataset,
   batch_size=32,
   shuffle=False,
   collate_fn=test_collate_fn
)

all_hadm_ids = []
all_full_embeddings = []
all_pref_embeddings = []
with torch.no_grad():
   for batch in tqdm(test_loader, desc="Test"):
       #print(batch)
       full_emb = batch["full_emb"].to(device)
       full_delta = batch["full_delta"].to(device)
       full_mask = batch["full_mask"].to(device)
       full_adm_emb = model(full_emb, full_delta, full_mask)  # (B, D)
       all_full_embeddings.append(full_adm_emb.cpu().numpy())
       pref_emb = batch["prefix_emb"].to(device)
       pref_delta = batch["prefix_delta"].to(device)
       pref_mask = batch["prefix_mask"].to(device)
       pref_adm_emb = model(pref_emb, pref_delta, pref_mask)  # (B, D)
       all_pref_embeddings.append(pref_adm_emb.cpu().numpy())
       all_hadm_ids.extend(batch["hadm_id"])
all_full_embeddings = np.vstack(all_full_embeddings)
all_pref_embeddings = np.vstack(all_pref_embeddings)

df_embeddings = pd.DataFrame({
   "HADM_ID": all_hadm_ids,
   "full_admission_embedding": all_full_embeddings.tolist()
})
df_embeddings.to_csv(
   "temporal_admission_embeddings.csv",
   index=False
)
print(f"Saved embeddings for {len(df_embeddings)} admissions.")

len(all_full_embeddings[0].tolist())

all_full_embeddings[0].tolist()

