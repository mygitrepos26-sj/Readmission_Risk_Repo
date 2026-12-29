

import pandas as pd
import numpy as np
from collections import defaultdict
import ast
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

"""# Config"""

# =========================
# CONFIG
# =========================
EMB_DIM = 2424
PARAM_NAMES = [
   "Heart_Rate","Respiratory_Rate","MAP","Temperature","SpO2","FiO2","GCS",
   "WBC","Platelet","Bilirubin","Creatinine","PaO2","Lactate","BUN",
   "AST","ALT","Albumin","Hemoglobin","INR","pH","HCO3","Glucose",
   "Sodium","Potassium","Chloride","Calcium","Magnesium"
]
P = len(PARAM_NAMES)
STRUCTURED_DIR = "data/structured"
NOTE_FILE = "data/Q&A_based_Note_embeddings.xlsx"
ADMISSION_FILE = "data/admissions.xlsx"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOTE_DIM_RAW = 2424
NOTE_DIM = 256
STRUCT_DIM = 64
N_CTX = 6
BATCH_SIZE = 4
EPOCHS = 10
LR = 1e-3

"""# Load Dataset"""

# =========================
# STEP 1: LOAD ADMISSIONS
# =========================
df_adm = pd.read_excel(ADMISSION_FILE)
los_dict = {int(r.HADM_ID): int(r["LOS(Days)"]) for _, r in df_adm.iterrows()}
# ✅ CANONICAL ORDER (CRITICAL FIX)
HADM_ID_ORDER = sorted(los_dict.keys())

HADM_ID_ORDER

# =========================
# STEP 2: LOAD NOTE EMBEDDINGS
# =========================
df_note = pd.read_excel(NOTE_FILE)
df_note["HADM_ID"] = df_note["Note_id"].apply(lambda x: int(x.split("_")[0]))
df_note["DAY"] = df_note["Note_id"].apply(lambda x: int(x.split("_")[2]))
if isinstance(df_note.iloc[0]["Embedding"], str):
   df_note["embedding"] = df_note["Embedding"].apply(ast.literal_eval)
note_dict = {
   (r.HADM_ID, r.DAY): np.array(r.embedding, dtype=np.float32)
   for _, r in df_note.iterrows()
}

df_note.head(5)

# =========================
# STEP 3: LOAD STRUCTURED PARAMETER TABLES
# =========================
param_tables = {}
for p in PARAM_NAMES:
   print(p)
   param_tables[p] = pd.read_excel(f"{STRUCTURED_DIR}/daywise_{p}.xlsx")

"""# Data Preprocessing"""

# =========================
# STEP 4: BUILD STRUCTURED TENSOR
# =========================
structured_tensor = defaultdict(dict)
for hadm_id in HADM_ID_ORDER:
   los = los_dict[hadm_id]
   last_seen = {p: None for p in PARAM_NAMES}
   for day in range(1, los + 1):
       mat = np.zeros((P, 3), dtype=np.float32)
       for i, p in enumerate(PARAM_NAMES):
           df_p = param_tables[p]
           row = df_p[df_p["HADM_ID"] == hadm_id]
           val = None
           if not row.empty and f"Day_{day}" in row.columns:
               cell = row.iloc[0][f"Day_{day}"]
               if pd.notna(cell) and str(cell).strip() not in ["", "$$"]:
                   try:
                       val = float(cell)
                   except:
                       pass
           if val is not None:
               mat[i] = [val, 1.0, 0.0]
               last_seen[p] = day
           else:
               mat[i] = [0.0, 0.0, los if last_seen[p] is None else day - last_seen[p]]
       structured_tensor[hadm_id][day] = mat

rows = []
for hadm_id, days in structured_tensor.items():
   for day, mat in days.items():
       for i, p in enumerate(PARAM_NAMES):
           rows.append({
               "HADM_ID": hadm_id,
               "DAY": day,
               "PARAM": p,
               "VALUE": mat[i, 0],
               "MASK": mat[i, 1],
               "DT": mat[i, 2]
           })
df_out = pd.DataFrame(rows)
df_out.to_csv("data/structured_input1.csv", index=False)

df_out.shape

note_dict

# =========================
# STEP 5: NOTE TENSOR + MASK
# =========================
note_tensor = defaultdict(dict)
note_mask = defaultdict(dict)
for hadm_id in HADM_ID_ORDER:
   los = los_dict[hadm_id]
   for day in range(1, los + 1):
       if (hadm_id, day) in note_dict:
           note_tensor[hadm_id][day] = note_dict[(hadm_id, day)]
           note_mask[hadm_id][day] = 1.0
       else:
           note_tensor[hadm_id][day] = np.zeros(EMB_DIM, dtype=np.float32)
           note_mask[hadm_id][day] = 0.0

# =========================
# STEP 6: DAY MASK
# =========================
day_mask = defaultdict(dict)
for hadm_id in HADM_ID_ORDER:
   los = los_dict[hadm_id]
   for day in range(1, los + 1):
       has_struct = structured_tensor[hadm_id][day][:,1].sum() > 0
       has_note = note_mask[hadm_id][day] == 1.0
       day_mask[hadm_id][day] = 1.0 if (has_struct or has_note) else 0.0

# # =========================
# # STEP 7: BUILD SEQUENCES
# # =========================
# X_notes, X_struct, X_note_mask, X_day_mask, HADM_IDS = [], [], [], [], []
# for hadm_id in HADM_ID_ORDER:
#    los = los_dict[hadm_id]
#    X_notes.append(np.stack([note_tensor[hadm_id][d] for d in range(1, los+1)]))
#    X_struct.append(np.stack([structured_tensor[hadm_id][d] for d in range(1, los+1)]))
#    X_note_mask.append(np.array([note_mask[hadm_id][d] for d in range(1, los+1)]))
#    X_day_mask.append(np.array([day_mask[hadm_id][d] for d in range(1, los+1)]))
#    HADM_IDS.append(hadm_id)

# =========================
# STEP 7: BUILD MODEL-READY SEQUENCES
# =========================
X_notes = []
X_struct = []
X_note_mask = []
X_day_mask = []
HADM_IDS = []
for hadm_id in HADM_ID_ORDER:
   los = los_dict[hadm_id]
   notes_seq = []
   struct_seq = []
   note_mask_seq = []
   day_mask_seq = []
   for day in range(1, los + 1):
       notes_seq.append(note_tensor[hadm_id][day])
       struct_seq.append(structured_tensor[hadm_id][day])
       note_mask_seq.append(note_mask[hadm_id][day])
       day_mask_seq.append(day_mask[hadm_id][day])
   X_notes.append(np.stack(notes_seq))       # (T, 2400)
   X_struct.append(np.stack(struct_seq))     # (T, 27, 3)
   X_note_mask.append(np.array(note_mask_seq))
   X_day_mask.append(np.array(day_mask_seq))
   HADM_IDS.append(hadm_id)

# =========================
# FINAL CHECK
# =========================
print("Prepared admissions:", len(X_notes))
print("Example shapes:")
print("HDAM_ID:",HADM_IDS[3])
print("Notes:", X_notes[3].shape)
print("Structured:", X_struct[3].shape)
print("Note mask:", X_note_mask[3].shape)
print("Day mask:", X_day_mask[3].shape)

"""# Split Train/Val/Test with data Normalization"""

# ----------------------------
# 1) SPLIT BY ADMISSION
# ----------------------------
N = len(X_notes)
idx = np.random.permutation(N)

tr = int(0.7 * N)
va = int(0.85 * N)


train_idx, val_idx, test_idx = idx[:tr], idx[tr:va], idx[va:]
print(len(train_idx), len(val_idx), len(test_idx))

# ----------------------------
# 2) NORMALIZATION (TRAIN-ONLY)
# ----------------------------
# 2.1 Structured VALUE stats (mask==1 only)

P = 27

means = np.zeros(P)
stds  = np.zeros(P)

for p in range(P):
   vals = []
   for i in train_idx:
       v = X_struct[i][:, p, 0]
       m = X_struct[i][:, p, 1]
       vals.extend(v[m == 1])
   vals = np.array(vals)
   means[p] = vals.mean()
   stds[p]  = vals.std() + 1e-6

def normalize_struct_values(X):
   X = X.copy()
   for p in range(P):
       m = X[:, :, p, 1] == 1
       X[:, :, p, 0][m]  = (X[:, :, p, 0][m] - means[p]) / stds[p]
       X[:, :, p, 0][~m] = 0.0
   return X

# 2.2 Δt log-normalization
MAX_LOS = max(x.shape[0] for x in X_struct)
print(MAX_LOS)

def normalize_dt(X):
   X = X.copy()
   X[:, :, :, 2] = np.log1p(X[:, :, :, 2]) / np.log1p(MAX_LOS)
   return X

# 2.3 Note LayerNorm (per sample)
def layer_norm_notes(X):
   mu = X.mean(axis=-1, keepdims=True)
   sd = X.std(axis=-1, keepdims=True) + 1e-6
   return (X - mu) / sd

# Apply normalization to ALL splits using TRAIN stats
for i in range(N):
   X_struct[i] = normalize_dt(normalize_struct_values(X_struct[i][None, ...]))[0]
   X_notes[i]  = layer_norm_notes(X_notes[i])

HADM_IDS[0], X_notes[0], X_notes[0].shape, X_struct[0].shape

# ----------------------------
# CONVERT MASK DICTS → ARRAYS (REQUIRED)
# ----------------------------
note_mask_arr = []
day_mask_arr  = []
for hadm_id in HADM_ID_ORDER:
   los = los_dict[hadm_id]
   nm = []
   dm = []
   for day in range(1, los + 1):
       nm.append(note_mask[hadm_id][day])
       dm.append(day_mask[hadm_id][day])
   note_mask_arr.append(np.array(nm, dtype=np.float32))
   day_mask_arr.append(np.array(dm, dtype=np.float32))
note_mask = note_mask_arr
day_mask  = day_mask_arr

note_mask

def collate_admissions(batch):
   """
   batch: list of tuples
     (notes(T,2400), struct(T,27,3), note_mask(T), day_mask(T))
   """
   B = len(batch)
   T_max = max(item[0].shape[0] for item in batch)
   notes_dim = batch[0][0].shape[1]
   P = batch[0][1].shape[1]
   notes_pad  = torch.zeros(B, T_max, notes_dim)
   struct_pad = torch.zeros(B, T_max, P, 3)
   note_m_pad = torch.zeros(B, T_max)
   day_m_pad  = torch.zeros(B, T_max)
   for i, (n, s, nm, dm) in enumerate(batch):
       T = n.shape[0]
       notes_pad[i, :T]  = n
       struct_pad[i, :T] = s
       note_m_pad[i, :T] = nm
       day_m_pad[i, :T]  = dm
   return notes_pad, struct_pad, note_m_pad, day_m_pad

# ----------------------------
# 3) DATASET
# ----------------------------
class AdmissionDataset(Dataset):
   def __init__(self, indices):
       self.indices = indices
   def __len__(self):
       return len(self.indices)
   def __getitem__(self, k):
       i = self.indices[k]
       return (
           torch.tensor(X_notes[i], dtype=torch.float32),
           torch.tensor(X_struct[i], dtype=torch.float32),
           torch.tensor(note_mask[i], dtype=torch.float32),
           torch.tensor(day_mask[i], dtype=torch.float32),
       )
# train_loader = DataLoader(AdmissionDataset(train_idx), batch_size=BATCH_SIZE, shuffle=True)
# val_loader   = DataLoader(AdmissionDataset(val_idx),   batch_size=BATCH_SIZE)
# all_loader   = DataLoader(AdmissionDataset(range(N)),  batch_size=BATCH_SIZE)

train_loader = DataLoader(
   AdmissionDataset(train_idx),
   batch_size=BATCH_SIZE,
   shuffle=True,
   collate_fn=collate_admissions
)
val_loader = DataLoader(
   AdmissionDataset(val_idx),
   batch_size=BATCH_SIZE,
   collate_fn=collate_admissions
)
all_loader = DataLoader(
   AdmissionDataset(range(N)),
   batch_size=BATCH_SIZE,
   collate_fn=collate_admissions
)

"""# Model Building"""

# ----------------------------
# 4) MODEL
# ----------------------------
class StructuredEncoder(nn.Module):
   def __init__(self, d_out=STRUCT_DIM):
       super().__init__()
       self.mlp = nn.Sequential(
           nn.Linear(3, 64),
           nn.ReLU(),
           nn.Linear(64, d_out)
       )
   def forward(self, x):  # (B,T,27,3)
       return self.mlp(x)  # (B,T,27,STRUCT_DIM)

class NoteEncoder(nn.Module):
   def __init__(self, d_note=NOTE_DIM, n_ctx=N_CTX):
       super().__init__()
       self.proj = nn.Linear(NOTE_DIM_RAW, d_note)
       self.ctx  = nn.Linear(d_note, n_ctx * d_note)
       self.n_ctx = n_ctx
       self.d_note = d_note
   def forward(self, x):  # (B,T,2400)
       z = self.proj(x)    # (B,T,NOTE_DIM)
       c = self.ctx(z).view(z.size(0), z.size(1), self.n_ctx, self.d_note)
       return z, c         # note_latent, note_contexts

class CrossAttention(nn.Module):
   def __init__(self, d):
       super().__init__()
       self.attn = nn.MultiheadAttention(d, num_heads=4, batch_first=True)
   def forward(self, q, kv):  # q:(B,T,27,d), kv:(B,T,M,d)
       B, T, P, D = q.shape
       qf  = q.view(B * T, P, D)
       kvf = kv.view(B * T, -1, D)
       out, _ = self.attn(qf, kvf, kvf)
       return out.view(B, T, P, D)

class CrossModalModel(nn.Module):
   def __init__(self):
       super().__init__()
       self.struct = StructuredEncoder()
       self.note   = NoteEncoder()
       self.xattn  = CrossAttention(STRUCT_DIM)
       self.pool = nn.Linear(STRUCT_DIM, 1)
       # 🔹 NEW: project structured summary to NOTE_DIM
       self.struct_proj = nn.Linear(STRUCT_DIM, NOTE_DIM)
       # fuse note + struct
       self.fuse = nn.Linear(NOTE_DIM + NOTE_DIM, NOTE_DIM)
   def forward(self, notes, struct):
       # notes  : (B,T,2400)
       # struct : (B,T,27,3)
       s = self.struct(struct)                    # (B,T,27,64)
       n_lat, n_ctx = self.note(notes)           # (B,T,256), (B,T,M,256)
       s_x = self.xattn(s, n_ctx)                # (B,T,27,64)
       w = torch.softmax(self.pool(s_x).squeeze(-1), dim=-1)  # (B,T,27)
       s_sum = (s_x * w.unsqueeze(-1)).sum(dim=2)             # (B,T,64)
       # 🔹 PROJECT structured embedding
       s_sum_proj = self.struct_proj(s_sum)      # (B,T,256)
       # 🔹 FUSED cross-modal embedding
       z = self.fuse(torch.cat([n_lat, s_sum_proj], dim=-1))  # (B,T,256)
       return z, n_lat, s_sum_proj

# ----------------------------
# 5) SELF-SUPERVISED CONSISTENCY LOSS
# ----------------------------
def consistency_loss(z, z_note, z_struct, note_m, struct_present):
   loss = 0.0
   if note_m.any():
       loss += F.cosine_embedding_loss(
           z[note_m==1], z_note[note_m==1],
           torch.ones(int(note_m.sum()), device=z.device)
       )
   if struct_present.any():
       loss += F.cosine_embedding_loss(
           z[struct_present], z_struct[struct_present],
           torch.ones(int(struct_present.sum()), device=z.device)
       )
   return loss

model = CrossModalModel().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=LR)

"""# Traning/Validation"""

# ----------------------------
# 6) TRAIN + VALIDATE
# ----------------------------
for ep in range(EPOCHS):
   print(f"Epoch [{ep+1}/{EPOCHS}] starts.................................")

   # ===== TRAIN =====
   model.train()
   train_loss = 0.0
   n_train = 0
   for notes, struct, note_m, _ in train_loader:
       notes  = notes.to(DEVICE)
       struct = struct.to(DEVICE)
       note_m = note_m.to(DEVICE)
       z, zn, zs = model(notes, struct)  # (B,T,NOTE_DIM)
       B, T, _ = z.shape
       # ---- FLATTEN CONSISTENTLY ----
       zf  = z.reshape(B * T, NOTE_DIM)
       znf = zn.reshape(B * T, NOTE_DIM)
       zsf = zs.reshape(B * T, NOTE_DIM)
       note_mf = note_m.reshape(B * T)
       # struct presence mask (B,T) → (B*T)
       struct_present = (
           struct[:, :, :, 1].sum(dim=2) > 0
       ).reshape(B * T).to(DEVICE)
       loss = consistency_loss(
           zf, znf, zsf, note_mf, struct_present
       )
       opt.zero_grad()
       loss.backward()
       opt.step()
       train_loss += loss.item()
       n_train += 1
   train_loss /= n_train

   # ===== VALIDATION =====
   model.eval()
   val_loss = 0.0
   n_val = 0
   with torch.no_grad():
       for notes, struct, note_m, _ in val_loader:
           notes  = notes.to(DEVICE)
           struct = struct.to(DEVICE)
           note_m = note_m.to(DEVICE)
           z, zn, zs = model(notes, struct)
           B, T, _ = z.shape
           zf  = z.reshape(B * T, NOTE_DIM)
           znf = zn.reshape(B * T, NOTE_DIM)
           zsf = zs.reshape(B * T, NOTE_DIM)
           note_mf = note_m.reshape(B * T)
           struct_present = (
               struct[:, :, :, 1].sum(dim=2) > 0
           ).reshape(B * T).to(DEVICE)
           loss = consistency_loss(
               zf, znf, zsf, note_mf, struct_present
           )
           val_loss += loss.item()
           n_val += 1
   val_loss /= n_val

   # ===== PROGRESS =====
   print(
       f"Epoch [{ep+1}/{EPOCHS}] "
       f"Train Loss: {train_loss:.4f} | "
       f"Val Loss: {val_loss:.4f}"
   )

"""# Test"""

model.eval()
rows = []
global_idx = 0  # admission index tracker
with torch.no_grad():
   for notes, struct, note_m, day_m in all_loader:
       notes  = notes.to(DEVICE)
       struct = struct.to(DEVICE)
       z, _, _ = model(notes, struct)   # (B, T, NOTE_DIM)
       z = z.cpu().numpy()
       day_m = day_m.numpy()
       B, T, D = z.shape
       #print(B)
       for b in range(B):
           hadm_id = HADM_IDS[global_idx]
           los = X_notes[global_idx].shape[0]
           for t in range(los):
               if day_m[b, t] == 1:   # valid day only
                   rows.append({
                       "HADM_ID": hadm_id,
                       "DAY": t + 1,
                       "crossmodal_embedding": z[b, t].tolist()
                   })
           global_idx += 1
# Create DataFrame
df_out = pd.DataFrame(rows)
# Save
df_out.to_excel("crossmodal_daywise_embeddings.xlsx", index=False)
print("Saved:", df_out.shape)

"""# Checking"""

df_adm = pd.read_excel("final_admissions.xlsx")
df_emb = pd.read_excel("crossmodal_daywise_embeddings.xlsx")

df_adm.head(5)

df_emb.head(5)

df_adm["HADM_ID"] = df_adm["HADM_ID"].astype(int)
df_emb["HADM_ID"] = df_emb["HADM_ID"].astype(int)
df_emb["DAY"] = df_emb["DAY"].astype(int)

# Count expected days per admission
expected = (
   df_adm
   .assign(expected_days=lambda x: x["LOS(Days)"].astype(int))
   .set_index("HADM_ID")["expected_days"]
)

expected

# Count actual days per admission
actual = (
   df_emb
   .groupby("HADM_ID")["DAY"]
   .nunique()
)

actual

# Combine
check_df = pd.concat([expected, actual], axis=1)
check_df.columns = ["EXPECTED_DAYS", "ACTUAL_DAYS"]

check_df

# Missing admissions entirely
missing_admissions = check_df[check_df["ACTUAL_DAYS"].isna()]
# Admissions with missing days
partial_admissions = check_df[
   check_df["ACTUAL_DAYS"] < check_df["EXPECTED_DAYS"]
]
print("Total admissions:", len(check_df))
print("Admissions missing entirely:", len(missing_admissions))
print("Admissions with missing days:", len(partial_admissions))
# Optional: show problematic admissions
print("\nAdmissions missing entirely:")
print(missing_admissions)
print("\nAdmissions with missing days:")
print(partial_admissions)

missing_admissions = [169179, 152571, 187308, 109963, 197907, 180378]

missing_admissions = set(map(int, missing_admissions))
# ----------------------------
# Drop admissions with zero signal
# ----------------------------
df_final = df_adm[~df_adm["HADM_ID"].isin(missing_admissions)].copy()
# ----------------------------
# Save cleaned admissions
# ----------------------------
df_final.to_excel("final_admissions.xlsx", index=False)
print("Original admissions:", len(df_adm))
print("Removed admissions:", len(missing_admissions))
print("Final admissions:", len(df_final))

