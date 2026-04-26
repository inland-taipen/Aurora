# Colab: cells in **exact execution order** (train the model)

**Setup first:** *Runtime → Change runtime type → **GPU** (T4+)*

Then run these cells **1 → 2 → 3 → (restart) → 4 → 5 (optional) → 6 (required) → 7+ …**

---

### Cell 1 — GPU check

```python
import torch
print("CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("Use Runtime > Change runtime type > T4 GPU")
print("GPU:", torch.cuda.get_device_name(0))
```

---

### Cell 2 — Clone repo (change URL if your fork is different)

```python
!rm -rf /content/Aurora
!git clone https://github.com/inland-taipen/Aurora.git
%cd /content/Aurora
!git pull
```

---

### Cell 3 — **All installs** (one cell only)

If Unsloth fails, use the current line from https://github.com/unslothai/unsloth

```python
%%capture
!pip install -U pip
!pip install "unsloth[colab-new]@git+https://github.com/unslothai/unsloth.git"
%cd /content/Aurora
!pip install -e .
!pip install -U datasets trl peft accelerate bitsandbytes
```

**Then: `Runtime` → `Restart session`** (required once after this cell).  
**Do not** re-run Cell 3 after restart unless you need to fix installs (then restart again).

---

### Cell 4 — After restart: enter project

```python
import os, torch
assert os.path.isdir("/content/Aurora"), "Run Cell 2 again — /content/Aurora missing"
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
%cd /content/Aurora
```

---

### Cell 5 — *(Optional)* import sanity check

```python
import unsloth, datasets, trl
print("OK")
```

---

### Cell 6 — *(Optional)* data only (fast smoke test; **skippable** if you want to train only)

```python
%cd /content/Aurora
!python -m training.train_aurora --collect-only --episodes 30 --out /content/results
```

---

### Cell 7 — **Full training** (this creates `aurora_trained/`)

~15–45+ min on T4. Waits for “Model saved to …” in the log.

```python
%cd /content/Aurora
!python -m training.train_aurora --episodes 30 --out /content/results --max-steps-train 100
```

**Output folder:** `/content/results/aurora_trained/`

---

### Cell 8 — Verify files

```python
!ls -la /content/results
!ls -la /content/results/aurora_trained
```

You must see files inside `aurora_trained` before uploading to Hugging Face.

---

### Cell 9 — *(Optional)* Hugging Face upload

`REPO_ID` = `username/model` only (not a `https://` URL). Use `getpass` for the token; do not hard-code.

```python
from huggingface_hub import login, HfApi
from getpass import getpass

login(token=getpass("HF token: "))
REPO_ID = "lokiii005/Aurora"  # change to your model id

HfApi().upload_folder(
    folder_path="/content/results/aurora_trained",
    repo_id=REPO_ID,
    repo_type="model",
)
```

---

### Cell 10 — *(Optional)* zip and download to your laptop

```python
!cd /content/results && zip -r -q /content/aurora_trained.zip aurora_trained
from google.colab import files
files.download("/content/aurora_trained.zip")
```

---

## Short path (minimum to get `aurora_trained`)

`Cell 1` → `2` → `3` → **Restart** → `4` → skip `5` and `6` → run **`7`** (full training) → `8` → (optional) `9`–`10`
