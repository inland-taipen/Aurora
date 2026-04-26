# AURORA — Complete Google Colab guide (all cells)

**Repo:** [github.com/inland-taipen/Aurora](https://github.com/inland-taipen/Aurora)

**Before you start:** open a **new** Colab notebook, then **Runtime → Change runtime type → Hardware accelerator → GPU** (T4 is fine; A100 is faster).

Run cells **in order** from top to bottom.

### If Colab says: “The following packages were previously imported: [datasets, trl] … You must restart the runtime”

This is **normal**. It happens when:

- You ran **`pip install -U …`** (or the same install cell) **more than once**, or
- An earlier run already **`import`ed** `datasets` / `trl`, then you **reinstalled** them.

**What to do (pick one):**

1. **Runtime → Restart session** (or “Restart runtime”).  
2. **Do not** run the big `pip install` cell again unless you are debugging installs.  
3. After restart, your files under `/content` are usually **still there** (clone + repo).  
4. After restart, start from the **“After restart”** section: only `%cd` + training commands — **no second pip** unless you restart again at the end.

**Best practice (see “Cell 3+4 combined” below):** do **all** `pip` steps in **one** cell, then **restart once**, then run training. That avoids the warning in most cases.

---

## Cell 0 — (Markdown) Title

You can set the notebook title in Colab: **AURORA — Unsloth training**

---

## Cell 1 — Check GPU (required)

```python
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    raise RuntimeError("No GPU. Use Runtime > Change runtime type > GPU, then re-run from Cell 1.")
```

If this errors, you are on **CPU**; training will be impractical. Switch to **GPU** and re-run.

---

## Cell 2 — Clone the repo

```python
!rm -rf /content/Aurora
!git clone https://github.com/inland-taipen/Aurora.git
%cd /content/Aurora
!git pull
```

**Private repo?** In Colab: ** left sidebar → “GitHub”** sign-in, or use a **token** in URL (not recommended in shared notebooks), or **upload a zip** and:

```python
# from zip upload instead of clone:
# !unzip -q -o /content/Aurora.zip -d /content && %cd /content/Aurora
```

---

## Cell 3+4 (combined) — All installs in **one** cell, then **restart** (recommended)

**Why one cell?** If you install Unsloth in Cell 3 and `import unsloth`, then upgrade `datasets`/`trl` in Cell 4, Colab can demand a **restart** after the second `pip`. Putting everything in **one** `pip` block means **one** restart, not a fight on Cell 4.

**Run this once** (after **Cell 2** has cloned the repo). If Unsloth’s line fails, use their [official install](https://github.com/unslothai/unsloth) instead of the `unsloth[colab-new]…` line.

```python
%%capture
!pip install -U pip
!pip install "unsloth[colab-new]@git+https://github.com/unslothai/unsloth.git"
# Fallback if the line above fails: !pip install unsloth

%cd /content/Aurora
!pip install -e .
!pip install -U datasets trl peft accelerate bitsandbytes
```

**Immediately after that cell finishes:

1. Menu: `Runtime` → `Restart session`** (or “Restart runtime”).  
2. **Do not** re-run the cell above** unless you really need to change versions (if you re-run it, you will likely need to **restart** again).**

---

## After restart — go here (no `pip` in these cells if installs succeeded)

**Cell 3b —** Confirm GPU and enter the project (re-run this after every restart):

```python
import torch
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

# Repo should still be at /content/Aurora after restart (if missing, re-run the clone cell from the guide)
import os
assert os.path.isdir("/content/Aurora"), "Re-run the git clone cell — /content/Aurora missing"
%cd /content/Aurora
```

**Cell 3c (optional) —** Sanity-check imports (only **after** restart):

```python
import unsloth
import datasets
import trl
print("Imports OK")
```

---

## (Alternative) Old split: Cell 3 only Unsloth, Cell 4 only AURORA + datasets

If you **prefer** two cells, use **this order** and still **restart** after both complete — and **do not** `import` `datasets`/`trl` until after the restart, or the same warning can appear. Prefer the **combined** block above to avoid “done this twice in cell 4” issues.

---

## Cell 5 — Smoke test: data only (no Unsloth training yet)

This only runs the **simulator** and writes JSON. **No Gemma download**, fast.

```python
%cd /content/Aurora
!python -m training.train_aurora --collect-only --episodes 30 --out /content/results
```

**Expected:** lines like `Episode 0 complete...` and a message with total rows saved.  
**Outputs:** `/content/results/raw_experiences.json`, `sft_text.json`.

If this fails, fix the message (missing package → `!pip install ...`) before the next cell.

---

## Cell 6 — Full training (Gemma-2B + LoRA, downloads model)

This will **download** `unsloth/gemma-2-2b-it` and train with **Unsloth + TRL**. Use **~15–40+ minutes** on T4 depending on `max_steps` and Colab.

```python
%cd /content/Aurora
!python -m training.train_aurora --episodes 30 --out /content/results --max-steps-train 100
```

**Saves to:** `/content/results/aurora_trained/` (see console `Model saved to ...`).

**If you run out of memory:** in `training/train_aurora.py` on a branch, lower `per_device_train_batch_size` in `SFTConfig` to `1`, or reduce `max_seq_length` in `FastLanguageModel.from_pretrained` from `1024` to `512`, or use fewer `--max-steps-train`.

**If `ImportError: unsloth`:** re-run **Cell 3** using Unsloth’s latest instructions.

---

## Cell 7 — Show what was written

```python
!ls -la /content/results
!ls -la /content/results/aurora_trained/ 2>/dev/null || echo "If missing, training did not finish or path differs — check training Cell 6 logs."
```

---

## Cell 8 — (Optional) Mount Google Drive and copy model out

```python
from google.colab import drive
drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/aurora_checkpoints
!cp -r /content/results/aurora_trained /content/drive/MyDrive/aurora_checkpoints/
print("Copied to Drive: .../aurora_checkpoints/aurora_trained")
```

---

## Cell 9 — (Optional) Hugging Face: login and upload the adapter

1. On [huggingface.co](https://huggingface.co) create a **new model** repo, e.g. `YOUR_HF_USER/aurora-stability-agent`.
2. Create an **Access Token** (write) under **Settings → Access tokens**.

```python
from huggingface_hub import login, HfApi
from getpass import getpass

login(token=getpass("HF token: "))  # paste write token, Enter

REPO_ID = "YOUR_HF_USER/aurora-stability-agent"  # <- CHANGE THIS
api = HfApi()
api.upload_folder(
    folder_path="/content/results/aurora_trained",
    repo_id=REPO_ID,
    repo_type="model",
)
print("Uploaded to https://huggingface.co/", REPO_ID, sep="")
```

---

## Cell 10 — (Optional) Download the trained folder to your Mac

**Files → Download** the zip of `/content/results/aurora_trained` from the Colab file browser, or use `zip`:

```python
!cd /content/results && zip -r -q /content/aurora_trained.zip aurora_trained
from google.colab import files
files.download("/content/aurora_trained.zip")
```

---

## Order summary

| Step | What |
|------|------|
| 0 | **GPU** runtime |
| 1 | Check CUDA |
| 2 | `git clone` AURORA |
| 3+4 | **One** combined `pip` (Unsloth + `pip install -e .` + datasets/trl/…) — see above |
| — | **Runtime → Restart session** (do not re-run the install cell) |
| 3b | After restart: `%cd` + GPU check; **no** `pip` if installs were OK |
| 5 | `--collect-only` (smoke) |
| 6 | **Full** `train_aurora` (Gemma SFT) |
| 7 | `ls` results |
| 8 | Drive (optional) |
| 9 | HF `upload_folder` (optional) |
| 10 | Download zip (optional) |

---

## Gradio / Hugging Face Space (after upload)

- Point your **Space** env var to `YOUR_HF_USER/aurora-stability-agent` (see `demo/app.py` and `docs/COLAB_AND_HF.md`).
- If the **Space** runs out of memory, use a GPU Space or keep the heuristic path for demo.

## Troubleshooting

- **`Permission denied` on `git clone`:** repo private — use **HTTPS + token** in URL (short-lived) or make repo **public** for the hackathon.
- **`unsloth` / CUDA errors:** re-read [unslothai/unsloth](https://github.com/unslothai/unsloth) install section; Colab CUDA version and Unsloth must match.
- **Session idle:** long trains can disconnect — use **Cell 8** to copy to **Drive** as soon as training ends.

A runnable version of the same cells is also in the repo: `colab/AURORA_TRAIN_COLAB.ipynb` (open via Colab: **File → Upload notebook** or GitHub “Open in Colab” if you add the badge to README).
