# AURORA — Colab (train) and Hugging Face (model + Space)

This is the end-to-end checklist for **inland-taipen/Aurora** on GitHub.

## Prerequisites

- **GitHub:** repo <https://github.com/inland-taipen/Aurora> (you are a collaborator, or the org allows your SSH key).
- **Hugging Face:** account at [huggingface.co](https://huggingface.co), **Settings → Access tokens** — create a token with **read** and **write**.
- **Google:** Colab with access to your Drive (optional, for saving checkpoints).

## Part A — Push code to GitHub (SSH)

**One-time: SSH key on GitHub**

- If `ssh -T git@github.com` does not say “Hi username…”, add your public key: GitHub **Settings → SSH and GPG keys → New SSH key**, paste the contents of `~/.ssh/id_ed25519.pub` (or `id_rsa.pub`).

**In the project folder:**

```bash
cd /path/to/aurora
git init
git add -A
git commit -m "Initial AURORA commit"
git branch -M main
git remote add origin git@github.com:inland-taipen/Aurora.git
git push -u origin main
```

If the remote already exists: `git remote set-url origin git@github.com:inland-taipen/Aurora.git` then `git push -u origin main`.

**If the empty repo on GitHub already has a README** and push is rejected, run once:

`git pull origin main --rebase` then `git push -u origin main`.

---

## Part B — Colab: environment + data + training

### B1. New notebook and GPU

1. Open [colab.research.google.com](https://colab.research.google.com) → **New notebook**.
2. **Runtime → Change runtime type → GPU** (T4 is enough for Gemma-2B 4-bit + LoRA).

### B2. Get the code

**Option 1 — Clone (after GitHub is public or your Colab is logged into GitHub):**

```python
!git clone https://github.com/inland-taipen/Aurora.git
%cd Aurora
```

**Option 2 — Upload:** zip the `aurora` folder on your machine, upload in Colab, `!unzip` and `cd` into it.

### B3. Install dependencies

Use Unsloth’s **current** install line from their repo README (it changes over time). A typical Colab **GPU** cell looks like this pattern:

```text
!pip install -U pip
# Follow https://github.com/unslothai/unsloth — e.g. unsloth[cu121] or the Colab one-liner they publish
!pip install -e .[training] torch datasets trl accelerate peft
# If train_aurora imports unsloth:
#   pip/clone unsloth as per their docs
```

From your repo root in Colab:

```bash
!pip install -e .
```

(If `pip install -e ".[training]"` fails, install `numpy`, `pydantic`, `datasets`, `trl`, `torch`, then add Unsloth per their page.)

### B4. Generate data only (safe smoke test, CPU/GPU)

```bash
!python -m training.train_aurora --collect-only --episodes 30 --out /content/results
```

You should see `raw_experiences.json` and `sft_text.json` under `/content/results`.

### B5. Full training (GPU, needs Unsloth)

```bash
!python -m training.train_aurora --episodes 30 --out /content/results --max-steps-train 100
```

- First run: Colab will download `unsloth/gemma-2-2b-it` (large).
- Output: trained weights under e.g. `/content/results/aurora_trained/` (see `training/train_aurora.py` for the exact `save_pretrained` path).
- If you get **out of memory**: lower `max_seq_length` / batch size in `_train_unsloth` in `train_aurora.py` on a branch, or use fewer `max_steps`.

### B6. Save to Google Drive (optional)

```python
from google.colab import drive
drive.mount('/content/drive')
!cp -r /content/results/aurora_trained /content/drive/MyDrive/aurora_trained
```

---

## Part C — Hugging Face: push the model

### C1. Create a model repository

- HF **Models** → **New model** (e.g. `inland-taipen/aurora-stability-agent` or your username).

### C2. Login in Colab

```python
from huggingface_hub import login
from getpass import getpass
login(token=getpass("HF token: "))
```

### C3. Upload the trained folder

```python
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path="/content/results/aurora_trained",  # or your local path
    repo_id="YOUR_HF_USERNAME/aurora-stability-agent",
    repo_type="model",
)
```

Replace `repo_id` with your real user/org and model name. After upload, the model page should show `config.json`, adapter weights, tokenizer files.

---

## Part D — Hugging Face Space (live demo)

### D1. New Space

- **Spaces** → **Create** → **Gradio** → Python 3.10+ if possible, **CPU** basic to start.
- **Repository name:** e.g. `aurora-live-demo` under your user or org.

### D2. Put code in the Space

- **Easiest:** connect the Space to **this GitHub repo** and set the Space **root** or copy `demo/app.py` to `app.py` in the Space repo root.
- **Dependencies:** in the Space, add a `requirements.txt` with at least: `gradio`, `transformers`, `torch`, `accelerate` (and pin versions if the build fails), plus anything `app.py` needs.

This repo’s demo expects the environment variable:

```text
AURORA_MODEL=YOUR_HF_USERNAME/aurora-stability-agent
```

Set it under Space **Settings → Repository secrets** (or the Space **Variables and secrets** UI) as a **variable** (value = your `repo_id`).

### D3. CPU vs GPU Space

- **2B + 4-bit** might run on **CPU** but slow or OOM. If it fails, switch the Space to a **small GPU** or keep **“Use rule-based AURORA”** in the Gradio app so the page always loads, and document that the full model path is for GPU/local.

### D4. Check it opens

- Open the public Space URL; you should not get 500. If 500, read **Space → Logs** (build error vs runtime error).

---

## Part E — What we verified locally vs what you must verify

| Step | Local dev (your machine) | You on Colab/HF |
|------|-------------------------|-----------------|
| Import env, `train_aurora --collect-only` | Can be run | **Should** run (GPU optional for data-only) |
| Unsloth + full `train_aurora` (no `--collect-only`) | Usually **not** (no GPU / no Unsloth) | **You** confirm one full run + saved folder |
| Model upload to HF | — | **You** confirm files on model card |
| Space loads with `AURORA_MODEL` | Not guaranteed | **You** confirm |

---

## Quick reference — URLs

- **GitHub:** `https://github.com/inland-taipen/Aurora`
- **Clone HTTPS:** `https://github.com/inland-taipen/Aurora.git`
- **Clone SSH:** `git@github.com:inland-taipen/Aurora.git`

## Troubleshooting

- **`git push` asks for password:** Use **SSH** remote (`git@github.com:...`), not HTTPS, or use a **Personal Access Token** with HTTPS.
- **Colab: `No module named 'unsloth'`:** Install Unsloth with the official command for your CUDA version; do not skip their docs.
- **Space: OOM / timeout:** Smaller `max_new_tokens` in the demo, or CPU-friendly model size, or GPU Space.
- **HF token errors:** Regenerate a token with **write** access; no extra spaces when pasting in Colab `login()`.
