# Hugging Face model README (model card)

## Easiest: use the one-file paste

1. Open **[`docs/hf_readme_paste.md`](hf_readme_paste.md)** in the GitHub repo (or locally).
2. On [huggingface.co/lokiii005/Aurora](https://huggingface.co/lokiii005/Aurora) go to **Files and versions** → open **README.md** (or “Edit model card”), **select all** → **paste** the **entire** contents of `hf_readme_paste.md`.
3. Click **Save** (or “Commit to main”).
4. **Edit in place:** “Developed by”, “Contact”, and “Space URL” where it says *Edit* / *add*.

You can **delete** the old `More Information Needed` template; a short, filled card is better.

**Do not** put HF tokens in the model card.

---

## GitHub `README` (this repo) — what to add

In the project root **`README.md`**, keep the existing technical sections and ensure you have a **top** or **“Submission”** block like this (part is already in current README as **“Links (for submissions)”**):

- **Trained model:** `https://huggingface.co/lokiii005/Aurora`
- **Code:** `https://github.com/inland-taipen/Aurora`
- **Demo (when ready):** your Gradio **Space** URL, with one line: set env `AURORA_MODEL=lokiii005/Aurora`
- **How to re-run:** link to `docs/COLAB_CELLS_IN_ORDER.md`

`git add`, `commit`, `push` so judges see the links.

---

## What to do next (order)

1. **HF** — Model card: paste **`docs/hf_readme_paste.md`**, then edit names/spaces.  
2. **GitHub** — Push `README` + `docs/hf_readme_paste.md` so the team and judges can read the same text.  
3. **Gradio Space** (optional, strong) — New Space, `app.py` from `demo/app.py`, `AURORA_MODEL=lokiii005/Aurora`, add `README` with Space link.  
4. **Video** — 2 min: problem → training → model on Hub → live Space or local demo.  
5. **Form** — Submit GitHub + HF model + video links + Space if you have it.  
6. **Token safety** — If the HF token was ever shared, **rotate** it in HF account settings.
