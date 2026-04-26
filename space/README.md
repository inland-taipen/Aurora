# Hugging Face Space (Gradio) for AURORA

## Create the Space in 2 minutes

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. **Name:** e.g. `Aurora-demo`, **Gradio**, **blank** (or duplicate from this repo if linked).
3. **Files:** Copy into the Space root:
   - `app.py` (from this folder)
   - `requirements.txt` (from this folder)
4. **Settings → Repository secrets and variables (Variables):**
   - `AURORA_MODEL` = `lokiii005/Aurora` (your public model id)
5. **Build** and open the public URL.

## If the build fails (RAM)

- **Upgrade** the Space to **CPU upgrade** or **T4** (paid / credits), **or**  
- In the app, check **“Heuristic only”** for the live demo, and tell judges the full model is on the **model repo** and runs in Colab.

## If “out of memory”

Use a **GPU** Space, or in `app.py` (advanced) use 8-bit loading — for hackathon, **GPU small** is usually enough for Gemma-2B 4-bit.

## Link in model card

Add: *Live demo: `https://huggingface.co/spaces/YOUR_USER/Aurora-demo`*
