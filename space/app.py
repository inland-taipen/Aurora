"""
Hugging Face Space: Gradio UI for AURORA (lokiii005/Aurora or your adapter repo).

Set Space secret/variable: AURORA_MODEL=lokiii005/Aurora
CPU Space: first load is slow; use T4/medium if out-of-memory.
"""

from __future__ import annotations

import os
import random
import re
from typing import Any, List, Optional, Tuple

import gradio as gr

REPO = os.environ.get("AURORA_MODEL", "lokiii005/Aurora")
_LOADED: List[Optional[Any]] = [None, None]  # model, tokenizer


def _load_model_from_adapter_config() -> Any:
    """Base model in fp16 + LoRA (no bitsandbytes 4bit) — works on free CPU Space."""
    import json
    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    use_cuda = torch.cuda.is_available()
    cfg_path = hf_hub_download(REPO, "adapter_config.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    base_id = cfg.get("base_model_name_or_path", "unsloth/gemma-2-2b-it")
    # Non-quantized load: use standard Gemma-2B, not a *-bnb-4bit* repo id
    if "bnb" in base_id or "4bit" in base_id.lower():
        base_id = "unsloth/gemma-2-2b-it"
    if use_cuda:
        base = AutoModelForCausalLM.from_pretrained(
            base_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            base_id,
            torch_dtype=torch.float16,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
    return PeftModel.from_pretrained(base, REPO)


def _load_model() -> Tuple[Any, Any]:
    if _LOADED[0] is not None and _LOADED[1] is not None:
        return _LOADED[0], _LOADED[1]

    import torch
    from transformers import AutoTokenizer

    m = None
    if not torch.cuda.is_available():
        m = _load_model_from_adapter_config()
    else:
        try:
            from peft import AutoPeftModelForCausalLM

            m = AutoPeftModelForCausalLM.from_pretrained(
                REPO,
                device_map="auto",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
        except Exception as e1:
            try:
                m = _load_model_from_adapter_config()
            except Exception as e2:
                raise RuntimeError(
                    f"Model load failed: AutoPeft={e1!r}; adapter_config path={e2!r}"
                ) from e2

    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True)
    _LOADED[0], _LOADED[1] = m, tok
    return m, tok


def aurora_decision(
    step: float,
    rule: str,
    resources: float,
    risk: float,
    mismatch: float,
) -> str:
    import torch

    model, tokenizer = _load_model()
    prompt = f"""<|user|>
The environment is in this state:
Current step: {int(step)}
Rule active: {rule}
Total system resources: {float(resources):.1f}
Collapse imminent: {float(risk) > 0.55 if isinstance(risk, (int, float)) else risk}
Belief mismatch count: {int(mismatch) if mismatch is not None else 0}
System stable: true

What should AURORA do? Respond with only ACCEPT or REJECT.
<|assistant|>"""
    inputs = tokenizer(prompt, return_tensors="pt", return_attention_mask=True)
    dev = next(model.parameters()).device
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=32,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True).upper()
    la, lr = text.rfind("ACCEPT"), text.rfind("REJECT")
    if lr > la:
        return "REJECT"
    if la >= 0:
        return "ACCEPT"
    m = re.search(r"\b(ACCEPT|REJECT)\b", text)
    return m.group(1) if m else "REJECT"


def rule_based_aurora(
    step: int, rule: str, resources: float, risk: float, mismatch: int
) -> str:
    if float(risk) > 0.6:
        return "REJECT"
    if int(mismatch) > 1:
        return "REJECT"
    return "ACCEPT"


def simulate_step(
    action: str, step: int, rule: str, resources: float
) -> tuple:
    st = {
        "step": int(step),
        "rule": str(rule) if rule else "NORMAL",
        "resources": float(resources or 0),
    }
    if action == "ACCEPT":
        st["rule"] = "CRISIS" if st["rule"] == "NORMAL" else "NORMAL"
    st["resources"] = max(0, st["resources"] + random.uniform(-2, 3))
    st["step"] += 1
    return st["step"], st["rule"], st["resources"]


def build_ui():
    status_md = f"**Model:** `{REPO}` (PEFT adapter). If load fails, enable *Heuristic*."
    with gr.Blocks(title="AURORA", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# AURORA — govern the rule change")
        gr.Markdown("Simulated one-step world; the LLM suggests **ACCEPT** or **REJECT** for the next rule change.")
        gr.Markdown(status_md)

        with gr.Row():
            with gr.Column():
                step = gr.Number(label="Step", value=0, precision=0)
                rule = gr.Textbox(label="Active rule", value="NORMAL")
                resources = gr.Number(label="Total resources", value=20.0)
                risk = gr.Slider(label="Collapse risk (0–1)", minimum=0, maximum=1, value=0.2, step=0.05)
                mismatch = gr.Number(label="Belief mismatch count", value=0, precision=0)
                use_heuristic = gr.Checkbox(
                    label="Heuristic only (no LLM; fast / offline)",
                    value=False,
                )
            with gr.Column():
                out_decision = gr.Textbox(label="AURORA decision", interactive=False)
                out_state = gr.Textbox(label="Next state (toy sim)", interactive=False)
                go = gr.Button("Step — ask AURORA", variant="primary")

        def _run(s, r, res, rs, mm, heur):
            if heur:
                d = rule_based_aurora(
                    int(s or 0),
                    str(r or "NORMAL"),
                    float(res or 0),
                    float(rs or 0),
                    int(mm or 0),
                )
                sim = f"(heuristic) next: {simulate_step(d, int(s or 0), str(r or 'NORMAL'), float(res or 0))}"
                return d, sim
            try:
                d = aurora_decision(
                    float(s or 0),
                    str(r or "NORMAL"),
                    float(res or 0),
                    float(rs or 0),
                    float(mm or 0),
                )
            except Exception as e:  # noqa: BLE001
                d = f"Error: {e!s} — turn on *Heuristic* or use GPU."
                return d, str(e)[:500]
            ns = simulate_step(d, int(s or 0), str(r or "NORMAL"), float(res or 0))
            return d, f"Next (toy sim): step={int(ns[0])}, rule={ns[1]}, resources={ns[2]:.1f}"

        go.click(
            _run,
            inputs=[step, rule, resources, risk, mismatch, use_heuristic],
            outputs=[out_decision, out_state],
        )
    return demo


demo = build_ui()
# Hugging Face Spaces accept `demo` or `app`
app = demo
if __name__ == "__main__":
    demo.launch()
