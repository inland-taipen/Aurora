"""
Hugging Face Space: replace YOUR_USERNAME and optionally use local checkpoint path.
"""

import os
import random
from typing import Any, List, Optional, Tuple

import gradio as gr

REPO = os.environ.get("AURORA_MODEL", "YOUR_USERNAME/aurora-stability-agent")
_LOADED: List[Optional[Any]] = [None, None]  # model, tokenizer


def _get_model() -> Tuple[Any, Any]:
    if _LOADED[0] is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        m = AutoModelForCausalLM.from_pretrained(
            REPO,
            device_map="auto",
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        tok = AutoTokenizer.from_pretrained(REPO)
        _LOADED[0], _LOADED[1] = m, tok
    return _LOADED[0], _LOADED[1]


def aurora_decision(
    step: float,
    rule: str,
    resources: float,
    risk: float,
    mismatch: float,
) -> str:
    import torch

    try:
        model, tokenizer = _get_model()
    except Exception as e:  # noqa: BLE001
        return f"(model not loaded: {e}) [heuristic: REJECT if risk>0.5 else ACCEPT]"

    prompt = f"""<|user|>
System State:
- Step: {int(step)}
- Rule: {rule}
- Resources: {resources}
- Risk: {risk}
- Mismatch: {mismatch}

Should AURORA accept or reject the next rule change?
<|assistant|>"""
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=16)
    text = tokenizer.decode(out[0], skip_special_tokens=True).upper()
    if "REJECT" in text and "ACCEPT" not in text:
        return "REJECT"
    return "ACCEPT" if "ACCEPT" in text else "REJECT"


def rule_based_aurora(step: int, rule: str, resources: float, risk: float, mismatch: int) -> str:
    """Backup policy from the guide if the model is unavailable."""
    o = type("O", (), {"collapse_risk": risk, "belief_mismatch": mismatch})()
    if risk > 0.6:
        return "REJECT"
    if mismatch > 1:
        return "REJECT"
    return "ACCEPT"


def simulate_step(
    action: str,
    step: int,
    rule: str,
    resources: float,
) -> tuple:
    st = {
        "step": int(step),
        "rule": rule,
        "resources": float(resources),
    }
    if action == "ACCEPT":
        st["rule"] = "CRISIS" if st["rule"] == "NORMAL" else "NORMAL"
    st["resources"] += random.uniform(-2, 3)
    st["step"] += 1
    return st["step"], st["rule"], st["resources"]


def build_demo():
    with gr.Blocks(title="AURORA: Reality Stabilization Agent") as demo:
        gr.Markdown("# Project AURORA")
        gr.Markdown("### Learning to govern an unstable reality")

        with gr.Row():
            with gr.Column():
                step = gr.Number(label="Step", value=0)
                rule = gr.Textbox(label="Active Rule", value="NORMAL")
                resources = gr.Number(label="Total Resources", value=20.0)
                risk = gr.Slider(label="Collapse risk", minimum=0, maximum=1, value=0.2)
                mismatch = gr.Number(label="Belief mismatch", value=0)
                use_heuristic = gr.Checkbox(
                    label="Use rule-based AURORA (no HF model)", value=True
                )
            with gr.Column():
                decision_output = gr.Textbox(label="AURORA decision", interactive=False)
                status_output = gr.Textbox(label="State after one simulated step")
                btn = gr.Button("Simulate one step with AURORA")

        def on_run(s, r, res, rs, mm, heur):
            if heur:
                d = rule_based_aurora(
                    int(s or 0),
                    str(r or "NORMAL"),
                    float(res or 0),
                    float(rs or 0),
                    int(mm or 0),
                )
            else:
                d = aurora_decision(
                    float(s or 0),
                    str(r or "NORMAL"),
                    float(res or 0),
                    float(rs or 0),
                    float(mm or 0),
                )
                if not d or d.startswith("("):
                    d = rule_based_aurora(
                        int(s or 0),
                        str(r or "NORMAL"),
                        float(res or 0),
                        float(rs or 0),
                        int(mm or 0),
                    )
            ns = simulate_step(d, int(s or 0), str(r or "NORMAL"), float(res or 0))
            return d, f"After step: step={ns[0]}, rule={ns[1]}, resources={ns[2]:.1f}"

        btn.click(
            on_run,
            inputs=[step, rule, resources, risk, mismatch, use_heuristic],
            outputs=[decision_output, status_output],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
