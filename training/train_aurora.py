"""
Train AURORA with exploration rollouts + SFT (Unsloth + TRL on GPU).
Run locally: `python -m training.train_aurora --collect-only` (no GPU)
Full train: `python -m training.train_aurora` (requires `[training]` + Unsloth, CUDA).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is on path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from aurora_env.client import format_observation_for_llm
from aurora_env.models import AuroraAction, GridWorldAction
from aurora_env.server.aurora_environment import AuroraEnvironment


def generate_training_data(
    num_episodes: int = 50,
    grid_size: int = 5,
    seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Random AURORA policy; collect (state, action, reward) for SFT."""
    env = AuroraEnvironment(grid_size=grid_size, max_steps=50, seed=seed)
    experiences: List[Dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for episode in range(num_episodes):
        obs = env.reset()
        episode_data: List[Dict[str, Any]] = []

        for _ in range(50):
            state_text = format_observation_for_llm(obs)
            action = "ACCEPT" if rng.random() < 0.5 else "REJECT"
            aa = (
                AuroraAction.ACCEPT_CHANGE
                if action == "ACCEPT"
                else AuroraAction.REJECT_CHANGE
            )
            next_obs, reward, done, _, _ = env.step(
                GridWorldAction(agent_id="aurora", aurora_action=aa)
            )
            episode_data.append(
                {
                    "state": state_text,
                    "action": f"<|action|>{action}<|/action|>",
                    "reward": float(reward),
                }
            )
            obs = next_obs
            if done:
                break

        total_r = sum(e["reward"] for e in episode_data)
        print(f"Episode {episode} complete. Total reward: {total_r:.2f}")
        experiences.extend(episode_data)

    return experiences


def format_for_training(example: Dict[str, Any]) -> Dict[str, str]:
    text = f"""<|user|>
The environment is in this state:
{example['state']}

What should AURORA do?{example['action']}
<|assistant|>
The action taken resulted in reward: {example['reward']}
</s>"""
    return {"text": text}


def _train_unsloth(
    train_dataset: Any,
    out_dir: str = "aurora_trained",
    max_steps: int = 100,
) -> None:
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/gemma-2-2b-it",
        max_seq_length=1024,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    training_args = SFTConfig(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        max_steps=max_steps,
        learning_rate=2e-4,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        output_dir="aurora_model",
        report_to="none",
        max_seq_length=1024,
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=training_args,
    )
    print("Starting training...")
    trainer.train()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Model saved to {out_dir}")


def evaluate_policy(
    model: Any,
    tokenizer: Any,
    num_episodes: int = 20,
    policy_type: str = "trained",
    device: str = "cuda",
) -> Dict[str, float]:
    from aurora_env.server.aurora_environment import AuroraEnvironment

    env = AuroraEnvironment()
    total_rewards: List[float] = []
    episode_collapses = 0

    for _ in range(num_episodes):
        obs = env.reset()
        episode_reward = 0.0
        collapsed = False
        for _ in range(50):
            if policy_type == "random":
                action = random.choice(["ACCEPT", "REJECT"])
            else:
                prompt = f"""<|user|>
The environment is in this state:
{format_observation_for_llm(obs)}

Respond with either ACCEPT or REJECT.
<|assistant|>"""
                inputs = tokenizer(prompt, return_tensors="pt")
                if device and hasattr(inputs, "to"):
                    inputs = inputs.to(device)
                import torch

                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=20,
                        temperature=0.1,
                        do_sample=False,
                    )
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                action = "ACCEPT" if "ACCEPT" in response else "REJECT"
            aa = (
                AuroraAction.ACCEPT_CHANGE
                if action == "ACCEPT"
                else AuroraAction.REJECT_CHANGE
            )
            obs, reward, done, _, info = env.step(
                GridWorldAction(agent_id="aurora", aurora_action=aa)
            )
            episode_reward += float(reward)
            if info.get("collapsed"):
                collapsed = True
            if done:
                break
        total_rewards.append(episode_reward)
        if collapsed:
            episode_collapses += 1

    return {
        "avg_reward": float(np.mean(total_rewards)),
        "std_reward": float(np.std(total_rewards)),
        "collapse_rate": float(episode_collapses / num_episodes),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--collect-only", action="store_true", help="Only generate JSONL/parquet, no training")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--max-steps-train", type=int, default=100)
    p.add_argument("--out", type=str, default="results")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.collect_only:
        try:
            import unsloth  # noqa: F401
        except ImportError as e:
            print("Full SFT requires Unsloth on GPU (e.g. Colab T4).", e)
            print("Data only: python -m training.train_aurora --collect-only")
            raise SystemExit(1) from e
        try:
            from datasets import Dataset
        except ImportError as e:
            print("Missing `datasets`. Install: pip install -e \".[training]\"")
            raise SystemExit(1) from e

    print("Generating training data...")
    raw = generate_training_data(num_episodes=args.episodes)
    (out / "raw_experiences.json").write_text(json.dumps(raw, indent=2))
    formatted = [format_for_training(e) for e in raw]
    (out / "sft_text.json").write_text(json.dumps(formatted, indent=2))

    if args.collect_only:
        print(
            f"Done. {len(raw)} (state, action, reward) rows saved. Use Colab for full SFT on GPU."
        )
        return

    dataset = Dataset.from_list(formatted)
    try:
        _train_unsloth(dataset, out_dir=str(out / "aurora_trained"), max_steps=args.max_steps_train)
    except ImportError as e:
        print("Unsloth/TRT not available:", e)
        print("Install: pip install unsloth trl torch  (on CUDA machine or Colab)")
        sys.exit(1)


if __name__ == "__main__":
    main()
