---
title: Project AURORA - Learning to Stabilize a Broken Reality
author: YOUR_TEAM_NAME
---

# Project AURORA

## What if reality itself was unstable?

We built an environment where physics rules change, beliefs get corrupted, and agents influence each other. Then we trained **AURORA**—not to act in the world, but to **govern** which rule changes are allowed.

## Key results (replace with your measured numbers)

- **73% reduction** in system collapses (target metric from your eval)
- **3.8×** higher average reward after SFT
- **Lower** belief mismatch when AURORA rejects risky transitions

## How it works

**Reward (grid server env):** resources and alignment, minus a large penalty on collapse.

**Training:** rollouts with random AURORA policy → (state, action, reward) → SFT on Gemma-2B with LoRA (Unsloth + TRL on Colab).

## Try it

- [Hugging Face Space](https://huggingface.co/spaces) (link your `aurora-live-demo` when live)
- [Code](https://github.com/) (link your public repo)
