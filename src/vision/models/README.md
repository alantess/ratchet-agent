# The fee agent

A model that learns how little a Bitcoin payment can pay and still confirm in time.

> [!WARNING]
> **Experimental, so use it with caution.** It has only seen four quiet days, with fees of up to 6 sat/vB. How it does in a real fee rush is unknown. Don't rely on the weights as they are: keep training them on new blocks.

![Ratchet Man gets a payment and a letter with the deadline. He looks at the mempool, waits, raises the fee once, and the payment arrives in time.](images/how-it-works.gif)

You give it a payment and a deadline. Every five minutes and after every block it looks at the mempool and does one of two things: hold, or raise the fee. Never down. The limit in the cartoon is up to your wallet, the model doesn't know it.

## How well it does

Tested on 279 recorded blocks from 22 to 26 December 2026, always before it trained on them.

**It paid less than Bitcoin Core suggests, and nothing came late.** 840 payments with three blocks of time:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/fees-dark.svg">
  <img src="images/fees-light.svg" width="640" alt="Average fee in sat/vB: Bitcoin Core's block policy 1.69, its mempool policy 0.92, this agent 0.74, best possible 0.43. Too late: block policy 13%, mempool policy 21%, this agent none.">
</picture>

<sub>Fees are for the 601 payments where all three were in time. Core was asked for two blocks. The best possible is only known afterwards.</sub>

**The more time it has, the more it saves,** compared with the usual fee for the next block:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/deadlines-dark.svg">
  <img src="images/deadlines-light.svg" width="640" alt="Share of the fee saved by this agent, and the best possible: 38% of 53% with one block of time, 49% of 62% with two, 56% of 65% with three, 64% of 69% with six, 68% of 70% with twelve.">
</picture>

<sub>A late payment counts as at least three times the usual fee. With only one block of time, 5% came late; otherwise less than 1%.</sub>

**It got closer to the best possible the more it trained:** 14 points behind after 136 blocks, 3 after 518. The fees were also calmer at the end.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/training-dark.svg">
  <img src="images/training-light.svg" width="640" alt="Share of the fee saved in eleven tests, by this agent and the best possible: 51% of 64% in the first, 68% of 72% in the last.">
</picture>

## Run it

You need Linux, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and a Bitcoin Core node. Record its blocks and mempool into `data/` with [satspuddle](https://github.com/alantess/satspuddle/tree/main/examples) (`store_blocks.py follow` and `snapshot`) for at least a day. Then:

```bash
uv sync
mkdir -p runs && cp -r src/vision/models/weights runs/qrdqn

uv run -m vision.models.rl.train --evaluate   # test the weights on your data
uv run -m vision.models.rl.train --resume     # train them further
uv run -m vision.models.rl.online             # or train new ones as blocks come in
```

For `--resume`, first raise `total_env_steps` in `rl/rl_model_config.yaml`, where all the settings are.

## What is in here

- `gbdt.py`: boosted trees that predict how soon a payment is mined
- `rl/`: the agent (QR-DQN), the mempool it practices on, and its training
- `weights/`: the newest agent, trained on the blocks 981,132 to 981,685
