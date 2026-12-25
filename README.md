# Second Guess

**A small AI fixes a bug and the test turns green. Is the fix really right?**

In this project about one in five green fixes was still wrong. Second Guess is an experiment that tries to do
something about that, on one laptop: a coding agent, a meter that estimates when not to trust it, practice rounds
that train new versions, and a gate that throws away versions that are not demonstrably better.

The final exam did not prove that it works. That result is here too, with everything needed to check it.

![The guessing game: a green test, and a fix that may still be wrong](docs/game.jpg)

## Results

**The final exam.** 128 bugs that no version, meter or decision had seen, opened once. A result counts as proven
when its whole margin is above zero.

| Question | Before | After | Change and margin | |
|---|---|---|---|---|
| Does practice give more right fixes? | 55.3% | 59.4% | +4.1 points (-0.5 to +8.7) | not proven |
| Does the meter let fewer wrong fixes through? | 14.4% | 11.0% | 3.4 points fewer (-2.8 to +10.4) | not proven |

The second question assumes a human checks 20% of the bugs, and compares the meter with accepting the first green
fix. The same training repeated with two other seeds gained 1.6 and 3.9 points, also not proven.

**The practice rounds.** Each new version had to beat the current one on the same 98 bugs. Three tries, agreed in
advance.

| Version | Truly right | Green but wrong | Decision |
|---|---|---|---|
| Original model | 46.2% | 12.8% | |
| Round 1 | **51.5%** | 13.3% | kept |
| Round 2 | 51.3% | 11.5% | rejected |
| Round 3 | 51.3% | 11.7% | rejected |

**Looking inside the model did not help.** The meter reads the model's hidden states as well as cheap signals,
such as how sure it was of each word. On the exam the cheap signals alone ranked right above wrong 72% of the time,
and with hidden states 73%. That difference is not proven either (-0.02 to +0.04).

## Check it yourself

Needs only Python. No model, no GPU, nothing to install:

```bash
python3 recheck.py
```

It takes a few seconds. It recomputes every number in the two tables above from the recorded attempts in `results/`, with code that shares
nothing with the project, and checks that no exam exercise was used before. The meter's scores are read from a file;
its training is not repeated.

To play the guessing game, open `site/index.html`.

## How it works

1. **Bugs.** 505 of the 542 exercises in HumanEval+ and MBPP+ can be used. A small mistake is put into their working
   code: a flipped boundary, an off-by-one, a forgotten step. That gives 683 bugs, each with one visible failing test
   and many hidden ones. Exercises that look alike stay in the same group.
2. **The agent.** Qwen3.5-2B sees the broken code, a description and the one failing test. It gets four attempts.
   Its code runs in a sandbox without network or access to personal files.
3. **The meter.** A logistic regression estimates the chance that a green fix is right. It learns on its own group
   of bugs and is calibrated on another.
4. **Practice.** Fixes that pass every hidden test become lessons. A LoRA adapter, written from scratch in PyTorch,
   trains on them on the laptop.
5. **The gate.** The new version replaces the current one only when the gain survives a bootstrap over exercises,
   with a stricter bar because there are three tries.
6. **The exam.** Separate from all of the above.

| Part | File |
|---|---|
| Bug rules and dataset | `bugs.py`, `mutate.py`, `twins.py`, `splits.py`, `build_dataset.py` |
| Sandbox and labels | `sandbox.py`, `verdict.py` |
| Agent and recording | `agent.py`, `collect.py` |
| Doubt meter | `probe.py`, `train_meter.py`, `decide.py` |
| Training | `lora.py`, `learn.py` |
| Rounds, gate and exam | `night.py`, `gate.py`, `exam.py` |

## Run everything

This needs a Mac with Apple silicon, because the sandbox uses macOS. It was made on an M1 with 16 GB of memory.
Expect about 5 hours for the first run, 3 hours for each practice round and 4 hours for the exam. Every step
continues where it stopped, and the background steps only compute while the laptop is on its charger.

```bash
uv sync
uvx --from huggingface_hub hf download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc --local-dir models/Qwen3.5-2B

./run_tests.sh
./lab data
./lab base          # then ./lab status
./lab meter
./lab learn night1  # then night2 and night3
./lab exam prepare
./lab exam open
```

`./lab data` unpacks the exact bugs used here. To make them again from the source, download EvalPlus and run
`./lab rebuild`:

```bash
uvx --from huggingface_hub hf download evalplus/humanevalplus --repo-type dataset --revision d32357cf319e50e9c8d8dab5ea876c72b0fd321b --local-dir data/evalplus/humanevalplus
uvx --from huggingface_hub hf download evalplus/mbppplus --repo-type dataset --revision b2d74c91837c3f2a20c1299ae98133cbe7cfa077 --local-dir data/evalplus/mbppplus
./lab rebuild
```

A second rebuild on the same laptop gave the same bugs, plus a few from one exercise that sits right at the time limit.

## What this does not show

- The bugs are small and made on purpose, in short Python functions. This says little about large codebases.
- The exercises are public, so the model may have seen correct solutions before.
- 128 bugs are too few to prove a gain of a few points. A real but small effect would look just like this.
- The exam rules were written down before the last round finished, but this repository was published afterwards.
  There is no public timestamp that proves it.
- The exam is used up. Changing something and scoring it on the same bugs would no longer be evidence.

Related work: [On LLMs' Internal Representation of Code Correctness](https://arxiv.org/abs/2512.07404), which does
report a gain from internal signals, for writing code rather than fixing bugs.

## Licence

Apache 2.0. Exercises come from [EvalPlus](https://github.com/evalplus/evalplus) and the attempts from
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), both Apache 2.0. See `NOTICE`.
