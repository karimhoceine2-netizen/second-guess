# Second Guess

**A small AI fixes a bug and the test turns green. Is the fix really right?**

In this project about one in five green fixes was still wrong. Second Guess is an experiment that tries to do
something about that, on one laptop.

A test tries code on a few examples. What goes wrong outside them stays invisible. One real fix from this project was
tested on a single date, 11 March 2000. It passed, and it also accepts 31 February and rejects all of January.

This is not only a problem of small models. [METR](https://metr.org/notes/2026-03-10-many-swe-bench-passing-prs-would-not-be-merged-into-main/)
found that maintainers would not merge about half of the AI changes that passed the tests, for bugs but also for code
quality. [Another study](https://arxiv.org/abs/2503.15223) counted only patches that were really wrong: 7.8% failed once
every test was run, and the authors estimate about 11% after a closer look.

- **First idea: a doubt meter and extra training.** The numbers got better, but the exam could not prove it.
- **Second idea: let the fixes check each other**, and ask a human one short question when they disagree. On 300 new
  bugs, wrong fixes dropped from 27.8% to 4.9% of what gets approved. The price: a human still has to read the code of
  almost half of the bugs.

Both results are here, with everything needed to check them.

![The guessing game: a green test, and a fix that may still be wrong](docs/game.jpg)

## Results

### Second exam: fixes that check each other

300 bugs from 300 exercises that were not used before, for anything. The rules were fixed before it opened. For 266 of
them at least one fix passed the visible test.

| | Trust the first green fix | Let fixes check each other |
|---|---|---|
| Approved | 266 | 144 |
| Approved, but wrong | 74 (27.8%) | **7 (4.9%)** |
| A human answers one short question | 0 | 123 |
| A human reads the code | 0 | 122 (46%) |

| Question, fixed in advance | Result | Margin | |
|---|---|---|---|
| Is an approved fix wrong less often? | 23.0 points less | 17.0 to 29.2 | proven |
| Is the problem almost solved? At least 90% of the wrong first fixes stopped, with a margin above 80% | 90.5% | 82.2% to 97.3% | reached |

Without any question to a human, 94 fixes are approved and 4 of those are wrong (4.3%).

What the numbers also say: of the 122 bugs that go to a human, the first green fix was fine in 65. And the doubt meter
from the first idea did almost as well here, with 5.9% wrong when a human reads the same number of bugs. This exam does
not show that checking each other is better than the meter, only that it beats trusting a green test.

### First exam: practice and a doubt meter

128 bugs that no version, meter or decision had seen, opened once. A result counts as proven
when its whole margin is above zero.

| Question | Before | After | Change and margin | |
|---|---|---|---|---|
| Does practice give more right fixes? | 55.3% | 59.4% | +4.1 points (-0.5 to +8.7) | not proven |
| Does the meter let fewer wrong fixes through? | 14.4% | 11.0% | 3.4 points fewer (-2.8 to +10.4) | not proven |

The second question assumes a human checks 20% of the bugs, and compares the meter with accepting the first green
fix. The same training repeated with two other seeds gained 1.6 and 3.9 points, also not proven.

### The practice rounds

Each new version had to beat the current one on the same 98 bugs. Three tries, agreed in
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

It takes a few seconds. It recomputes both exams and the practice rounds from the recorded attempts in `results/`, with code that shares
nothing with the project, and checks that no exercise of the first exam was used before. For the second exam it repeats
every decision from the recorded answers. The meter's scores are read from a file;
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
6. **The first exam.** Separate from all of the above.
7. **Checking each other.** A bug gets eight attempts. Every fix that passes the visible test runs on up to 240 new
   inputs, made only from that one test. Nobody knows the right answers, but when two fixes disagree, one is wrong.
   At least three fixes that agree everywhere are approved. Otherwise a human gets one question about one input, such as
   "is 11 January 2000 a real date?". Fixes with another answer drop out. If at least three are left and they agree,
   they are approved. If not, a human reads the code.

| Part | File |
|---|---|
| Bug rules and dataset | `bugs.py`, `mutate.py`, `twins.py`, `splits.py`, `build_dataset.py` |
| Sandbox and labels | `sandbox.py`, `verdict.py` |
| Agent and recording | `agent.py`, `collect.py` |
| Doubt meter | `probe.py`, `train_meter.py`, `decide.py` |
| Training | `lora.py`, `learn.py` |
| Rounds, gate and first exam | `night.py`, `gate.py`, `exam.py` |
| Checking each other and second exam | `cross_check.py`, `leetcode.py`, `exam2.py`, `record_exam2.py` |

## Run everything

This needs a Mac with Apple silicon, because the sandbox uses macOS. It was made on an M1 with 16 GB of memory.
Expect about 5 hours for the first run, 3 hours for each practice round, 4 hours for the first exam and 6 hours for the second. Every step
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

The second exam needs the versions `base` and `night1` from above, and LeetCodeDataset:

```bash
uvx --from huggingface_hub hf download newfacade/LeetCodeDataset --repo-type dataset --revision 215604aeed660029df7de2fea5a4d7b6ed476a08 --local-dir data/leetcode
./lab exam2 prepare
./lab exam2 open
```

A second rebuild on the same laptop gave the same bugs, plus a few from one exercise that sits right at the time limit.

## What this does not show

- The bugs are small and made on purpose, in short Python functions. This says little about large codebases.
- The human in the second exam is played by the working code, so every answer is right and instant. Real people make
  mistakes, and some questions are hard to answer.
- Approving less is part of why fewer mistakes slip through. That is the trade: 144 fixes approved instead of 266.
- The second idea came after seeing the first exam. That is why it got new exercises and new rules.
- The exercises are public, so the model may have seen correct solutions before.
- In the first exam, 128 bugs are too few to prove a gain of a few points. A real but small effect would look just like this.
- The rules of both exams were written down before they opened, but published afterwards. There is no public timestamp
  that proves it.
- Both exams are used up. Changing something and scoring it on the same bugs would no longer be evidence.

Related work: asking a human about one input to choose between programs is not new, see
[TiCoder](https://arxiv.org/abs/2208.05950). [On LLMs' Internal Representation of Code Correctness](https://arxiv.org/abs/2512.07404), which does
report a gain from internal signals, for writing code rather than fixing bugs.

## Licence

Apache 2.0. Exercises come from [EvalPlus](https://github.com/evalplus/evalplus) and, for the second exam,
[LeetCodeDataset](https://github.com/newfacade/LeetCodeDataset), whose texts are not copied here. The attempts are from
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), all Apache 2.0. See `NOTICE`.
