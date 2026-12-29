# how-many-forks

**Was one move in a game good or bad? This tests how many tries you need to find out.**

An AI plays a small game of Snake.
To judge one move, you can copy the game at that moment and play it to the end many times, with that move and with a fresh choice.
Or you can play many whole games from that moment and look at how the ones with that move ended.
This project compares the two ways, with the same amount of computing.

**Result:** the copies gave no advantage.
With 8 copies per side, both ways were right in 69% of the cases.
With 64 copies per side, the copies were right in 86%.

**Why CUDA:** CUDA is NVIDIA's way to run normal C++ code on a graphics card.
A graphics card runs thousands of small jobs at the same time.
Here, each job plays one game.

**Limit:** this is one small game.
A laptop can solve it exactly, and that is how the test itself was checked.

<details>
<summary>How to run it, all numbers, and how it was tested</summary>

A CUDA test of how many forks of a running agent get the sign of a decisive move right, on a small Snake game.

<!-- results:start -->
The run finished 572 of 1,024 moves, and 128 of them are decisive.
**The forks failed the rule that was fixed before the run.**
At 8 forks they do not beat whole-run credit that starts at the same state and uses the same number of steps.
The right sign: 68.7% with forks, 68.8% with whole-run credit, 52.3% with the usual GRPO credit from the start of the game.
Forks minus whole-run credit: -0.1 points (95% interval -2.3 to +2.1).
The two halves of the truth agree on all 128 decisive moves.
No fork count up to 64 reaches a share of 95%.

![Share of decisive moves with the right sign](results/chart.svg)

| Forks per side | Steps per estimate | Forks | Whole-run credit, same budget | GRPO from game start |
|---|---|---|---|---|
| 1 | 96 | 59.0 (57.6 to 60.6) | 55.1 (54.2 to 56.2) | 52.3 (49.1 to 55.3) |
| 2 | 192 | 61.1 (59.4 to 63.0) | 59.0 (57.4 to 60.6) | 52.7 (49.2 to 56.1) |
| 4 | 383 | 64.6 (62.7 to 66.7) | 63.3 (61.4 to 65.5) | 52.7 (48.9 to 56.5) |
| 8 | 766 | 68.7 (66.6 to 70.9) | 68.8 (66.5 to 71.2) | 52.3 (47.9 to 56.6) |
| 16 | 1532 | 73.9 (71.8 to 76.1) | 74.9 (72.4 to 77.4) | 52.0 (47.4 to 56.6) |
| 64 | 6127 | 85.8 (84.0 to 87.6) | 87.0 (84.6 to 89.3) | 51.7 (46.7 to 56.7) |

Each share is a percentage with its 95% interval over 128 decisive moves.

### Seen after the run

This split was not in the plan, so treat it as a lead and not as a test.
We sorted the decisive moves by how likely the policy was to pick them and cut the list in half.

| Moves | Policy picks the move | Forks, N = 8 | Whole-run credit | Difference in points |
|---|---|---|---|---|
| rarer half | 1% to 25% | 70.0 (66.9 to 73.3) | 60.3 (58.1 to 62.7) | +9.7 (+7.4 to +12.3) |
| likelier half | 26% to 89% | 67.3 (64.7 to 70.1) | 77.3 (74.6 to 80.1) | -10.0 (-11.4 to -8.6) |

A likely reason: whole runs from the state rarely try a rare move, so few runs show what it leads to.
A fork always tries it.
For a likely move, whole runs try it often, and the same runs also give the average to compare with.
<!-- results:end -->

A fork copies the state of the game and plays on with the same policy.
The forks estimate the credit of one move: was it better or worse than a fresh draw from the policy?

Read this before the numbers.
The game is small: 5,184 states and at most 100 steps.
Dynamic programming gives the exact credit on a laptop, so the answer does not need a GPU.
The GPU is here to run the real method, thousands of forks, at a small scale where we can check it.

The failure rule compares forks with a strict form of whole-run credit: all runs start at the state of the move.
That baseline is harder to beat than the usual GRPO form, where the group is made of games from the start.
The result table shows both next to each other.

## How to run it

The CPU checks need NumPy and `g++` on Linux.
On a Mac, use `clang++` and leave out `-fopenmp`.
The same `forks.cu` file builds as plain C++.

```sh
git clone https://github.com/danielpuri1901/snake-rl-from-scratch snake
git -C snake checkout 519ae9e
pip install numpy
python3 tools/snake.py trace snake    # record games with the original Python code
g++ -O3 -fopenmp -std=c++17 -x c++ forks.cu -o forks
./forks test
```

`./forks test` checks four things.
The C++ game and network match the Python code step by step.
One fork cannot change another, and no two forks share a random stream.
The two halves of a small truth agree.
The fork truth agrees with the exact credit.

To see the checks catch a bug, build with `-DBUG_SHARED_STREAM` or `-DBUG_RESPAWN` and run `test` again.
Both builds must fail.

A small run on the CPU, which is not the result:

```sh
./forks run --out results.csv --forks 2000 --replicas 20 --max-states 64
python3 tools/report.py results.csv > cpu-check.txt
python3 tools/analyze.py cpu-check.txt --print
```

The weights and the moves are in `data/`.
To make them again:

```sh
python3 tools/snake.py train snake
python3 tools/snake.py states snake
python3 tools/make_notebook.py
```

For the GPU run, open `kaggle/how-many-forks-t4.ipynb` on a T4 and run all cells.
It needs no internet.
Save the printed block to `results/gpu.txt`, then run `python3 tools/analyze.py results/gpu.txt`.
That script writes the result section, the table and the chart.

The plan below was committed before the first run.

<!-- plan:start -->
## The plan, fixed before the first run

**Setting.**
The game is the 6x6 Snake of [snake-rl-from-scratch](https://github.com/danielpuri1901/snake-rl-from-scratch), commit `519ae9e`.
The policy is its network: 76 inputs, two layers of 128, 5 actions.

**Which policy.**
We use a half-trained policy, because a finished one rarely makes a decisive mistake.
We run the repository's own training steps with seed 0.
We stop at the first epoch where the mean number of foods per game over the last 100 epochs is 10 or more.

**Moves.**
We play 1,024 games with the original Python code, seed 1.
From each game we take one move, chosen uniformly at random.

**Return.**
The return of a move is the sum of the rewards from that move to the end of the game, discounted by 0.99 per step.
A game ends after a crash or after 100 steps.

**Credit of a move.**
Credit is the expected return when the game takes that action and then follows the policy,
minus the expected return when it draws a fresh action from the policy and then follows it.
This is the CreditBench advantage (arXiv 2612.35807) with one difference:
when the move eats food, we do not keep the recorded position of the new food.

**Truth.**
The truth is 100,000 forks with the action and 100,000 forks with a fresh draw.

**Decisive move.**
A move is decisive when the absolute value of its true credit is 5.0 or more.
That is half of the crash penalty, or a quarter of one food.

**Estimate with N forks.**
The mean return of N forks with the action, minus the mean return of N forks with a fresh draw.
N is 1, 2, 4, 8, 16 or 64.
We repeat each estimate 500 times with new random numbers.

**Budget.**
The budget is the number of game steps that are really simulated, counted on both sides.

**Baseline: whole-run credit.**
Whole runs start at the state of the move and draw every action from the policy.
Every move of a run gets the return of that run, minus the mean of the group, divided by the standard deviation of the group.
The credit of the action is the mean over the runs that started with it.
If no run started with it, or all runs did, there is no sign.
Each repeat gets new runs until it has used at least as many steps as the N-fork estimate that it is paired with.
The last run is finished, so the baseline gets slightly more steps than the forks.

This is the strong form of the baseline, because all runs share the state of the move.
We also report the usual GRPO form, where the group is made of games from the start
and the move gets the normalized return of its own game.
That second form is not part of the failure rule.

**The number.**
The share of decisive moves with the right sign.
No sign counts as one half.
We average over the repeats of a move, then over the moves.
The interval is a 95% bootstrap over moves.
"Forks needed" is the smallest N with a share of 95% or more.

**Failure rule.**
The forks fail if, at N = 8, the 95% interval of (forks minus baseline), paired by move, is not entirely above zero.
The truth fails if its two halves of 50,000 forks disagree on the sign of any decisive move.
With fewer than 30 decisive moves we draw no conclusion.

**Time limit.**
The GPU program handles the moves in a fixed order.
If it reaches its time limit, we use the moves that are finished and we say how many.

**A check that is not the truth.**
This game is small enough to compute the credit exactly by dynamic programming.
We use that only to test the code. The truth stays the forks.
<!-- plan:end -->

## Paper and ours

CreditBench is arXiv 2612.35807.
VinePPO is arXiv 2410.01679.

| Item | Paper | Ours | Gap |
|---|---|---|---|
| Agent | CreditBench: an LLM agent with tools on data tasks | A network with two layers of 128 on 6x6 Snake | No language model and no tools |
| Fork | CreditBench: replay the recorded model replies, then continue live | Copy a 5-byte game state | Our fork is exact and cheap |
| Outcome | CreditBench: pass or fail | Discounted sum of rewards | Sizes of credit do not compare |
| Credit | CreditBench: value after the step minus value before it | Return with the action minus return with a fresh draw | We do not keep the recorded new food position |
| Truth | CreditBench: 16 rollouts per cut | 100,000 forks per side | Much less noise, on a much smaller problem |
| Decisive | CreditBench: the confidence interval excludes zero | True credit of 5.0 or more in size | Our rule does not depend on the number of rollouts |
| Small fork counts | CreditBench Table 20: 4 and 8 rollouts drawn from 16, compared with the estimate from all 16 | Fresh forks, compared with a separate truth | Their reference contains the sampled rollouts |
| Forks in training | VinePPO: 9 by default | 1, 2, 4, 8, 16 and 64 | We measure the sign of credit and do not train |
| Ground truth for values | VinePPO: 256 samples | 100,000 forks per side | VinePPO checks values, we check the sign of credit |

## What CUDA made easier

One thread is one fork.
The kernel is three lines:

```cpp
__global__ void task_kernel(const float* w, const Task* tasks, Result* out, int n, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = run_task(w, tasks[i], seed);
}
```

`run_task` is an ordinary function marked for both the host and the device, so the CPU checks test the same game and network code.
cuRAND gives each fork its own Philox subsequence with one call, `curand_init(seed, stream, 0, &state)`.

## Where CUDA did not help

This game does not need it, as said above.
The policy has only 5,184 different inputs, so a table of probabilities could also replace the network.
The cuRAND device functions do not run on the CPU.
We wrote Philox again for the CPU tests, and the GPU smoke test checks that both give the same words.
Forks end at different times, and the threads of one warp wait for the longest game among them.

## Limits

One small game, with a snake that has no body.
One half-trained policy, from one training seed.
The policy was trained on a Mac with NumPy 2.4.2.
Another machine or NumPy version can give other weights, so use the file in `data/`.
One move from each game.
The last whole run is finished, so that baseline gets slightly more steps than the forks.
The GPU program has a time limit and then uses only the moves it finished, in their fixed order.
Nothing here shows that the fork counts carry over to language model agents.

## Credits

- CreditBench, "Counterfactual Ground Truth for Credit Assignment in Agent Trajectories" (arXiv 2612.35807): the credit definition and the question.
- VinePPO, "Refining Credit Assignment in RL Training of LLMs" (arXiv 2410.01679): credit from forks during training.
- [agent-credit-bench](https://github.com/hectopascal/agent-credit-bench): tests credit estimators against exact values on tiny decision processes, in Python on the CPU. We ask how many sampled forks give the right sign at an equal step budget.
- [CuLE](https://github.com/NVlabs/cule): runs thousands of Atari games on the GPU for reinforcement learning. Our game is far smaller, and each thread runs both the game and the policy so that it can fork from any state.
- [snake-rl-from-scratch](https://github.com/danielpuri1901/snake-rl-from-scratch): the game, the network and the training code, used unchanged.

</details>
