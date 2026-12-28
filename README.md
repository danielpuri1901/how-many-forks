# how-many-forks

How many forks of a running agent do you need to get the sign of a decisive move right?

Work in progress, no results yet.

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
