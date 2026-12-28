"""Use the original Snake code (snake-rl-from-scratch, unchanged) to make the inputs of the experiment.

  train  SNAKE_DIR  -> data/weights.bin, data/policy.txt
  states SNAKE_DIR  -> data/states.csv
  trace  SNAKE_DIR  -> trace.txt  (recorded games that the C++ code must reproduce)
"""
import collections
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
FOODS_AT_STOP, GAMES, GAMMA = 10.0, 1024, 0.99


def parameters(model):
    """W0 b0 W1 b1 W2 b2, found by walking the graph from the output."""
    z2 = model.output.inputs[0]
    z1 = z2.inputs[0].inputs[1].inputs[0]
    z0 = z1.inputs[0].inputs[1].inputs[0]
    return [v for z in (z0, z1, z2) for v in (z.inputs[0].inputs[0], z.inputs[1])]


def load(model):
    flat = np.fromfile(ROOT / "data/weights.bin", "<f4")
    for p in parameters(model):
        p.val[:] = flat[: p.val.size].reshape(p.val.shape)
        flat = flat[p.val.size :]
    assert flat.size == 0


def train():
    from env import SnakeENV, learn, play, score
    from model import ActorModel

    rng = np.random.default_rng(0)
    model = ActorModel(rng)
    envs = [SnakeENV(36, rng) for _ in range(64)]
    foods, steps = collections.deque(maxlen=100), collections.deque(maxlen=100)
    for epoch in range(20000):  # the body of env.train
        trajectories = play(model, envs, rng)
        states, actions, advantages, _, _ = score(trajectories)
        learn(model, states, actions, advantages)
        foods.append(sum(env.foods_eaten for env in envs) / len(envs))
        steps.append(len(advantages) / len(envs))
        if epoch % 100 == 0:
            print(f"epoch {epoch}: {np.mean(foods):.2f} foods per game", flush=True)
        if len(foods) == 100 and np.mean(foods) >= FOODS_AT_STOP:
            break
    else:
        sys.exit("never reached the stop rule")
    np.concatenate([p.val.ravel() for p in parameters(model)]).astype("<f4").tofile(ROOT / "data/weights.bin")
    (ROOT / "data/policy.txt").write_text(
        f"epochs={epoch + 1}\nfoods_per_game={np.mean(foods):.3f}\nsteps_per_game={np.mean(steps):.3f}\n"
        f"numpy={np.__version__}\n"
    )
    print((ROOT / "data/policy.txt").read_text())


def decode(vector):
    snake, food, heading = np.flatnonzero(vector)
    food, heading = food - 36, heading - 72
    return int(snake % 6), int(snake // 6), int(food % 6), int(food // 6), int(heading)


def states():
    from env import SnakeENV, play
    from model import ActorModel

    rng = np.random.default_rng(1)
    model = ActorModel(rng)
    load(model)
    games = play(model, [SnakeENV(36, rng) for _ in range(GAMES)], rng)
    pick = np.random.default_rng(2)
    lines = ["game,t,x,y,food_x,food_y,heading,action,reward_before"]
    for number, game in enumerate(games):
        t = int(pick.integers(len(game)))
        before = sum(GAMMA**k * reward for k, (_, _, reward) in enumerate(game[:t]))
        lines.append(",".join(map(str, (number, t, *decode(game[t][0]), game[t][1], f"{before:.6f}"))))
    (ROOT / "data/states.csv").write_text("\n".join(lines) + "\n")


class Recorder:
    """A numpy Generator that remembers what it handed out."""

    def __init__(self, seed):
        self.rng, self.cells, self.draw = np.random.default_rng(seed), [], None

    def integers(self, n):
        self.cells.append(int(self.rng.integers(n)))
        return self.cells[-1]

    def random(self):
        self.draw = self.rng.random()
        return self.draw

    def take(self):
        cells, self.cells = self.cells, []
        return [len(cells), *cells]


def trace(games=300):
    from autograd import forward_pass
    from env import SnakeENV, sample_action
    from model import ActorModel

    recorder = Recorder(3)
    model = ActorModel(np.random.default_rng(0))
    load(model)
    env = SnakeENV(36, recorder)

    def state():
        return [*env.snake, *env.food, env.pov]

    with open("trace.txt", "w") as out:
        for _ in range(games):
            recorder.take()
            env.reset_state()
            print("reset", *recorder.take(), *state(), file=out)
            for _ in range(100):  # the body of env.play, one game at a time
                before = state()
                model.input.val = env.state_vector()
                forward_pass(model.forward_graph)
                probs = model.output.val[:, 0]
                action = sample_action(probs, recorder)
                env.take_action(action)
                reward = env.get_reward()
                print("step", *before, *(f"{p:.9g}" for p in probs), repr(recorder.draw), action, reward,
                      *state(), *recorder.take(), file=out)
                if env.game_over():
                    break


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(sys.argv[2]).resolve()))
    (ROOT / "data").mkdir(exist_ok=True)  # git does not keep empty folders
    {"train": train, "states": states, "trace": trace}[sys.argv[1]]()
