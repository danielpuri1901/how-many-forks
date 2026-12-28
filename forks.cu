// How many forks get the sign of a decisive move right?
// One file: nvcc builds it for the GPU, g++ -x c++ builds the same code for CPU tests.
//
// A "fork" is one thread that copies a 5-byte game and plays it to the end with the policy.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <curand_kernel.h>
#define HD __host__ __device__
#else
#define HD
#endif

// ---------------------------------------------------------------- random numbers

// Philox4x32-10 (Salmon et al. 2011) for the CPU, laid out like cuRAND's generator:
// key = seed, counter = {block, 0, stream_low, stream_high}. The GPU uses cuRAND itself.
// "smoke" checks on the GPU that both give the same words.
HD inline void philox_block(const uint32_t in[4], const uint32_t key_in[2], uint32_t out[4]) {
    uint32_t c0 = in[0], c1 = in[1], c2 = in[2], c3 = in[3], k0 = key_in[0], k1 = key_in[1];
    for (int round = 0; round < 10; round++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c1 = (uint32_t)p1;
        c3 = (uint32_t)p0;
        c0 = n0;
        c2 = n2;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

struct PortablePhilox {
    uint32_t ctr[4], key[2], out[4];
    int used;
    HD void init(uint64_t seed, uint64_t stream) {
        ctr[0] = ctr[1] = 0;
        ctr[2] = (uint32_t)stream;
        ctr[3] = (uint32_t)(stream >> 32);
        key[0] = (uint32_t)seed;
        key[1] = (uint32_t)(seed >> 32);
        used = 4;
    }
    HD uint32_t next() {
        if (used == 4) {
            philox_block(ctr, key, out);
            if (++ctr[0] == 0) ++ctr[1];
            used = 0;
        }
        return out[used++];
    }
};

// One stream per thread. cuRAND gives each subsequence 2^66 words, so streams never overlap.
struct Rng {
#ifdef __CUDA_ARCH__
    curandStatePhilox4_32_10_t state;
    __device__ void init(uint64_t seed, uint64_t stream) { curand_init(seed, stream, 0, &state); }
    __device__ uint32_t next() { return curand(&state); }
#else
    PortablePhilox state;
    void init(uint64_t seed, uint64_t stream) { state.init(seed, stream); }
    uint32_t next() { return state.next(); }
#endif
    HD float uniform() { return (float)(next() >> 8) * (1.0f / 16777216.0f); }  // [0, 1)
};

// A stream is named by what it is for. Fields do not overlap, so no two names give the same number.
HD inline uint64_t stream_id(uint64_t state, uint64_t purpose, uint64_t replica, uint64_t fork) {
#ifdef BUG_SHARED_STREAM
    fork = 0;  // planted bug: every fork of an estimate replays the same draws
#endif
    return (state << 44) | (purpose << 36) | (replica << 20) | fork;
}
// purpose values
enum { TRUTH_TAKEN = 1, TRUTH_FRESH = 2, EST_FORK = 10, BASE_STATE = 30, BASE_START = 40, SMOKE = 50 };

// ---------------------------------------------------------------- the game (env.py)

const int SIDE = 6, CELLS = 36, ACTIONS = 5, NONE = 4, EPISODE = 100;
const float GAMMA = 0.99f;

struct Game {
    int8_t x, y, fx, fy, pov;
};

// A source of random cells: Philox in forks, the recorded Python draws in the replay test.
struct RandomCells {
    Rng* rng;
    HD void cell(int& x, int& y) {
        x = (int)(((uint64_t)rng->next() * SIDE) >> 32);
        y = (int)(((uint64_t)rng->next() * SIDE) >> 32);
    }
};

template <class Cells>
HD inline void place_food(Game& g, Cells& cells) {
    int cx, cy;
#ifdef BUG_RESPAWN
    cells.cell(cx, cy);  // planted bug: the new food may land on the snake
#else
    do {
        cells.cell(cx, cy);
    } while (cx == g.x && cy == g.y);
#endif
    g.fx = (int8_t)cx;
    g.fy = (int8_t)cy;
}

template <class Cells>
HD inline void reset_game(Game& g, Cells& cells) {
    g.x = SIDE / 2;
    g.y = SIDE / 2;
    g.pov = 1;  // RIGHT
    place_food(g, cells);
}

HD inline bool off_grid(const Game& g) { return g.x < 0 || g.x >= SIDE || g.y < 0 || g.y >= SIDE; }

// LEFT, RIGHT, UP, DOWN, NONE. Returns the reward; off_grid(g) afterwards means the game is over.
template <class Cells>
HD inline float step_game(Game& g, int action, Cells& cells) {
    if (action == NONE) action = g.pov;
    g.x += (int8_t)(action == 0 ? -1 : action == 1 ? 1 : 0);
    g.y += (int8_t)(action == 2 ? 1 : action == 3 ? -1 : 0);
    g.pov = (int8_t)action;
    float reward = 0.0f;
    if (g.x == g.fx && g.y == g.fy) {
        reward += 20.0f;
        place_food(g, cells);
    }
    if (off_grid(g)) reward -= 10.0f;
    return reward;
}

// ---------------------------------------------------------------- the policy (model.py)

const int IN = 76, H = 128;
const int W0 = 0, B0 = W0 + H * IN, W1 = B0 + H, B1 = W1 + H * H, W2 = B1 + H, B2 = W2 + ACTIONS * H,
          WEIGHTS = B2 + ACTIONS;

HD inline void policy(const float* w, const Game& g, float probs[ACTIONS]) {
    // The input has three ones (snake cell, food cell, heading), so layer 1 adds three columns.
    int snake = g.y * SIDE + g.x, food = CELLS + g.fy * SIDE + g.fx, head = 2 * CELLS + g.pov;
    float a0[H], a1[H];
    for (int i = 0; i < H; i++) {
        const float* row = w + W0 + i * IN;
        float z = row[snake] + row[food] + row[head] + w[B0 + i];
        a0[i] = z > 0.0f ? z : 0.0f;
    }
    // Eight outputs at a time stay in registers. All threads of a warp read the same weight
    // at the same time, so one memory request serves them all.
    for (int i0 = 0; i0 < H; i0 += 8) {
        float acc[8] = {0};
        for (int j = 0; j < H; j++) {
            float x = a0[j];
            for (int k = 0; k < 8; k++) acc[k] += w[W1 + (i0 + k) * H + j] * x;
        }
        for (int k = 0; k < 8; k++) {
            float z = acc[k] + w[B1 + i0 + k];
            a1[i0 + k] = z > 0.0f ? z : 0.0f;
        }
    }
    float z[ACTIONS], top = -1e30f, sum = 0.0f;
    for (int a = 0; a < ACTIONS; a++) {
        float acc = 0.0f;
        for (int j = 0; j < H; j++) acc += w[W2 + a * H + j] * a1[j];
        z[a] = acc + w[B2 + a];
        if (z[a] > top) top = z[a];
    }
    for (int a = 0; a < ACTIONS; a++) {
        probs[a] = expf(z[a] - top);
        sum += probs[a];
    }
    for (int a = 0; a < ACTIONS; a++) probs[a] /= sum;
}

// env.py sample_action: the first action whose cumulative probability reaches u.
HD inline int sample_action(const float probs[ACTIONS], float u) {
    float c = 0.0f;
    for (int a = 0; a < ACTIONS - 1; a++) {
        c += probs[a];
        if (u <= c) return a;
    }
    return ACTIONS - 1;
}

// ---------------------------------------------------------------- one thread's work

enum { FORK, WHOLE_RUN_AT_STATE, WHOLE_RUN_FROM_START };

struct Task {
    uint64_t stream;
    Game game;
    int8_t t, action, kind;  // action -1: draw it from the policy
    int32_t budget;          // whole-run kinds: simulate at least this many steps
    float prefix;            // whole-run from start: discounted reward before step t
};

struct Result {
    float value;  // FORK: return. Whole-run kinds: credit (only its sign matters)
    int32_t steps;
};

struct Rollout {
    double value;
    int steps, first_action;
};

// Play from step t to the end. The return is discounted from step t.
HD inline Rollout rollout(const float* w, Game g, int t, int forced_action, Rng& rng) {
    Rollout r = {0.0, 0, -1};
    RandomCells cells = {&rng};
    double discount = 1.0;
    for (; t < EPISODE; t++) {
        float probs[ACTIONS];
        int action = forced_action;
        if (action < 0) {
            policy(w, g, probs);
            action = sample_action(probs, rng.uniform());
        }
        forced_action = -1;
        if (r.steps == 0) r.first_action = action;
        r.value += discount * step_game(g, action, cells);
        discount *= GAMMA;
        r.steps++;
        if (off_grid(g)) break;
    }
    return r;
}

HD inline Result run_task(const float* w, const Task& task, uint64_t seed) {
    Rng rng;
    rng.init(seed, task.stream);
    if (task.kind == FORK) {
        Rollout r = rollout(w, task.game, task.t, task.action, rng);  // task.game is copied
        return {(float)r.value, r.steps};
    }
    if (task.kind == WHOLE_RUN_AT_STATE) {
        // GRPO-style group at the move's state. The move's credit is the mean normalized return of
        // the runs that started with it. Dividing by the group's std does not change the sign.
        double sum = 0.0, sum_action = 0.0;
        int runs = 0, runs_action = 0, steps = 0;
        while (steps < task.budget) {
            Rollout r = rollout(w, task.game, task.t, -1, rng);
            sum += r.value;
            runs++;
            steps += r.steps;
            if (r.first_action == task.action) {
                sum_action += r.value;
                runs_action++;
            }
        }
        double credit = 0.0;
        if (runs_action > 0 && runs_action < runs) credit = sum_action / runs_action - sum / runs;
        return {(float)credit, steps};
    }
    // GRPO as usually run: the group is games from the start; the move gets its own game's return.
    Rollout own = rollout(w, task.game, task.t, task.action, rng);
    double own_return = task.prefix + pow((double)GAMMA, (double)task.t) * own.value;
    double sum = own_return;
    int runs = 1, steps = own.steps;
    RandomCells cells = {&rng};
    while (steps < task.budget) {
        Game g;
        reset_game(g, cells);
        Rollout r = rollout(w, g, 0, -1, rng);
        sum += r.value;
        runs++;
        steps += r.steps;
    }
    return {(float)(runs > 1 ? own_return - sum / runs : 0.0), steps};
}

// ---------------------------------------------------------------- running many threads

#ifdef __CUDACC__
#define CHECK(call)                                                                  \
    do {                                                                             \
        cudaError_t error = (call);                                                  \
        if (error != cudaSuccess) {                                                  \
            fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(error), __LINE__); \
            exit(2);                                                                 \
        }                                                                            \
    } while (0)

__global__ void task_kernel(const float* w, const Task* tasks, Result* out, int n, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = run_task(w, tasks[i], seed);
}

__global__ void curand_words_kernel(uint64_t seed, const uint64_t* streams, uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Rng rng;
    rng.init(seed, streams[i]);
    for (int k = 0; k < 16; k++) out[i * 16 + k] = rng.next();
}

struct Runner {
    float* device_w = nullptr;
    Task* device_tasks = nullptr;
    Result* device_out = nullptr;
    size_t capacity = 0;
    explicit Runner(const std::vector<float>& w) {
        CHECK(cudaMalloc(&device_w, w.size() * sizeof(float)));
        CHECK(cudaMemcpy(device_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    std::vector<Result> run(const std::vector<Task>& tasks, uint64_t seed) {
        int n = (int)tasks.size();
        std::vector<Result> out(n);
        if (!n) return out;
        if ((size_t)n > capacity) {
            if (capacity) { CHECK(cudaFree(device_tasks)); CHECK(cudaFree(device_out)); }
            capacity = n;
            CHECK(cudaMalloc(&device_tasks, n * sizeof(Task)));
            CHECK(cudaMalloc(&device_out, n * sizeof(Result)));
        }
        CHECK(cudaMemcpy(device_tasks, tasks.data(), n * sizeof(Task), cudaMemcpyHostToDevice));
        task_kernel<<<(n + 255) / 256, 256>>>(device_w, device_tasks, device_out, n, seed);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(out.data(), device_out, n * sizeof(Result), cudaMemcpyDeviceToHost));
        return out;
    }
};
#else
struct Runner {
    const float* w;
    explicit Runner(const std::vector<float>& weights) : w(weights.data()) {}
    std::vector<Result> run(const std::vector<Task>& tasks, uint64_t seed) {
        std::vector<Result> out(tasks.size());
#pragma omp parallel for schedule(dynamic, 16)
        for (long i = 0; i < (long)tasks.size(); i++) out[i] = run_task(w, tasks[i], seed);
        return out;
    }
};
#endif

// ---------------------------------------------------------------- inputs

struct Move {
    int id, t, action;
    Game game;
    float prefix;
};

static void die(const std::string& why) {
    fprintf(stderr, "error: %s\n", why.c_str());
    exit(1);
}

static std::vector<float> load_weights(const std::string& path) {
    std::vector<float> w(WEIGHTS);
    FILE* f = fopen(path.c_str(), "rb");
    if (!f || fread(w.data(), sizeof(float), WEIGHTS, f) != (size_t)WEIGHTS || fgetc(f) != EOF)
        die("cannot read " + path);
    fclose(f);
    return w;
}

static std::vector<Move> load_moves(const std::string& path) {
    std::vector<Move> moves;
    FILE* f = fopen(path.c_str(), "r");
    if (!f) die("cannot read " + path);
    char line[256];
    if (!fgets(line, sizeof line, f)) die("empty " + path);  // header
    while (fgets(line, sizeof line, f)) {
        int game, t, x, y, fx, fy, pov, action;
        float prefix;
        if (sscanf(line, "%d,%d,%d,%d,%d,%d,%d,%d,%f", &game, &t, &x, &y, &fx, &fy, &pov, &action, &prefix) != 9)
            die("bad line in " + path);
        moves.push_back({game, t, action, {(int8_t)x, (int8_t)y, (int8_t)fx, (int8_t)fy, (int8_t)pov}, prefix});
    }
    fclose(f);
    return moves;
}

// ---------------------------------------------------------------- exact credit (to test the code)

struct NoFood {  // eaten food goes off the board; Exact::q averages over the new cells itself
    HD void cell(int& x, int& y) { x = y = -9; }
};

// The game is small: 36 snake cells x 36 food cells x 4 headings x 100 steps.
struct Exact {
    static const int STATES = CELLS * CELLS * 4;
    std::vector<float> probs;
    std::vector<double> V;  // V[t * STATES + s]

    static int index(const Game& g) { return ((g.y * SIDE + g.x) * CELLS + g.fy * SIDE + g.fx) * 4 + g.pov; }

    double q(Game g, int t, int action) const {
        NoFood no_food;
        float fx = g.fx, fy = g.fy;
        float reward = step_game(g, action, no_food);
        if (off_grid(g)) return reward;
        const double* next = &V[(size_t)(t + 1) * STATES];
        if (g.x == (int)fx && g.y == (int)fy) {
            double mean = 0.0;
            for (int c = 0; c < CELLS; c++) {
                if (c == g.y * SIDE + g.x) continue;
                Game h = g;
                h.fx = (int8_t)(c % SIDE);
                h.fy = (int8_t)(c / SIDE);
                mean += next[index(h)];
            }
            return reward + GAMMA * mean / (CELLS - 1);
        }
        return reward + GAMMA * next[index(g)];
    }

    explicit Exact(const float* w) : probs((size_t)STATES * ACTIONS), V((size_t)STATES * (EPISODE + 1), 0.0) {
        std::vector<Game> games(STATES);
        for (int s = 0; s < STATES; s++) {
            int cell = s / 4 / CELLS, food = s / 4 % CELLS;
            games[s] = {(int8_t)(cell % SIDE), (int8_t)(cell / SIDE), (int8_t)(food % SIDE),
                        (int8_t)(food / SIDE), (int8_t)(s % 4)};
            policy(w, games[s], &probs[(size_t)s * ACTIONS]);
        }
        for (int t = EPISODE - 1; t >= 0; t--) {
#pragma omp parallel for
            for (int s = 0; s < STATES; s++) {
                double value = 0.0, cumulative = 0.0;
                for (int a = 0; a < ACTIONS; a++) {
                    // the last action takes what is left, as sample_action does
                    double p = a < ACTIONS - 1 ? probs[(size_t)s * ACTIONS + a] : 1.0 - cumulative;
                    cumulative += p;
                    value += p * q(games[s], t, a);
                }
                V[(size_t)t * STATES + s] = value;
            }
        }
    }
    double credit(const Move& m) const { return q(m.game, m.t, m.action) - V[(size_t)m.t * STATES + index(m.game)]; }
    double p_action(const Move& m) const { return probs[(size_t)index(m.game) * ACTIONS + m.action]; }
};

// ---------------------------------------------------------------- the experiment

const int FORK_COUNTS[] = {1, 2, 4, 8, 16, 64};
const int KS = 6;
const double DECISIVE = 5.0;

struct Truth {
    double credit, se, half[2];
    long long steps;
};

// forks per side with the action, and with a fresh draw; the two halves are kept apart.
static Truth truth_of(Runner& runner, const Move& m, int forks, uint64_t seed) {
    std::vector<Task> tasks(2 * (size_t)forks);
    for (int side = 0; side < 2; side++)
        for (int i = 0; i < forks; i++)
            tasks[(size_t)side * forks + i] = {stream_id(m.id, side ? TRUTH_FRESH : TRUTH_TAKEN, 0, i), m.game,
                                               (int8_t)m.t, (int8_t)(side ? -1 : m.action), FORK, 0, 0.0f};
    std::vector<Result> out = runner.run(tasks, seed);
    Truth truth = {0, 0, {0, 0}, 0};
    int half = forks / 2;
    for (int side = 0; side < 2; side++) {
        double sum = 0, squares = 0, halves[2] = {0, 0};
        for (int i = 0; i < forks; i++) {
            const Result& r = out[(size_t)side * forks + i];
            sum += r.value;
            squares += (double)r.value * r.value;
            halves[i >= half] += r.value;
            truth.steps += r.steps;
        }
        double sign = side ? -1.0 : 1.0, mean = sum / forks;
        truth.credit += sign * mean;
        truth.se += (squares / forks - mean * mean) / (forks - 1);
        truth.half[0] += sign * halves[0] / half;
        truth.half[1] += sign * halves[1] / (forks - half);
    }
    truth.se = sqrt(truth.se > 0 ? truth.se : 0);
    return truth;
}

static double score(double estimate, double truth) {
    if (estimate == 0.0) return 0.5;
    return (estimate > 0) == (truth > 0) ? 1.0 : 0.0;
}

struct Estimates {
    double fork[KS], at_state[KS], from_start[KS];              // share with the right sign
    double fork_steps[KS], at_state_steps[KS], start_steps[KS];  // mean steps per estimate
};

static Estimates estimate(Runner& runner, const Move& m, double truth, int replicas, uint64_t seed) {
    Estimates e = {};
    std::vector<Task> tasks;
    for (int k = 0; k < KS; k++)
        for (int r = 0; r < replicas; r++)
            for (int side = 0; side < 2; side++)
                for (int i = 0; i < FORK_COUNTS[k]; i++)
                    tasks.push_back({stream_id(m.id, EST_FORK + 2 * k + side, r, i), m.game, (int8_t)m.t,
                                     (int8_t)(side ? -1 : m.action), FORK, 0, 0.0f});
    std::vector<Result> forks = runner.run(tasks, seed);

    std::vector<Task> at_state, from_start;
    size_t next = 0;
    for (int k = 0; k < KS; k++) {
        for (int r = 0; r < replicas; r++) {
            double mean[2] = {0, 0};
            int32_t steps = 0;
            for (int side = 0; side < 2; side++) {
                for (int i = 0; i < FORK_COUNTS[k]; i++, next++) {
                    mean[side] += forks[next].value;
                    steps += forks[next].steps;
                }
                mean[side] /= FORK_COUNTS[k];
            }
            e.fork[k] += score(mean[0] - mean[1], truth) / replicas;
            e.fork_steps[k] += (double)steps / replicas;
            // each whole-run repeat gets the steps that its paired fork estimate really used
            at_state.push_back({stream_id(m.id, BASE_STATE + k, r, 0), m.game, (int8_t)m.t, (int8_t)m.action,
                                WHOLE_RUN_AT_STATE, steps, 0.0f});
            from_start.push_back({stream_id(m.id, BASE_START + k, r, 0), m.game, (int8_t)m.t, (int8_t)m.action,
                                  WHOLE_RUN_FROM_START, steps, m.prefix});
        }
    }
    std::vector<Result> a = runner.run(at_state, seed), b = runner.run(from_start, seed);
    for (int k = 0; k < KS; k++) {
        for (int r = 0; r < replicas; r++) {
            const Result &x = a[(size_t)k * replicas + r], &y = b[(size_t)k * replicas + r];
            e.at_state[k] += score(x.value, truth) / replicas;
            e.from_start[k] += score(y.value, truth) / replicas;
            e.at_state_steps[k] += (double)x.steps / replicas;
            e.start_steps[k] += (double)y.steps / replicas;
        }
    }
    return e;
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Options {
    std::string weights = "data/weights.bin", states = "data/states.csv", out = "results.csv", trace = "trace.txt";
    int forks = 100000, replicas = 500, max_states = 1 << 30;
    double seconds = 900;
    uint64_t seed = 20261228;
};

// Writes one line per move and flushes it, so a stop keeps every finished move.
static int run_experiment(const Options& o) {
    std::vector<float> w = load_weights(o.weights);
    std::vector<Move> moves = load_moves(o.states);
    int total = (int)std::min(moves.size(), (size_t)o.max_states);
    double start = now();
    Exact exact(w.data());
    Runner runner(w);
    FILE* f = fopen(o.out.c_str(), "w");
    if (!f) die("cannot write " + o.out);
    fprintf(f, "# forks=%d replicas=%d states=%d seed=%llu\n", o.forks, o.replicas, total, (unsigned long long)o.seed);
    fprintf(f, "state,t,action,p_action,truth,se,half1,half2,exact,decisive,truth_steps");
    const char* names[] = {"fork", "atstate", "fromstart", "forksteps", "atstatesteps", "fromstartsteps"};
    for (const char* name : names)
        for (int k = 0; k < KS; k++) fprintf(f, ",%s%d", name, FORK_COUNTS[k]);
    fprintf(f, "\n");
    long long simulated = 0;
    double longest = 0;
    int done = 0, decisive_count = 0;
    for (; done < total; done++) {
        double begin = now();
        if (begin - start + 1.2 * longest > o.seconds) break;  // stop before the limit, not after it
        const Move& m = moves[done];
        Truth truth = truth_of(runner, m, o.forks, o.seed);
        bool decisive = std::fabs(truth.credit) >= DECISIVE;
        Estimates e = {};
        if (decisive) {
            e = estimate(runner, m, truth.credit, o.replicas, o.seed);
            decisive_count++;
        }
        simulated += truth.steps;
        for (int k = 0; k < KS; k++)
            simulated += (long long)((e.fork_steps[k] + e.at_state_steps[k] + e.start_steps[k]) * o.replicas);
        fprintf(f, "%d,%d,%d,%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%lld", m.id, m.t, m.action, exact.p_action(m),
                truth.credit, truth.se, truth.half[0], truth.half[1], exact.credit(m), decisive ? 1 : 0, truth.steps);
        const double* columns[] = {e.fork, e.at_state, e.from_start, e.fork_steps, e.at_state_steps, e.start_steps};
        for (const double* column : columns)
            for (int k = 0; k < KS; k++) fprintf(f, ",%.4f", column[k]);
        fprintf(f, "\n");
        fflush(f);
        longest = std::max(longest, now() - begin);
        if (done % 16 == 0 || done + 1 == total) {
            double elapsed = now() - start;
            printf("move %d/%d, decisive %d, %.0f s, %.3g steps, %.3g steps/s, at this rate %.0f s in total\n",
                   done + 1, total, decisive_count, elapsed, (double)simulated, simulated / elapsed,
                   elapsed * total / (done + 1));
            fflush(stdout);
        }
    }
    double elapsed = now() - start;
    fprintf(f, "# done=%d stop=%s seconds=%.0f steps=%lld\n", done, done == total ? "all" : "time", elapsed, simulated);
    fclose(f);
    printf("finished %d of %d moves (%d decisive) in %.0f s\n", done, total, decisive_count, elapsed);
    return 0;
}

// ---------------------------------------------------------------- checks

static int failures = 0;
static void check(bool ok, const char* what) {
    printf("%s  %s\n", ok ? "pass" : "FAIL", what);
    fflush(stdout);
    if (!ok) failures++;
}

struct Replayed {
    std::vector<int> cells;
    size_t next = 0;
    bool short_of_cells = false;
    void cell(int& x, int& y) {
        if (next + 2 > cells.size()) {
            short_of_cells = true;
            x = y = -9;
            return;
        }
        x = cells[next++];
        y = cells[next++];
    }
};

// trace.txt comes from the original Python code (trace.py). Lines:
//   reset n c1..cn x y fx fy pov
//   step x y fx fy pov p0..p4 u action reward x' y' fx' fy' pov' n c1..cn
static void check_replay(const std::vector<float>& w, const std::string& path) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) die("cannot read " + path);
    auto integer = [&]() { int v; if (fscanf(f, "%d", &v) != 1) die("bad trace"); return v; };
    auto number = [&]() { double v; if (fscanf(f, "%lf", &v) != 1) die("bad trace"); return v; };
    char word[16];
    Game g = {0, 0, 0, 0, 0};
    long steps = 0, games = 0, state_errors = 0, action_errors = 0, eats = 0;
    double worst = 0;
    auto same = [&](const int s[5]) { return g.x == s[0] && g.y == s[1] && g.fx == s[2] && g.fy == s[3] && g.pov == s[4]; };
    while (fscanf(f, "%15s", word) == 1) {
        Replayed source;
        int s[5];
        if (!strcmp(word, "reset")) {
            for (int n = integer(); n > 0; n--) source.cells.push_back(integer());
            for (int& v : s) v = integer();
            reset_game(g, source);
            state_errors += !same(s) || source.short_of_cells || source.next != source.cells.size();
            games++;
            continue;
        }
        for (int& v : s) v = integer();
        state_errors += !same(s);
        g = {(int8_t)s[0], (int8_t)s[1], (int8_t)s[2], (int8_t)s[3], (int8_t)s[4]};
        float probs[ACTIONS], python_probs[ACTIONS];
        policy(w.data(), g, probs);
        for (int a = 0; a < ACTIONS; a++) {
            python_probs[a] = (float)number();
            worst = std::max(worst, (double)std::fabs(probs[a] - python_probs[a]));
        }
        double u = number();
        int action = integer();
        double reward = number();
        for (int& v : s) v = integer();
        for (int n = integer(); n > 0; n--) source.cells.push_back(integer());
        // Python draws u in double. Compare the same way it does, with its own probabilities.
        action_errors += sample_action(python_probs, (float)u) != action || sample_action(probs, (float)u) != action;
        float got = step_game(g, action, source);
        eats += !source.cells.empty();
        state_errors += !same(s) || got != (float)reward || source.short_of_cells || source.next != source.cells.size();
        steps++;
    }
    fclose(f);
    printf("      replayed %ld games, %ld steps, %ld food respawns, largest probability gap %.2g\n", games, steps, eats, worst);
    check(state_errors == 0 && steps > 1000 && eats > 100, "game states and rewards equal the Python game at every step");
    check(worst <= 1e-5, "policy probabilities within 1e-5 of NumPy");
    check(action_errors == 0, "the sampled action equals Python's at every step");
}

static void check_isolation(Runner& runner, const std::vector<Move>& moves, uint64_t seed) {
    const Move& m = moves[0];
    std::vector<Task> tasks;
    for (int i = 0; i < 2000; i++)
        tasks.push_back({stream_id(m.id, SMOKE, 0, i), m.game, (int8_t)m.t, -1, FORK, 0, 0.0f});
    std::vector<Task> before = tasks;
    std::vector<Result> together = runner.run(tasks, seed);
    check(memcmp(before.data(), tasks.data(), tasks.size() * sizeof(Task)) == 0, "playing forks leaves the parent state unchanged");
    auto equal = [](const Result& a, const Result& b) { return a.value == b.value && a.steps == b.steps; };
    bool alone = true;
    for (int i = 0; i < 50; i++) alone = alone && equal(runner.run({tasks[i]}, seed)[0], together[i]);
    check(alone, "a fork gives the same result alone and in a batch");
    std::vector<Task> changed = tasks;
    changed[7].game.fx = (int8_t)((changed[7].game.fx + 1) % SIDE);
    changed[7].action = (int8_t)((m.action + 1) % 4);
    std::vector<Result> after = runner.run(changed, seed);
    bool others = true;
    for (int i = 0; i < 2000; i++)
        if (i != 7) others = others && equal(after[i], together[i]);
    check(others, "changing one fork leaves every other fork unchanged");

    // every stream the experiment names, for three moves, plus the field limits
    std::vector<uint64_t> ids;
    for (int state : {0, 1, 1023}) {
        for (int i = 0; i < 100000; i++) {
            ids.push_back(stream_id(state, TRUTH_TAKEN, 0, i));
            ids.push_back(stream_id(state, TRUTH_FRESH, 0, i));
        }
        for (int k = 0; k < KS; k++)
            for (int r = 0; r < 500; r++) {
                for (int side = 0; side < 2; side++)
                    for (int i = 0; i < FORK_COUNTS[k]; i++) ids.push_back(stream_id(state, EST_FORK + 2 * k + side, r, i));
                ids.push_back(stream_id(state, BASE_STATE + k, r, 0));
                ids.push_back(stream_id(state, BASE_START + k, r, 0));
            }
    }
    std::sort(ids.begin(), ids.end());
    check(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), "no two forks share a random stream");
    std::set<std::vector<uint32_t>> first;
    for (int i = 0; i < 20000; i++) {
        PortablePhilox p;
        p.init(seed, stream_id(5, TRUTH_TAKEN, 0, i));
        first.insert({p.next(), p.next(), p.next(), p.next()});
    }
    check(first.size() == 20000, "20,000 neighbouring streams start with different words");
}

static int run_tests(const Options& o) {
    // Known-answer tests of Philox4x32-10, from the Random123 library (kat_vectors).
    const uint32_t kat[3][10] = {
        {0, 0, 0, 0, 0, 0, 0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8},
        {0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd},
        {0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344, 0xa4093822, 0x299f31d0, 0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1}};
    bool ok = true;
    for (auto& row : kat) {
        uint32_t out[4];
        philox_block(row, row + 4, out);
        ok = ok && memcmp(out, row + 6, sizeof out) == 0;
    }
    check(ok, "Philox4x32-10 gives the Random123 known answers");

    std::vector<float> w = load_weights(o.weights);
    std::vector<Move> moves = load_moves(o.states);
    check_replay(w, o.trace);
    Runner runner(w);
    check_isolation(runner, moves, o.seed);

    Exact exact(w.data());
    int decisive_all = 0;
    for (const Move& m : moves) decisive_all += std::fabs(exact.credit(m)) >= DECISIVE;
    printf("      exact credit: %d of %zu candidate moves are decisive\n", decisive_all, moves.size());

    // A CPU check with a small truth, not the result.
    const int wanted = 20, forks = 20000;
    int used = 0, halves_agree = 0;
    double worst_z = 0;
    for (const Move& m : moves) {
        if (used == wanted) break;
        double e = exact.credit(m);
        if (std::fabs(e) < DECISIVE) continue;
        Truth truth = truth_of(runner, m, forks, o.seed);
        used++;
        halves_agree += (truth.half[0] > 0) == (truth.half[1] > 0);
        double z = std::fabs(truth.credit - e) / (truth.se + 1e-4);
        worst_z = std::max(worst_z, z);
    }
    printf("      CPU check: %d decisive moves, %d forks per side (two halves of %d); halves agree on %d; largest gap to the exact credit %.2f standard errors\n",
           used, forks, forks / 2, halves_agree, worst_z);
    check(used >= 5 && halves_agree == used, "the two halves of the small truth agree on the sign of every decisive move");
    check(worst_z < 5.0, "fork truth agrees with the exact credit");
    printf("%d check(s) failed\n", failures);
    return failures ? 1 : 0;
}

// On the GPU: under a minute. cuRAND equals the CPU generator, GPU forks equal CPU forks, one tiny run.
static int run_smoke(const Options& o) {
    std::vector<float> w = load_weights(o.weights);
    std::vector<Move> moves = load_moves(o.states);
    Runner runner(w);
#ifdef __CUDACC__
    {
        const int n = 1000;
        std::vector<uint64_t> streams(n);
        for (int i = 0; i < n; i++) streams[i] = stream_id(i, SMOKE, i % 7, i * 997 % 100000);
        std::vector<uint32_t> words(n * 16);
        uint64_t* ds;
        uint32_t* dw;
        CHECK(cudaMalloc(&ds, n * sizeof(uint64_t)));
        CHECK(cudaMalloc(&dw, words.size() * sizeof(uint32_t)));
        CHECK(cudaMemcpy(ds, streams.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));
        curand_words_kernel<<<(n + 255) / 256, 256>>>(o.seed, ds, dw, n);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(words.data(), dw, words.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        long wrong = 0;
        for (int i = 0; i < n; i++) {
            PortablePhilox p;
            p.init(o.seed, streams[i]);
            for (int k = 0; k < 16; k++) wrong += p.next() != words[i * 16 + k];
        }
        check(wrong == 0, "cuRAND Philox equals the CPU generator on 16,000 words");
    }
#endif
    std::vector<Task> tasks;
    for (int i = 0; i < 2000; i++) {
        const Move& m = moves[i % 100];
        tasks.push_back({stream_id(m.id, SMOKE, 1, i), m.game, (int8_t)m.t, -1, FORK, 0, 0.0f});
    }
    std::vector<Result> device = runner.run(tasks, o.seed);
    int same = 0;
    for (int i = 0; i < 2000; i++) {
        Result host = run_task(w.data(), tasks[i], o.seed);
        same += std::fabs(host.value - device[i].value) < 1e-3 && host.steps == device[i].steps;
    }
    printf("      %d of 2000 forks identical on device and host\n", same);
    check(same >= 1960, "device forks match host forks (the host code matches Python)");
    double begin = now();
    Truth truth = truth_of(runner, moves[0], o.forks, o.seed);
    double seconds = now() - begin;
    printf("      one truth of %d forks per side: %.2f s, %.3g steps/s; %zu moves at this rate: %.0f s plus estimates\n",
           o.forks, seconds, truth.steps / seconds, moves.size(), seconds * moves.size());
    check(std::fabs(truth.half[0] - truth.half[1]) < 10 * truth.se + 1e-3, "the two truth halves of one move are close");
    printf("%d check(s) failed\n", failures);
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    Options o;
    if (argc < 2) die("usage: forks test|smoke|run [--weights F] [--states F] [--trace F] [--out F] [--forks N] [--replicas R] [--max-states S] [--seconds T]");
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string key = argv[i], value = argv[i + 1];
        if (key == "--weights") o.weights = value;
        else if (key == "--states") o.states = value;
        else if (key == "--trace") o.trace = value;
        else if (key == "--out") o.out = value;
        else if (key == "--forks") o.forks = atoi(value.c_str());
        else if (key == "--replicas") o.replicas = atoi(value.c_str());
        else if (key == "--max-states") o.max_states = atoi(value.c_str());
        else if (key == "--seconds") o.seconds = atof(value.c_str());
        else die("unknown option " + key);
    }
    if (o.forks < 2 || o.forks >= (1 << 20) || o.replicas < 1 || o.replicas >= (1 << 16)) die("forks or replicas out of range");
    std::string mode = argv[1];
    if (mode == "test") return run_tests(o);
    if (mode == "smoke") return run_smoke(o);
    if (mode == "run") return run_experiment(o);
    die("unknown mode " + mode);
}
