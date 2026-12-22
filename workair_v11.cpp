
#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>
#include <cmath>
#include <utility>
#include <numeric>
#include <limits>
#include <queue>
#include <functional>
#include <cstdint>

using namespace std;

using ll = long long;
using ld = long double;
using Clock = chrono::steady_clock;

static constexpr ld INF_NEG = -1e100L;

// ============================================================
// Data structures
// ============================================================

struct Agent {
    ld q;
    ll o, pin, pout;
    int l, r;
};

struct Candidate {
    ld value;
    int id;
};

// ============================================================
// Global variables
// ============================================================

int N, M;
ll L0, B;

vector<Agent> a;
vector<vector<ld>> S, R;
vector<vector<int>> nxt;
vector<vector<int>> pre;
vector<int> indeg;
vector<vector<unsigned char>> hasEdge;

ll totalPin = 0;
ll totalOutputCost = 0;
ld QSUM = 0;

vector<int> bestOrder;
ld bestValue = INF_NEG;
ll bestCost = 0;

mt19937_64 rng(
    (uint64_t)chrono::steady_clock::now()
        .time_since_epoch().count()
);

Clock::time_point globalDeadline;

// ============================================================
// Random utilities
// ============================================================

inline ld rnd() {
    return generate_canonical<ld, 64>(rng);
}

inline int randint(int l, int r) {
    return uniform_int_distribution<int>(l, r)(rng);
}

inline bool timeUp() {
    return Clock::now() >= globalDeadline;
}

// ============================================================
// Initialization
// ============================================================

void initialize() {
    QSUM = 0;
    totalPin = 0;
    totalOutputCost = 0;

    for (int i = 0; i < N; i++) {
        QSUM += a[i].q;
        totalPin += a[i].pin;
        totalOutputCost += a[i].pout * a[i].o;
    }
}

// ============================================================
// DAG validation
// ============================================================

bool checkDAG() {
    vector<int> deg = indeg;
    queue<int> que;

    for (int i = 0; i < N; i++) {
        if (deg[i] == 0) {
            que.push(i);
        }
    }

    int count = 0;

    while (!que.empty()) {
        int u = que.front();
        que.pop();

        count++;

        for (int v : nxt[u]) {
            deg[v]--;

            if (deg[v] == 0) {
                que.push(v);
            }
        }
    }

    return count == N;
}

// ============================================================
// Interval feasibility
//
// Every agent occupies exactly one position, so no position may be
// skipped.  First propagate DAG-derived earliest/latest bounds, then
// run EDF without allowing idle slots.
// ============================================================

bool intervalFeasible(
    const vector<unsigned char>& used,
    int nextPosition
) {
    // Propagate earliest/latest feasible positions through the
    // remaining DAG. This is stronger than checking intervals alone.
    vector<int> deg(N, 0);
    vector<int> earliest(N, 1), latest(N, N);
    queue<int> que;
    vector<int> topo;
    topo.reserve(N);

    int remaining = 0;
    for (int v = 0; v < N; ++v) {
        if (used[v]) continue;
        ++remaining;
        earliest[v] = max(a[v].l, nextPosition);
        latest[v] = a[v].r;
        for (int u : pre[v]) {
            if (!used[u]) ++deg[v];
        }
        if (deg[v] == 0) que.push(v);
    }

    while (!que.empty()) {
        int u = que.front();
        que.pop();
        topo.push_back(u);
        for (int v : nxt[u]) {
            if (used[v]) continue;
            earliest[v] = max(earliest[v], earliest[u] + 1);
            if (--deg[v] == 0) que.push(v);
        }
    }

    if ((int)topo.size() != remaining) return false;

    for (int v : topo) {
        if (earliest[v] > latest[v]) return false;
    }

    for (int z = (int)topo.size() - 1; z >= 0; --z) {
        int u = topo[z];
        for (int v : nxt[u]) {
            if (used[v]) continue;
            latest[u] = min(latest[u], latest[v] - 1);
        }
        if (earliest[u] > latest[u]) return false;
    }

    vector<pair<int, int>> jobs;
    jobs.reserve(remaining);
    for (int v : topo) {
        jobs.push_back({earliest[v], latest[v]});
    }
    sort(jobs.begin(), jobs.end());

    priority_queue<int, vector<int>, greater<int>> pq;
    int idx = 0;
    int pos = nextPosition;
    const int sz = (int)jobs.size();

    while (idx < sz || !pq.empty()) {
        while (idx < sz && jobs[idx].first <= pos) {
            pq.push(jobs[idx].second);
            ++idx;
        }
        if (pq.empty()) {
            // Every remaining position must be occupied.  We cannot
            // jump over an empty slot just because the next release
            // time is later: there would be no agent for this position.
            if (idx < sz) return false;
            break;
        }
        int deadline = pq.top();
        pq.pop();
        if (deadline < pos) return false;
        ++pos;
    }
    return true;
}

// ============================================================
// Cost calculation
//
// Cost = sum pin[i] * (L0 + previous output tokens)
//      + sum pout[i] * output tokens[i]
// ============================================================

ll calculateCost(const vector<int>& order) {
    ll prefixOutput = 0;
    ll cost = 0;

    for (int x : order) {
        cost += a[x].pin * (L0 + prefixOutput);
        cost += a[x].pout * a[x].o;

        prefixOutput += a[x].o;
    }

    return cost;
}

// ============================================================
// Full feasibility validation
// ============================================================

bool validate(
    const vector<int>& order,
    ll& cost
) {
    if ((int)order.size() != N) {
        return false;
    }

    vector<int> pos(N, -1);

    for (int i = 0; i < N; i++) {
        int x = order[i];

        if (x < 0 || x >= N) {
            return false;
        }

        if (pos[x] != -1) {
            return false;
        }

        pos[x] = i + 1;

        if (pos[x] < a[x].l ||
            pos[x] > a[x].r) {
            return false;
        }
    }

    // Check precedence constraints.
    for (int u = 0; u < N; u++) {
        for (int v : nxt[u]) {
            if (pos[u] >= pos[v]) {
                return false;
            }
        }
    }

    cost = calculateCost(order);

    return cost <= B;
}

// ============================================================
// Objective function
//
// Maximize:
// log(Q + G) - Cost/B - 0.002 * E
//
// This is equivalent to maximizing the official score:
// 100 * (Q+G)/U * exp(-Cost/B - 0.002*E)
// ============================================================

ld evaluate(
    const vector<int>& order,
    ll cost
) {
    ld gain = 0;
    ld risk = 0;

    for (int i = 0; i + 1 < N; i++) {
        int x = order[i];
        int y = order[i + 1];

        gain += S[x][y];
        risk += R[x][y];
    }

    ld qualityBase = QSUM + gain;

    if (qualityBase <= 0) {
        return INF_NEG;
    }

    return logl(qualityBase)
         - (ld)cost / (ld)B
         - 0.002L * risk;
}

// ============================================================
// Save best solution
// ============================================================

void saveBest(
    const vector<int>& order,
    ll cost
) {
    ld value = evaluate(order, cost);

    if (value > bestValue) {
        bestValue = value;
        bestOrder = order;
        bestCost = cost;
    }
}

// ============================================================
// Greedy construction
// ============================================================

vector<int> constructOrder(
    Clock::time_point deadline,
    int strategy
) {
    vector<int> order;
    order.reserve(N);

    vector<unsigned char> used(N, 0);
    vector<int> deg = indeg;

    ll prefixOutput = 0;
    ll currentCost = 0;

    ll remainingPin = totalPin;
    ll remainingOutputCost = totalOutputCost;

    ld currentGain = 0;
    int last = -1;

    for (int k = 1; k <= N; k++) {

        if (Clock::now() >= deadline) {
            return {};
        }

        vector<Candidate> candidates;
        candidates.reserve(N);

        for (int x = 0; x < N; x++) {

            if (used[x] || deg[x] != 0) {
                continue;
            }

            if (k < a[x].l || k > a[x].r) {
                continue;
            }

            ll futurePin =
                remainingPin - a[x].pin;

            // Additional order-dependent cost.
            ll deltaCost =
                prefixOutput * a[x].pin
                + a[x].o * futurePin;

            ll newPrefix =
                prefixOutput + a[x].o;

            ll newCurrentCost =
                currentCost
                + a[x].pin * (L0 + prefixOutput)
                + a[x].pout * a[x].o;

            ll newRemainingOutput =
                remainingOutputCost
                - a[x].pout * a[x].o;

            // Lower bound for the final total cost.
            ll lowerBound =
                newCurrentCost
                + (L0 + newPrefix) * futurePin
                + newRemainingOutput;

            if (lowerBound > B) {
                continue;
            }

            ld value = 0;

            // Cooperation gain and risk.
            if (last != -1) {
                ld oldBase = QSUM + currentGain;
                ld newBase =
                    oldBase + S[last][x];

                if (newBase <= 0) {
                    continue;
                }

                if (oldBase > 0) {
                    value +=
                        logl(newBase) - logl(oldBase);
                }

                value -= 0.002L * R[last][x];
            }

            // Cost preference.
            value -= (ld)deltaCost / (ld)B;

            // Diversification strategies.
            if (strategy == 1) {
                value -= 0.0001L * a[x].o;
            } else if (strategy == 2) {
                value -= 0.0001L * a[x].pin;
            } else if (strategy == 3) {
                value -= 0.001L * (a[x].r - k);
            } else if (strategy == 4) {
                // A deadline-first fallback construction.
                value -= 1000.0L * (a[x].r - k);
                value -= 0.000001L * a[x].l;
            }

            // Small random noise.
            value += (rnd() - 0.5L) * 0.02L;

            candidates.push_back({value, x});
        }

        if (candidates.empty()) {
            return {};
        }

        sort(
            candidates.begin(),
            candidates.end(),
            [](const Candidate& x,
               const Candidate& y) {
                return x.value > y.value;
            }
        );

        int chosen = -1;

        // Try several high-ranked candidates.
        int limit = min(
            8,
            (int)candidates.size()
        );

        // First test the best-ranked candidates. If all of them fail,
        // continue through the remaining candidates instead of giving up.
        for (int j = 0; j < (int)candidates.size(); j++) {
            if (j >= limit && Clock::now() >= deadline) break;

            int x = candidates[j].id;
            used[x] = 1;

            if (intervalFeasible(used, k + 1)) {
                chosen = x;
                break;
            }
            used[x] = 0;
        }

        if (chosen == -1) return {};

        // Update construction state.
        used[chosen] = 1;
        order.push_back(chosen);

        currentCost +=
            a[chosen].pin * (L0 + prefixOutput)
            + a[chosen].pout * a[chosen].o;

        prefixOutput += a[chosen].o;

        remainingPin -= a[chosen].pin;

        remainingOutputCost -=
            a[chosen].pout * a[chosen].o;

        if (last != -1) {
            currentGain += S[last][chosen];
        }

        last = chosen;

        for (int v : nxt[chosen]) {
            deg[v]--;
        }
    }

    return order;
}

// ============================================================
// Deterministic feasibility fallback
//
// The randomized greedy constructor can fail to produce a seed even
// when a feasible order exists. This bounded DFS is used only when
// all ordinary starts failed. It backtracks over ready agents and
// applies interval + budget lower-bound pruning at every level.
// ============================================================
vector<int> fallbackConstruct(Clock::time_point deadline) {
    vector<int> order;
    order.reserve(N);
    vector<unsigned char> used(N, 0);
    vector<int> deg = indeg;

    ll prefixOutput = 0;
    ll currentCost = 0;
    ll remainingPin = totalPin;
    ll remainingOutputCost = totalOutputCost;

    unsigned long long nodes = 0;
    bool found = false;

    function<bool(int)> dfs = [&](int pos) -> bool {
        if ((++nodes & 31ULL) == 0ULL && Clock::now() >= deadline)
            return false;
        if (pos == N + 1) {
            found = (currentCost <= B);
            return found;
        }

        struct Choice {
            int id;
            ll lowerBound;
            ll deltaCost;
            int slack;
            int outDegree;
        };
        vector<Choice> choices;
        choices.reserve(N);

        for (int x = 0; x < N; ++x) {
            if (used[x] || deg[x] != 0) continue;
            if (pos < a[x].l || pos > a[x].r) continue;

            const ll futurePin = remainingPin - a[x].pin;
            const ll newPrefix = prefixOutput + a[x].o;
            const ll nextCost = currentCost
                + a[x].pin * (L0 + prefixOutput)
                + a[x].pout * a[x].o;
            const ll nextRemainingOutput = remainingOutputCost
                - a[x].pout * a[x].o;
            const ll lowerBound = nextCost
                + (L0 + newPrefix) * futurePin
                + nextRemainingOutput;
            if (lowerBound > B) continue;

            const ll deltaCost = prefixOutput * a[x].pin
                + a[x].o * futurePin;
            choices.push_back({x, lowerBound, deltaCost,
                               a[x].r - pos, (int)nxt[x].size()});
        }

        // Tight deadlines first, then prefer choices that leave more
        // precedence flexibility and lower incremental token cost.
        sort(choices.begin(), choices.end(), [](const Choice& x, const Choice& y) {
            if (x.slack != y.slack) return x.slack < y.slack;
            if (x.outDegree != y.outDegree) return x.outDegree > y.outDegree;
            if (x.lowerBound != y.lowerBound) return x.lowerBound < y.lowerBound;
            return x.id < y.id;
        });

        for (const Choice& c : choices) {
            if ((nodes & 31ULL) == 0ULL && Clock::now() >= deadline)
                return false;

            const int x = c.id;
            const ll oldPrefix = prefixOutput;
            const ll oldCost = currentCost;
            const ll oldRemainingPin = remainingPin;
            const ll oldRemainingOutput = remainingOutputCost;

            used[x] = 1;
            order.push_back(x);
            currentCost += a[x].pin * (L0 + prefixOutput)
                         + a[x].pout * a[x].o;
            prefixOutput += a[x].o;
            remainingPin -= a[x].pin;
            remainingOutputCost -= a[x].pout * a[x].o;
            for (int v : nxt[x]) --deg[v];

            bool possible = intervalFeasible(used, pos + 1);
            if (possible && dfs(pos + 1)) return true;

            for (int v : nxt[x]) ++deg[v];
            remainingOutputCost = oldRemainingOutput;
            remainingPin = oldRemainingPin;
            prefixOutput = oldPrefix;
            currentCost = oldCost;
            order.pop_back();
            used[x] = 0;
        }
        return false;
    };

    if (intervalFeasible(used, 1) && dfs(1) && found)
        return order;
    return {};
}

// ============================================================
// Incremental neighborhood moves
// ============================================================

inline ld edgeGain(int u, int v) {
    return (u < 0 || v < 0) ? 0.0L : S[u][v];
}

inline ld edgeRisk(int u, int v) {
    return (u < 0 || v < 0) ? 0.0L : R[u][v];
}

// Try moving order[i] to position j.  Only the moved agent changes
// its relative order with the crossed block, so feasibility can be
// checked locally.  On success, the order and all objective states
// are updated atomically.
bool tryRelocate(
    vector<int>& order,
    int i,
    int j,
    ll& cost,
    ld& gain,
    ld& risk
) {
    if (i == j) return false;

    const int x = order[i];
    const int newPosX = j + 1;
    if (newPosX < a[x].l || newPosX > a[x].r) return false;

    ll deltaCost = 0;

    ld oldGain = 0, newGain = 0;
    ld oldRisk = 0, newRisk = 0;

    if (i < j) {
        // x moves right across order[i+1..j].
        for (int t = i + 1; t <= j; ++t) {
            const int y = order[t];
            const int newPosY = t; // zero-based t -> 1-based t
            if (newPosY < a[y].l || newPosY > a[y].r) return false;
            if (hasEdge[x][y]) return false; // x must stay before y
            deltaCost += a[y].o * a[x].pin - a[x].o * a[y].pin;
        }

        const int first = order[i + 1];
        const int last = order[j];
        const int prev = (i > 0 ? order[i - 1] : -1);
        const int next = (j + 1 < N ? order[j + 1] : -1);

        oldGain = edgeGain(prev, x) + edgeGain(x, first) + edgeGain(last, next);
        newGain = edgeGain(prev, first) + edgeGain(last, x) + edgeGain(x, next);
        oldRisk = edgeRisk(prev, x) + edgeRisk(x, first) + edgeRisk(last, next);
        newRisk = edgeRisk(prev, first) + edgeRisk(last, x) + edgeRisk(x, next);

    } else {
        // x moves left across order[j..i-1].
        for (int t = j; t < i; ++t) {
            const int y = order[t];
            const int newPosY = t + 2; // shifted one slot right
            if (newPosY < a[y].l || newPosY > a[y].r) return false;
            if (hasEdge[y][x]) return false; // y must stay before x
            deltaCost += a[x].o * a[y].pin - a[y].o * a[x].pin;
        }

        const int first = order[j];
        const int last = order[i - 1];
        const int prev = (j > 0 ? order[j - 1] : -1);
        const int next = (i + 1 < N ? order[i + 1] : -1);

        oldGain = edgeGain(prev, first) + edgeGain(last, x) + edgeGain(x, next);
        newGain = edgeGain(prev, x) + edgeGain(x, first) + edgeGain(last, next);
        oldRisk = edgeRisk(prev, first) + edgeRisk(last, x) + edgeRisk(x, next);
        newRisk = edgeRisk(prev, x) + edgeRisk(x, first) + edgeRisk(last, next);

    }

    const bool adjacent = (abs(i - j) == 1);
    if (adjacent) swap(order[i], order[j]);
    else {
        order.erase(order.begin() + i);
        order.insert(order.begin() + j, x);
    }

    const ll nextCost = cost + deltaCost;
    if (nextCost > B) {
        // Restore the original permutation.
        if (adjacent) swap(order[i], order[j]);
        else {
            order.erase(order.begin() + j);
            order.insert(order.begin() + i, x);
        }
        return false;
    }

    cost = nextCost;
    gain += newGain - oldGain;
    risk += newRisk - oldRisk;
    return true;
}


// Move a contiguous block [l, r] so that it starts at newStart in the
// resulting permutation. The block's internal order is preserved.
// Feasibility is checked only against the crossed segment; all other
// relative orders remain unchanged.
bool tryBlockRelocate(
    vector<int>& order,
    int l,
    int r,
    int newStart,
    ll& cost,
    ld& gain,
    ld& risk
) {
    if (l < 0 || r >= N || l > r) return false;
    const int len = r - l + 1;
    if (newStart < 0 || newStart > N - len || newStart == l) return false;

    ll deltaCost = 0;
    ld oldGain = 0, newGain = 0;
    ld oldRisk = 0, newRisk = 0;

    if (newStart > l) {
        const int k = newStart - l;
        const int crossL = r + 1;
        const int crossR = r + k;
        if (crossR >= N) return false;

        // Block shifts right by k; crossed agents shift left by len.
        for (int t = l; t <= r; ++t) {
            int x = order[t];
            int np = newStart + (t - l) + 1;
            if (np < a[x].l || np > a[x].r) return false;
        }
        for (int t = crossL; t <= crossR; ++t) {
            int y = order[t];
            int np = t - len + 1;
            if (np < a[y].l || np > a[y].r) return false;
            for (int z = l; z <= r; ++z) {
                int x = order[z];
                if (hasEdge[x][y]) return false;
                deltaCost += a[y].o * a[x].pin - a[x].o * a[y].pin;
            }
        }

        const int prev = l > 0 ? order[l - 1] : -1;
        const int first = order[l];
        const int last = order[r];
        const int crossFirst = order[crossL];
        const int crossLast = order[crossR];
        const int next = crossR + 1 < N ? order[crossR + 1] : -1;

        oldGain = edgeGain(prev, first) + edgeGain(last, crossFirst)
                + edgeGain(crossLast, next);
        newGain = edgeGain(prev, crossFirst) + edgeGain(crossLast, first)
                + edgeGain(last, next);
        oldRisk = edgeRisk(prev, first) + edgeRisk(last, crossFirst)
                + edgeRisk(crossLast, next);
        newRisk = edgeRisk(prev, crossFirst) + edgeRisk(crossLast, first)
                + edgeRisk(last, next);
    } else {
        const int crossL = newStart;
        const int crossR = l - 1;

        // Crossed agents shift right by len; block shifts left by k.
        for (int t = l; t <= r; ++t) {
            int x = order[t];
            int np = newStart + (t - l) + 1;
            if (np < a[x].l || np > a[x].r) return false;
        }
        for (int t = crossL; t <= crossR; ++t) {
            int y = order[t];
            int np = t + len + 1;
            if (np < a[y].l || np > a[y].r) return false;
            for (int z = l; z <= r; ++z) {
                int x = order[z];
                if (hasEdge[y][x]) return false;
                deltaCost += a[x].o * a[y].pin - a[y].o * a[x].pin;
            }
        }

        const int prev = crossL > 0 ? order[crossL - 1] : -1;
        const int crossFirst = order[crossL];
        const int crossLast = order[crossR];
        const int first = order[l];
        const int last = order[r];
        const int next = r + 1 < N ? order[r + 1] : -1;

        oldGain = edgeGain(prev, crossFirst) + edgeGain(crossLast, first)
                + edgeGain(last, next);
        newGain = edgeGain(prev, first) + edgeGain(last, crossFirst)
                + edgeGain(crossLast, next);
        oldRisk = edgeRisk(prev, crossFirst) + edgeRisk(crossLast, first)
                + edgeRisk(last, next);
        newRisk = edgeRisk(prev, first) + edgeRisk(last, crossFirst)
                + edgeRisk(crossLast, next);
    }

    const ll nextCost = cost + deltaCost;
    if (nextCost > B || nextCost < 0) return false;

    vector<int> block(order.begin() + l, order.begin() + r + 1);
    order.erase(order.begin() + l, order.begin() + r + 1);
    order.insert(order.begin() + newStart, block.begin(), block.end());

    cost = nextCost;
    gain += newGain - oldGain;
    risk += newRisk - oldRisk;
    return true;
}

// ============================================================
// V10: block relocation plus elapsed-time cooling by elapsed time even when proposals are infeasible.
// Incremental simulated annealing
// ============================================================

void simulatedAnnealing(vector<int> order, double seconds) {
    if (N <= 1 || seconds <= 0) return;

    ll currentCost;
    if (!validate(order, currentCost)) return;

    ld currentGain = 0, currentRisk = 0;
    for (int k = 0; k + 1 < N; ++k) {
        currentGain += S[order[k]][order[k + 1]];
        currentRisk += R[order[k]][order[k + 1]];
    }

    if (QSUM + currentGain <= 0) return;
    ld currentValue = logl(QSUM + currentGain)
                    - (ld)currentCost / (ld)B
                    - 0.002L * currentRisk;
    saveBest(order, currentCost);

    const auto start = Clock::now();
    const auto deadline = start + chrono::duration_cast<Clock::duration>(chrono::duration<double>(seconds));
    const ld START_TEMP = 0.018L;
    const ld END_TEMP = 0.00008L;

    double progress = 0.0;
    ld temperature = START_TEMP;
    unsigned long long iterations = 0;

    while (!timeUp() && Clock::now() < deadline) {
        ++iterations;

        // Cool according to wall-clock progress, not successful moves.
        // Otherwise many rejected/infeasible proposals can leave the
        // temperature much hotter than intended near the deadline.
        if ((iterations & 31ULL) == 0ULL) {
            progress = chrono::duration<double>(Clock::now() - start).count() / seconds;
            if (progress > 1.0) progress = 1.0;
            temperature = START_TEMP * powl(END_TEMP / START_TEMP, progress);
        }

        int i = 0, j = 0;
        int blockL = -1, blockR = -1, blockNewStart = -1;
        const int mode = randint(0, 99);
        bool isBlockMove = false;

        if (mode < 50) {
            // Adjacent swap.
            if (N < 2) continue;
            i = randint(0, N - 2);
            j = i + 1;
        } else if (mode < 90) {
            // Single-agent relocation, mostly local with occasional long jumps.
            i = randint(0, N - 1);
            int radius = (mode < 82 ? min(N - 1, 12) : N - 1);
            int lo = max(0, i - radius);
            int hi = min(N - 1, i + radius);
            j = randint(lo, hi);
            if (i == j) continue;
        } else {
            // Contiguous block relocation; keep blocks short to control cost.
            if (N < 3) continue;
            int maxLen = min(4, N - 1);
            int len = randint(2, maxLen);
            blockL = randint(0, N - len);
            blockR = blockL + len - 1;
            blockNewStart = randint(0, N - len);
            if (blockNewStart == blockL) continue;
            isBlockMove = true;
        }

        ll nextCost = currentCost;
        ld nextGain = currentGain;
        ld nextRisk = currentRisk;
        bool moved = isBlockMove
            ? tryBlockRelocate(order, blockL, blockR, blockNewStart,
                               nextCost, nextGain, nextRisk)
            : tryRelocate(order, i, j, nextCost, nextGain, nextRisk);
        if (!moved) continue;

        const ld base = QSUM + nextGain;
        const ld nextValue = (base > 0)
            ? logl(base) - (ld)nextCost / (ld)B - 0.002L * nextRisk
            : INF_NEG;
        const ld delta = nextValue - currentValue;

        if (delta >= 0 || rnd() < expl(delta / temperature)) {
            currentCost = nextCost;
            currentGain = nextGain;
            currentRisk = nextRisk;
            currentValue = nextValue;

            if (currentValue > bestValue) {
                saveBest(order, currentCost);
            }
        } else {
            // Apply the exact inverse move to restore the previous state.
            bool restored;
            if (isBlockMove) {
                restored = tryBlockRelocate(
                    order, blockNewStart, blockNewStart + (blockR - blockL),
                    blockL, nextCost, nextGain, nextRisk
                );
            } else {
                restored = tryRelocate(order, j, i, nextCost, nextGain, nextRisk);
            }
            if (!restored) return;
        }
    }
}

// ============================================================
// Main
// ============================================================

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    auto programStart = Clock::now();

    // Leave a small margin before the 5-second limit.
    globalDeadline = programStart + chrono::milliseconds(4750);

    if (!(cin >> N >> L0 >> B)) {
        return 0;
    }

    if (N <= 0 || B <= 0) {
        return 0;
    }

    a.resize(N);

    // Read agent parameters.
    for (int i = 0; i < N; i++) {
        cin >> a[i].q
            >> a[i].o
            >> a[i].pin
            >> a[i].pout;
    }

    // Read cooperation matrix.
    S.assign(N, vector<ld>(N));

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            cin >> S[i][j];
        }
    }

    // Read risk matrix.
    R.assign(N, vector<ld>(N));

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            cin >> R[i][j];
        }
    }

    // Read DAG edges.
    cin >> M;

    nxt.assign(N, {});
    pre.assign(N, {});
    indeg.assign(N, 0);
    hasEdge.assign(N, vector<unsigned char>(N, 0));

    for (int i = 0; i < M; i++) {
        int u, v;
        cin >> u >> v;

        --u;
        --v;

        if (u < 0 || u >= N ||
            v < 0 || v >= N ||
            u == v) {
            return 0;
        }

        nxt[u].push_back(v);
        pre[v].push_back(u);
        hasEdge[u][v] = 1;
        indeg[v]++;
    }

    // Read position intervals.
    for (int i = 0; i < N; i++) {
        cin >> a[i].l >> a[i].r;

        if (a[i].l < 1 ||
            a[i].r > N ||
            a[i].l > a[i].r) {
            return 0;
        }
    }

    initialize();

    if (!checkDAG()) {
        return 0;
    }

    // ========================================================
    // Phase 1: Construct initial solutions.
    // ========================================================

    vector<vector<int>> initialSolutions;

    const int MAX_STARTS = 8;

    // IMPORTANT: compute the construction budget AFTER input parsing.
    // Reserve time for simulated annealing and final output.
    // V5 missed two difficult cases because the short construction phase
    // failed to find any feasible seed; give construction more time.
    auto afterInput = Clock::now();
    auto remainingTime = globalDeadline - afterInput;
    // Keep a meaningful search budget even when construction struggles
    // to discover many distinct feasible seeds.
    auto reserveForSearch = chrono::milliseconds(1600);
    auto availableForConstruction =
        chrono::duration_cast<Clock::duration>(remainingTime - reserveForSearch);
    if (availableForConstruction < Clock::duration::zero()) {
        availableForConstruction = Clock::duration::zero();
    }
    auto constructionBudget = min(
        chrono::duration_cast<Clock::duration>(chrono::milliseconds(3000)),
        availableForConstruction
    );
    auto constructionDeadline = afterInput + constructionBudget;

    int strategy = 0;

    while (Clock::now() < constructionDeadline &&
           (int)initialSolutions.size() < MAX_STARTS) {

        vector<int> order =
            constructOrder(
                constructionDeadline,
                strategy
            );

        strategy = (strategy + 1) % 5;

        if ((int)order.size() != N) {
            continue;
        }

        ll cost;

        if (!validate(order, cost)) {
            continue;
        }

        saveBest(order, cost);

        bool duplicate = false;

        for (const auto& old : initialSolutions) {
            if (old == order) {
                duplicate = true;
                break;
            }
        }

        if (!duplicate) {
            initialSolutions.push_back(order);
        }
    }

    // ========================================================
    // Phase 2: Quality-first multi-start simulated annealing.
    // Give the strongest seed a larger first search window, then
    // use the remaining time to explore structurally different seeds.
    // ========================================================

    if (!initialSolutions.empty() && !timeUp()) {
        sort(initialSolutions.begin(), initialSolutions.end(),
            [](const vector<int>& x, const vector<int>& y) {
                ll cx = calculateCost(x);
                ll cy = calculateCost(y);
                return evaluate(x, cx) > evaluate(y, cy);
            });

        for (int i = 0;
             i < (int)initialSolutions.size() && !timeUp();
             ++i) {

            double remaining = chrono::duration<double>(
                globalDeadline - Clock::now()).count();
            int remainingStarts = (int)initialSolutions.size() - i;

            // The best seed receives half of the available search time;
            // later seeds share the other half (or all remaining time).
            double seconds;
            if (i == 0 && remainingStarts > 1) {
                seconds = remaining * 0.50;
            } else {
                seconds = remaining / remainingStarts;
            }
            seconds = max(0.0, seconds - 0.025);
            if (seconds <= 0.0) break;

            simulatedAnnealing(initialSolutions[i], seconds);
        }
    }

    // ========================================================
    // Phase 3: Final validation and output.
    // ========================================================

    // Last-resort bounded feasibility search. In particular, do not
    // silently emit an empty output merely because randomized greedy
    // construction failed to find a seed.
    if ((int)bestOrder.size() != N && !timeUp()) {
        vector<int> fallback = fallbackConstruct(globalDeadline - chrono::milliseconds(35));
        if ((int)fallback.size() == N) {
            ll fallbackCost;
            if (validate(fallback, fallbackCost)) saveBest(fallback, fallbackCost);
        }
    }

    if ((int)bestOrder.size() != N) {
        return 0;
    }

    ll finalCost;

    if (!validate(bestOrder, finalCost)) {
        return 0;
    }

    for (int i = 0; i < N; i++) {
        if (i) {
            cout << ' ';
        }

        cout << bestOrder[i] + 1;
    }

    cout << '\n';

    return 0;
}
