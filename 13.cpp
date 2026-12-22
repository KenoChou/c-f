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
#include <cstdlib>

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
// ============================================================

bool intervalFeasible(
    const vector<unsigned char>& used,
    int nextPosition
) {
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
            if (!used[u]) {
                ++deg[v];
            }
        }

        if (deg[v] == 0) {
            que.push(v);
        }
    }

    while (!que.empty()) {
        int u = que.front();
        que.pop();

        topo.push_back(u);

        for (int v : nxt[u]) {
            if (used[v]) continue;

            earliest[v] = max(
                earliest[v],
                earliest[u] + 1
            );

            if (--deg[v] == 0) {
                que.push(v);
            }
        }
    }

    if ((int)topo.size() != remaining) {
        return false;
    }

    for (int v : topo) {
        if (earliest[v] > latest[v]) {
            return false;
        }
    }

    for (int z = (int)topo.size() - 1; z >= 0; --z) {
        int u = topo[z];

        for (int v : nxt[u]) {
            if (used[v]) continue;

            latest[u] = min(
                latest[u],
                latest[v] - 1
            );
        }

        if (earliest[u] > latest[u]) {
            return false;
        }
    }

    vector<pair<int, int>> jobs;
    jobs.reserve(remaining);

    for (int v : topo) {
        jobs.push_back({
            earliest[v],
            latest[v]
        });
    }

    sort(jobs.begin(), jobs.end());

    priority_queue<
        int,
        vector<int>,
        greater<int>
    > pq;

    int idx = 0;
    int pos = nextPosition;
    const int sz = (int)jobs.size();

    while (idx < sz || !pq.empty()) {
        while (idx < sz && jobs[idx].first <= pos) {
            pq.push(jobs[idx].second);
            ++idx;
        }

        if (pq.empty()) {
            if (idx < sz) return false;
            break;
        }

        int deadline = pq.top();
        pq.pop();

        if (deadline < pos) {
            return false;
        }

        ++pos;
    }

    return true;
}

// ============================================================
// Cost calculation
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

            ll lowerBound =
                newCurrentCost
                + (L0 + newPrefix) * futurePin
                + newRemainingOutput;

            if (lowerBound > B) {
                continue;
            }

            ld value = 0;

            if (last != -1) {
                ld oldBase = QSUM + currentGain;
                ld newBase = oldBase + S[last][x];

                if (newBase <= 0) {
                    continue;
                }

                if (oldBase > 0) {
                    value +=
                        logl(newBase) - logl(oldBase);
                }

                value -= 0.002L * R[last][x];
            }

            value -= (ld)deltaCost / (ld)B;

            if (strategy == 1) {
                value -= 0.0001L * a[x].o;
            } else if (strategy == 2) {
                value -= 0.0001L * a[x].pin;
            } else if (strategy == 3) {
                value -= 0.001L * (a[x].r - k);
            } else if (strategy == 4) {
                value -= 1000.0L * (a[x].r - k);
                value -= 0.000001L * a[x].l;
            }

            value += (rnd() - 0.5L) * 0.02L;

            candidates.push_back({
                value,
                x
            });
        }

        if (candidates.empty()) {
            return {};
        }

        auto candidateCmp = [](
            const Candidate& x,
            const Candidate& y
        ) {
            return x.value > y.value;
        };

        int candidateCount = (int)candidates.size();
        int limit = min(8, candidateCount);

        if (candidateCount > limit) {
            nth_element(
                candidates.begin(),
                candidates.begin() + limit,
                candidates.end(),
                candidateCmp
            );
        }

        sort(
            candidates.begin(),
            candidates.begin() + limit,
            candidateCmp
        );

        int chosen = -1;

        for (int j = 0; j < limit; j++) {
            int x = candidates[j].id;

            used[x] = 1;

            if (intervalFeasible(used, k + 1)) {
                chosen = x;
                break;
            }

            used[x] = 0;
        }

        if (chosen == -1 && limit < candidateCount) {
            sort(
                candidates.begin() + limit,
                candidates.end(),
                candidateCmp
            );

            for (int j = limit;
                 j < candidateCount;
                 j++) {

                if (Clock::now() >= deadline) {
                    break;
                }

                int x = candidates[j].id;

                used[x] = 1;

                if (intervalFeasible(used, k + 1)) {
                    chosen = x;
                    break;
                }

                used[x] = 0;
            }
        }

        if (chosen == -1) {
            return {};
        }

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
// Edge helpers
// ============================================================

inline ld edgeGain(int u, int v) {
    return (u < 0 || v < 0)
        ? 0.0L
        : S[u][v];
}

inline ld edgeRisk(int u, int v) {
    return (u < 0 || v < 0)
        ? 0.0L
        : R[u][v];
}

// ============================================================
// Single-agent relocation
// ============================================================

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

    if (newPosX < a[x].l ||
        newPosX > a[x].r) {
        return false;
    }

    ll deltaCost = 0;

    ld oldGain = 0, newGain = 0;
    ld oldRisk = 0, newRisk = 0;

    if (i < j) {
        for (int t = i + 1; t <= j; ++t) {
            const int y = order[t];
            const int newPosY = t;

            if (newPosY < a[y].l ||
                newPosY > a[y].r) {
                return false;
            }

            if (hasEdge[x][y]) {
                return false;
            }

            deltaCost +=
                a[y].o * a[x].pin
                - a[x].o * a[y].pin;
        }

        const int first = order[i + 1];
        const int last = order[j];

        const int prev =
            (i > 0 ? order[i - 1] : -1);

        const int next =
            (j + 1 < N ? order[j + 1] : -1);

        oldGain =
            edgeGain(prev, x)
            + edgeGain(x, first)
            + edgeGain(last, next);

        newGain =
            edgeGain(prev, first)
            + edgeGain(last, x)
            + edgeGain(x, next);

        oldRisk =
            edgeRisk(prev, x)
            + edgeRisk(x, first)
            + edgeRisk(last, next);

        newRisk =
            edgeRisk(prev, first)
            + edgeRisk(last, x)
            + edgeRisk(x, next);

    } else {
        for (int t = j; t < i; ++t) {
            const int y = order[t];
            const int newPosY = t + 2;

            if (newPosY < a[y].l ||
                newPosY > a[y].r) {
                return false;
            }

            if (hasEdge[y][x]) {
                return false;
            }

            deltaCost +=
                a[x].o * a[y].pin
                - a[y].o * a[x].pin;
        }

        const int first = order[j];
        const int last = order[i - 1];

        const int prev =
            (j > 0 ? order[j - 1] : -1);

        const int next =
            (i + 1 < N ? order[i + 1] : -1);

        oldGain =
            edgeGain(prev, first)
            + edgeGain(last, x)
            + edgeGain(x, next);

        newGain =
            edgeGain(prev, x)
            + edgeGain(x, first)
            + edgeGain(last, next);

        oldRisk =
            edgeRisk(prev, first)
            + edgeRisk(last, x)
            + edgeRisk(x, next);

        newRisk =
            edgeRisk(prev, x)
            + edgeRisk(x, first)
            + edgeRisk(last, next);
    }

    const bool adjacent = (abs(i - j) == 1);

    if (adjacent) {
        swap(order[i], order[j]);
    } else {
        order.erase(order.begin() + i);
        order.insert(order.begin() + j, x);
    }

    const ll nextCost = cost + deltaCost;

    if (nextCost > B) {
        if (adjacent) {
            swap(order[i], order[j]);
        } else {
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

// ============================================================
// Block relocation
//
// dest is an insertion gap in the ORIGINAL order.
//
// Left:
//   Original: P C A N
//   New:      P A C N
//
// Right:
//   Original: P A C N
//   New:      P C A N
// ============================================================

bool tryBlockRelocate(
    vector<int>& order,
    int l,
    int r,
    int dest,
    ll& cost,
    ld& gain,
    ld& risk
) {
    if (l < 0 || r >= N || l > r ||
        dest < 0 || dest > N) {
        return false;
    }

    const int len = r - l + 1;

    // Insertion inside the block or directly adjacent.
    if (dest >= l && dest <= r + 1) {
        return false;
    }

    ll blockPin = 0;
    ll blockOutput = 0;

    for (int i = l; i <= r; ++i) {
        const int x = order[i];

        blockPin += a[x].pin;
        blockOutput += a[x].o;
    }

    ll crossedPin = 0;
    ll crossedOutput = 0;

    ld oldGain = 0;
    ld newGain = 0;
    ld oldRisk = 0;
    ld newRisk = 0;

    ll deltaCost = 0;

    if (dest < l) {
        // ----------------------------------------------------
        // Move block left.
        // ----------------------------------------------------

        const int cL = dest;
        const int cR = l - 1;

        const int firstC = order[cL];
        const int lastC = order[cR];

        const int firstA = order[l];
        const int lastA = order[r];

        const int prev =
            (cL > 0 ? order[cL - 1] : -1);

        const int next =
            (r + 1 < N ? order[r + 1] : -1);

        for (int t = cL; t <= cR; ++t) {
            const int y = order[t];

            const int newPosY = t + len + 1;

            if (newPosY < a[y].l ||
                newPosY > a[y].r) {
                return false;
            }

            crossedPin += a[y].pin;
            crossedOutput += a[y].o;
        }

        for (int t = l; t <= r; ++t) {
            const int x = order[t];

            const int newPosX =
                dest + (t - l) + 1;

            if (newPosX < a[x].l ||
                newPosX > a[x].r) {
                return false;
            }
        }

        // Moving A before C must not violate C -> A.
        for (int t = l; t <= r; ++t) {
            const int x = order[t];

            for (int z = cL; z <= cR; ++z) {
                const int y = order[z];

                if (hasEdge[y][x]) {
                    return false;
                }
            }
        }

        // A moves from after C to before C.
        deltaCost =
            blockOutput * crossedPin
            - blockPin * crossedOutput;

        oldGain =
            edgeGain(prev, firstC)
            + edgeGain(lastC, firstA)
            + edgeGain(lastA, next);

        newGain =
            edgeGain(prev, firstA)
            + edgeGain(lastA, firstC)
            + edgeGain(lastC, next);

        oldRisk =
            edgeRisk(prev, firstC)
            + edgeRisk(lastC, firstA)
            + edgeRisk(lastA, next);

        newRisk =
            edgeRisk(prev, firstA)
            + edgeRisk(lastA, firstC)
            + edgeRisk(lastC, next);

        if (cost + deltaCost > B) {
            return false;
        }

        rotate(
            order.begin() + dest,
            order.begin() + l,
            order.begin() + r + 1
        );

    } else {
        // ----------------------------------------------------
        // Move block right.
        // ----------------------------------------------------

        const int cL = r + 1;
        const int cR = dest - 1;

        if (cL > cR) {
            return false;
        }

        const int crossedLen = cR - cL + 1;

        const int firstA = order[l];
        const int lastA = order[r];

        const int firstC = order[cL];
        const int lastC = order[cR];

        const int prev =
            (l > 0 ? order[l - 1] : -1);

        const int next =
            (dest < N ? order[dest] : -1);

        for (int t = cL; t <= cR; ++t) {
            const int y = order[t];

            const int newPosY = t - len + 1;

            if (newPosY < a[y].l ||
                newPosY > a[y].r) {
                return false;
            }

            crossedPin += a[y].pin;
            crossedOutput += a[y].o;
        }

        for (int t = l; t <= r; ++t) {
            const int x = order[t];

            const int newPosX =
                t + crossedLen + 1;

            if (newPosX < a[x].l ||
                newPosX > a[x].r) {
                return false;
            }
        }

        // Moving A after C must not violate A -> C.
        for (int t = l; t <= r; ++t) {
            const int x = order[t];

            for (int z = cL; z <= cR; ++z) {
                const int y = order[z];

                if (hasEdge[x][y]) {
                    return false;
                }
            }
        }

        deltaCost =
            blockPin * crossedOutput
            - blockOutput * crossedPin;

        oldGain =
            edgeGain(prev, firstA)
            + edgeGain(lastA, firstC)
            + edgeGain(lastC, next);

        newGain =
            edgeGain(prev, firstC)
            + edgeGain(lastC, firstA)
            + edgeGain(lastA, next);

        oldRisk =
            edgeRisk(prev, firstA)
            + edgeRisk(lastA, firstC)
            + edgeRisk(lastC, next);

        newRisk =
            edgeRisk(prev, firstC)
            + edgeRisk(lastC, firstA)
            + edgeRisk(lastA, next);

        if (cost + deltaCost > B) {
            return false;
        }

        rotate(
            order.begin() + l,
            order.begin() + r + 1,
            order.begin() + dest
        );
    }

    cost += deltaCost;
    gain += newGain - oldGain;
    risk += newRisk - oldRisk;

    return true;
}

// ============================================================
// Simulated annealing - V12
// ============================================================

void simulatedAnnealing(
    vector<int> order,
    double seconds
) {
    if (N <= 1 || seconds <= 0) {
        return;
    }

    ll currentCost;

    if (!validate(order, currentCost)) {
        return;
    }

    ld currentGain = 0;
    ld currentRisk = 0;

    for (int k = 0; k + 1 < N; ++k) {
        currentGain +=
            S[order[k]][order[k + 1]];

        currentRisk +=
            R[order[k]][order[k + 1]];
    }

    if (QSUM + currentGain <= 0) {
        return;
    }

    ld currentValue =
        logl(QSUM + currentGain)
        - (ld)currentCost / (ld)B
        - 0.002L * currentRisk;

    saveBest(order, currentCost);

    const auto start = Clock::now();

    const auto deadline =
        start
        + chrono::duration_cast<Clock::duration>(
            chrono::duration<double>(seconds)
        );

    const ld START_TEMP = 0.018L;
    const ld END_TEMP = 0.00008L;

    ld temperature = START_TEMP;

    unsigned long long iterations = 0;

    while (!timeUp() && Clock::now() < deadline) {
        ++iterations;

        if ((iterations & 31ULL) == 0ULL) {
            ld progress =
                chrono::duration<ld>(
                    Clock::now() - start
                ).count() / seconds;

            progress = min(
                1.0L,
                max(0.0L, progress)
            );

            temperature =
                START_TEMP
                * powl(
                    END_TEMP / START_TEMP,
                    progress
                );
        }

        const int moveType = randint(0, 99);

        ll nextCost = currentCost;
        ld nextGain = currentGain;
        ld nextRisk = currentRisk;

        bool moved = false;
        bool isBlockMove = false;

        int singleI = -1;
        int singleJ = -1;

        int inverseL = -1;
        int inverseR = -1;
        int inverseDest = -1;

        // ----------------------------------------------------
        // 15%: adjacent swap.
        // ----------------------------------------------------

        if (moveType < 15) {
            singleI = randint(0, N - 2);
            singleJ = singleI + 1;

            moved = tryRelocate(
                order,
                singleI,
                singleJ,
                nextCost,
                nextGain,
                nextRisk
            );
        }

        // ----------------------------------------------------
        // 30%: local relocation.
        // ----------------------------------------------------

        else if (moveType < 45) {
            singleI = randint(0, N - 1);

            const int radius = min(N - 1, 28);

            const int lo = max(
                0,
                singleI - radius
            );

            const int hi = min(
                N - 1,
                singleI + radius
            );

            singleJ = randint(lo, hi);

            if (singleI != singleJ) {
                moved = tryRelocate(
                    order,
                    singleI,
                    singleJ,
                    nextCost,
                    nextGain,
                    nextRisk
                );
            }
        }

        // ----------------------------------------------------
        // 10%: global relocation.
        // ----------------------------------------------------

        else if (moveType < 55) {
            singleI = randint(0, N - 1);
            singleJ = randint(0, N - 1);

            if (singleI != singleJ) {
                moved = tryRelocate(
                    order,
                    singleI,
                    singleJ,
                    nextCost,
                    nextGain,
                    nextRisk
                );
            }
        }

        // ----------------------------------------------------
        // 45%: block relocation.
        // ----------------------------------------------------

        else {
            if (N < 3) {
                continue;
            }

            const int maxLen = min(10, N - 1);
            const int lengthType = randint(0, 99);

            int len;

            if (lengthType < 50) {
                len = randint(2, min(3, maxLen));
            } else if (lengthType < 85) {
                len = randint(2, min(6, maxLen));
            } else {
                len = randint(2, maxLen);
            }

            const int l = randint(0, N - len);
            const int r = l + len - 1;

            int dest;

            if (rnd() < 0.5L) {
                if (l == 0) {
                    continue;
                }

                dest = randint(0, l - 1);
            } else {
                if (r + 1 >= N) {
                    continue;
                }

                dest = randint(r + 2, N);
            }

            moved = tryBlockRelocate(
                order,
                l,
                r,
                dest,
                nextCost,
                nextGain,
                nextRisk
            );

            if (moved) {
                isBlockMove = true;

                const int crossedLen =
                    (dest < l)
                        ? l - dest
                        : dest - r - 1;

                if (dest < l) {
                    // After left move:
                    // [A][C] -> move A after C.
                    inverseL = dest;
                    inverseR = dest + len - 1;
                    inverseDest = l + len;
                } else {
                    // After right move:
                    // [C][A] -> move A before C.
                    inverseL = l + crossedLen;
                    inverseR = inverseL + len - 1;
                    inverseDest = l;
                }
            }
        }

        if (!moved) {
            continue;
        }

        // ----------------------------------------------------
        // Evaluate candidate.
        // ----------------------------------------------------

        const ld base = QSUM + nextGain;

        const ld nextValue = (base > 0)
            ? logl(base)
                - (ld)nextCost / (ld)B
                - 0.002L * nextRisk
            : INF_NEG;

        const ld delta =
            nextValue - currentValue;

        const bool accepted =
            delta >= 0 ||
            rnd() < expl(delta / temperature);

        if (accepted) {
            currentCost = nextCost;
            currentGain = nextGain;
            currentRisk = nextRisk;
            currentValue = nextValue;

            if (currentValue > bestValue) {
                saveBest(order, currentCost);
            }
        } else {
            // ------------------------------------------------
            // Roll back using exact inverse operation.
            // ------------------------------------------------

            bool restored = false;

            if (isBlockMove) {
                restored = tryBlockRelocate(
                    order,
                    inverseL,
                    inverseR,
                    inverseDest,
                    nextCost,
                    nextGain,
                    nextRisk
                );
            } else {
                restored = tryRelocate(
                    order,
                    singleJ,
                    singleI,
                    nextCost,
                    nextGain,
                    nextRisk
                );
            }

            if (!restored) {
                return;
            }
        }
    }
}

// ============================================================
// Main
// ============================================================

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    const auto programStart = Clock::now();

    globalDeadline =
        programStart + chrono::milliseconds(4750);

    if (!(cin >> N >> L0 >> B)) {
        return 0;
    }

    if (N <= 0 || B <= 0) {
        return 0;
    }

    a.resize(N);

    // --------------------------------------------------------
    // Read agent parameters.
    // --------------------------------------------------------

    for (int i = 0; i < N; i++) {
        cin >> a[i].q
            >> a[i].o
            >> a[i].pin
            >> a[i].pout;
    }

    // --------------------------------------------------------
    // Read cooperation matrix.
    // --------------------------------------------------------

    S.assign(N, vector<ld>(N));

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            cin >> S[i][j];
        }
    }

    // --------------------------------------------------------
    // Read risk matrix.
    // --------------------------------------------------------

    R.assign(N, vector<ld>(N));

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            cin >> R[i][j];
        }
    }

    // --------------------------------------------------------
    // Read DAG edges.
    // --------------------------------------------------------

    cin >> M;

    nxt.assign(N, {});
    pre.assign(N, {});
    indeg.assign(N, 0);

    hasEdge.assign(
        N,
        vector<unsigned char>(N, 0)
    );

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

    // --------------------------------------------------------
    // Read position intervals.
    // --------------------------------------------------------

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

    const auto afterInput = Clock::now();

    auto remainingTime =
        globalDeadline - afterInput;

    const auto reserveForSearch =
        chrono::milliseconds(1600);

    auto availableForConstruction =
        chrono::duration_cast<Clock::duration>(
            remainingTime - reserveForSearch
        );

    if (availableForConstruction <
        Clock::duration::zero()) {
        availableForConstruction =
            Clock::duration::zero();
    }

    auto constructionBudget = min(
        chrono::duration_cast<Clock::duration>(
            chrono::milliseconds(3000)
        ),
        availableForConstruction
    );

    const auto constructionDeadline =
        afterInput + constructionBudget;

    int strategy = 0;

    while (
        Clock::now() < constructionDeadline &&
        (int)initialSolutions.size() < MAX_STARTS
    ) {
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
    // Phase 2: Multi-start simulated annealing.
    // ========================================================

    if (!initialSolutions.empty() && !timeUp()) {
        sort(
            initialSolutions.begin(),
            initialSolutions.end(),
            [](const vector<int>& x,
               const vector<int>& y) {

                ll cx = calculateCost(x);
                ll cy = calculateCost(y);

                return evaluate(x, cx)
                     > evaluate(y, cy);
            }
        );

        for (
            int i = 0;
            i < (int)initialSolutions.size() && !timeUp();
            ++i
        ) {
            double remaining =
                chrono::duration<double>(
                    globalDeadline - Clock::now()
                ).count();

            int remainingStarts =
                (int)initialSolutions.size() - i;

            double seconds;

            if (i == 0 && remainingStarts > 1) {
                seconds = remaining * 0.50;
            } else {
                seconds = remaining / remainingStarts;
            }

            seconds = max(0.0, seconds - 0.025);

            if (seconds <= 0.0) {
                break;
            }

            simulatedAnnealing(
                initialSolutions[i],
                seconds
            );
        }
    }

    // ========================================================
    // Phase 3: Final validation and output.
    // ========================================================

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