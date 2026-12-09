"""Exact 0/1 knapsack solver, built for speed in pure Python (stdlib only).

Reads the single batch file in /input/<id>.in and writes one optimal
value per case to /output/<id>.out.

Every case is guaranteed to fall in at least one fast regime, so the
solver picks its method per case after filtering unusable items
(weight > capacity, or value 0):

  * everything fits (total usable weight <= W)  -> sum of values, O(n)
  * capacity DP    when n * W is the smallest work estimate
  * value DP       when n * total value is smallest
  * meet-in-the-middle when n <= 30 and both DP estimates are large

DP loops track the reachable frontier (max weight / value seen so far)
so early items do not scan the whole table.
"""

import os
from bisect import bisect_right

INF = 1 << 62


def solve_capacity(items, W):
    """DP over capacities; items is a list of (weight, value)."""
    dp = [0] * (W + 1)
    hi = 0  # highest capacity reachable so far
    for w, v in items:
        if w > W:
            continue
        top = hi + w
        if top > W:
            top = W
        # walk capacities descending so each item is used at most once
        for c in range(top, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
        hi = top
    # dp[c] holds the best value at exactly weight c; the optimum may
    # leave capacity unused, so take the max over all c <= W
    return max(dp)


def solve_value(items, total_value):
    """DP over values: dp[v] = minimum weight achieving value v."""
    dp = [INF] * (total_value + 1)
    dp[0] = 0
    hi = 0
    for w, v in items:
        if v == 0:
            continue
        top = hi + v
        for x in range(top, v - 1, -1):
            nw = dp[x - v] + w
            if nw < dp[x]:
                dp[x] = nw
        hi = top
    return dp, hi


def mitm(items, W):
    """Meet-in-the-middle exact solver for small n."""
    half = len(items) // 2

    def subsets(part):
        out = [(0, 0)]
        for w, v in part:
            out += [(sw + w, sv + v) for sw, sv in out if sw + w <= W]
        return out

    left = subsets(items[:half])
    right = subsets(items[half:])
    # prune right: sort by weight, keep only value-record breakers
    right.sort()
    pruned_w = []
    pruned_v = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            pruned_w.append(w)
            pruned_v.append(v)
    ans = 0
    for w, v in left:
        i = bisect_right(pruned_w, W - w) - 1
        if i >= 0:
            cand = v + pruned_v[i]
            if cand > ans:
                ans = cand
    return ans


def solve_case(items, W):
    # filter: too heavy never fits; zero value never helps
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    n = len(usable)
    if n == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    cap_cost = n * W
    val_cost = n * total_v
    if n <= 30 and cap_cost > 2_000_000 and val_cost > 2_000_000:
        return mitm(usable, W)
    if cap_cost <= val_cost:
        return solve_capacity(usable, W)
    dp, hi = solve_value(usable, total_v)
    # largest value whose minimum weight fits (dp is not monotone; scan
    # from the top — hi is small whenever this method was chosen)
    for x in range(hi, 0, -1):
        if dp[x] <= W:
            return x
    return 0


def main():
    in_dir = "/input"
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    name = names[0]
    ident = name[:-3]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            items.append((nums[pos], nums[pos + 1]))
            pos += 2
        out_lines.append(str(solve_case(items, W)))
    os.makedirs("/output", exist_ok=True)
    with open(f"/output/{ident}.out", "w") as fh:
        fh.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
