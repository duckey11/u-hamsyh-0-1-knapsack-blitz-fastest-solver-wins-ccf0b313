"""Exact 0/1 knapsack solver (make.fun bounty).

Reads one batch of cases from /input/<id>.in and writes one answer per
case to /output/<id>.out.  Standard input is closed and standard output
is not read, so everything goes through files.

Method choice per case (n = usable items, tw/tv = their total weight /
value, W = capacity):
  * everything fits            -> sum of values
  * n <= 30                    -> meet in the middle (when cheapest)
  * n * W small                -> DP over capacity (C-speed map/max)
  * n * tv small               -> DP over value (min weight per value)
  * Pareto frontier            -> tried first on large DP cases, with an
                                  early abort to the DP when its projected
                                  cost exceeds the DP budget; exact in all
                                  cases, and the fallback when no DP fits
Items of value 0 are dropped (they can never raise the answer) and, when
W is small and n is large, only the best floor(W/w) items of each weight w
are kept (an optimal solution can use at most that many of weight w, and
would use the best ones).  Both reductions are exact.
"""

import os
from bisect import bisect_right

INF = 1 << 62


def dp_cap(items, W):
    # dp[c] = best value with total weight at most c.
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = list(map(max, dp[w:], map(v.__add__, dp[:W + 1 - w])))
    return dp[W]


def dp_val(items, W, tv):
    # dp[v] = least weight achieving exactly value v.
    dp = [INF] * (tv + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = list(map(min, dp[v:], map(w.__add__, dp[:tv + 1 - v])))
    good = [v for v, wt in enumerate(dp) if wt <= W]
    return good[-1] if good else 0


def mitm(items, W):
    n = len(items)
    h = n // 2
    left = [(0, 0)]
    for w, v in items[:h]:
        left += [(sw + w, sv + v) for sw, sv in left]
    right = [(0, 0)]
    for w, v in items[h:]:
        right += [(sw + w, sv + v) for sw, sv in right]
    # Right half: sort by weight, retain prefix-max values only.
    right = sorted(p for p in right if p[0] <= W)
    bw = []
    bv = []
    best = -1
    for sw, sv in right:
        if sv > best:
            best = sv
            bw.append(sw)
            bv.append(sv)
    ans = 0
    for sw, sv in left:
        if sw <= W:
            i = bisect_right(bw, W - sw) - 1
            if i >= 0:
                t = sv + bv[i]
                if t > ans:
                    ans = t
    return ans


def frontier(items, W):
    # Exact Pareto frontier: (weight, value) pairs no other pair beats.
    pts = [(0, 0)]
    for w, v in items:
        new = [(pw + w, pv + v) for pw, pv in pts if pw + w <= W]
        merged = sorted(pts + new)
        out = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                best = pv
                if out and out[-1][0] == pw:
                    out[-1] = (pw, pv)
                else:
                    out.append((pw, pv))
        pts = out
    return pts[-1][1] if pts else 0


def frontier_limited(items, W, budget):
    """Frontier with an early abort: returns (answer, True) when it
    finishes, (None, False) when its projected cost (in DP-cell
    equivalents, one counted pair-op ~ 2 cells) would exceed budget,
    so the caller can fall back to the DP method with little waste."""
    n = len(items)
    cap = min(W, sum(v for _, v in items)) + 1
    pts = [(0, 0)]
    spent = 0
    for k, (w, v) in enumerate(items, 1):
        if len(pts) > 65536:
            return None, False
        new = [(pw + w, pv + v) for pw, pv in pts if pw + w <= W]
        merged = sorted(pts + new)
        out = []
        best = -1
        for pw, pv in merged:
            if pv > best:
                best = pv
                if out and out[-1][0] == pw:
                    out[-1] = (pw, pv)
                else:
                    out.append((pw, pv))
        spent += len(pts) + len(new)
        pts = out
        if k < n:
            f_now = len(pts)
            f_proj = f_now * n // k
            if f_proj > cap:
                f_proj = cap
            remain = (n - k) * (f_now + f_proj) // 2
            if (spent + remain) * 2 > budget:
                return None, False
    return (pts[-1][1] if pts else 0), True


def solve(items, W, tw, tv):
    n = len(items)
    if n == 0:
        return 0
    if tw <= W:
        return tv
    cw = n * W
    cv = n * tv
    if n <= 30:
        # 2^(n/2) subsets, each ~40x the cost of one C-level DP cell.
        cm = (1 << (n // 2)) * 40
        if cm <= cw and cm <= cv:
            return mitm(items, W)
    # Cheaper DP; if it is ineligible, try the other one.
    if cw <= cv:
        best, use_cap = cw, True
        if best > 2000000:
            best, use_cap = cv, False
    else:
        best, use_cap = cv, False
        if best > 2000000:
            best, use_cap = cw, True
    if best <= 2000000 and best > 20000:
        # Try the Pareto frontier first (often much faster on random
        # data); it aborts early to the DP when its projected cost
        # exceeds the DP budget.  Value-DP cells cost ~4/3 of a
        # capacity-DP cell (big-int weights), so scale its budget.
        budget = best if use_cap else best * 4 // 3
        ans, done = frontier_limited(items, W, budget)
        if done:
            return ans
        return dp_cap(items, W) if use_cap else dp_val(items, W, tv)
    if best <= 2000000:
        return dp_cap(items, W) if use_cap else dp_val(items, W, tv)
    return frontier(items, W)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0]
    i = 1
    out = []
    append = out.append
    for _ in range(t):
        n_in = nums[i]
        W = nums[i + 1]
        i += 2
        items = []
        iappend = items.append
        tw = 0
        tv = 0
        for _ in range(n_in):
            w = nums[i]
            v = nums[i + 1]
            i += 2
            if w <= W and v:
                iappend((w, v))
                tw += w
                tv += v
        n = len(items)
        if n > 0 and W <= 100000 and n > 4 * W and n * W > 200000:
            # Keep only the best floor(W/w) items of each weight w.
            groups = {}
            for w, v in items:
                g = groups.get(w)
                if g is None:
                    groups[w] = [v]
                else:
                    g.append(v)
            items = []
            iappend = items.append
            tw = 0
            tv = 0
            for w, vs in groups.items():
                vs.sort(reverse=True)
                for v in vs[:W // w]:
                    iappend((w, v))
                    tw += w
                    tv += v
        append(str(solve(items, W, tw, tv)))
    stem = name[:-3] if name.endswith(".in") else name
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + stem + ".out", "w") as f:
        f.write("\n".join(out))
        f.write("\n")


main()
