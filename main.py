#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input) with
keys "timestamps" (elapsed days, strictly increasing) and "values" (positive
amplitudes), and writes one JSON line per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output) with keys "label" and "onset_time".

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Standard library only, deterministic, no network.

Method (robust, local, no fitting of a global model):
  1. Split off low "floor" readings logged while the machine is inactive:
     the largest multiplicative gap in the sorted values below the median
     marks the floor when the gap is >= 1.4x.
  2. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data.
  3. Estimate the level-noise scale from the spread of medians of
     overlapping 10-reading blocks over the first third of the series,
     dropping an isolated outlying cluster (a restart transient) by a
     largest-gap trim.
  4. Scan for a level jump: compare medians of adjacent windows (12
     readings, then a second pass with 5 readings for short spikes); a
     candidate needs a jump >= max(3 * level noise, 10% of the left
     level) and a two-sample z >= 4.5 on within-window scatter.
  5. Follow each candidate as an episode: if the elevation ends and the
     series returns near baseline, it is a spike when the elevation is
     multi-reading/multi-day with a clear peak, else a transient/glitch
     (scan resumes after it).  If it persists to the end it is a step or
     a sustained rise, told apart by whether the level keeps climbing in
     the last part of the series; a sharp change gets its onset refined
     to the largest 4-vs-4 reading jump nearby.
  6. A change needs >= 6 pre-onset readings spanning >= 10 days and
     >= 7 post-onset readings spanning >= 14 days, else it cannot be
     confirmed.  A clear upward departure only at the very end with 2-5
     elevated tail readings inside 7 days is insufficient_data (rule C).
     Otherwise the series is no_change.
"""

import json
import os
import statistics


def median(a):
    return statistics.median(a)


def mad_sigma(a, c):
    """Robust sigma (1.4826 * MAD) with a small relative floor."""
    if not a:
        return 0.02 * c
    m = median(a)
    return max(1.4826 * median([abs(x - m) for x in a]), 0.005 * c)


def floor_split(values):
    """Return the floor threshold, or None when there is no floor cluster.

    The largest multiplicative gap between consecutive sorted values below
    the median marks the floor when it is at least 1.4x and leaves at
    least two values below it.
    """
    s = sorted(values)
    med = median(s)
    best_r, best_j = 1.0, -1
    for j in range(len(s) - 1):
        if s[j + 1] <= med and s[j] > 0:
            r = s[j + 1] / s[j]
            if r > best_r:
                best_r, best_j = r, j
    if best_r >= 1.4 and best_j >= 1:
        return s[best_j]
    return None


def level_noise(va):
    """Spread of 10-reading block medians over the first third of the series.

    Block medians resist glitches and transients inside a block; a
    largest-gap trim drops an isolated outlying cluster of blocks (for
    example the blocks a restart transient contaminates).
    """
    n = len(va)
    m1 = max(15, n // 3)
    step = max(2, (m1 - 9) // 60) if m1 > 11 else 2
    bm = [median(va[a:a + 10]) for a in range(0, m1 - 9, step)]
    if len(bm) < 3:
        return mad_sigma(va[:m1], median(va[:m1]))
    for _ in range(2):
        srt = sorted(bm)
        gaps = [(srt[j + 1] - srt[j], j) for j in range(len(srt) - 1)]
        if not gaps:
            break
        g, j = max(gaps)
        rng = srt[-1] - srt[0]
        if rng <= 0:
            break
        if len(srt) - 1 - j <= 0.25 * len(srt) and g >= 0.5 * rng:
            bm = srt[:j + 1]
            continue
        if j + 1 <= 0.25 * len(srt) and g >= 0.5 * rng:
            bm = srt[j + 1:]
            continue
        break
    return mad_sigma(bm, median(bm))


def refine_onset(ta, va, i, w, jump):
    """Move the onset to the largest 4-vs-4 reading jump near index i.

    Only when that jump is nearly as large as the trigger jump (a sharp
    transition); for a gradual ramp the trigger onset is kept.
    """
    n = len(va)
    best_j, best_jmp = i, None
    for jj in range(i, min(i + w, n - 3) + 1):
        l2 = va[max(0, jj - 4):jj]
        r2 = va[jj:jj + 4]
        if len(l2) >= 4 and len(r2) >= 4:
            jmp = median(r2) - median(l2)
            if best_jmp is None or jmp > best_jmp:
                best_jmp, best_j = jmp, jj
    if best_jmp is not None and best_jmp >= 0.8 * jump and best_j > 0:
        return (ta[best_j - 1] + ta[best_j]) / 2
    if i > 0:
        return (ta[i - 1] + ta[i]) / 2
    return ta[0]


def tail_check(ta, va, l0, sigma):
    """Rule C: a clear upward departure only at the very end.

    2-5 elevated tail readings whose midpoint-to-end time is under 7 days
    cannot be confirmed, so the series is insufficient_data.
    """
    n = len(ta)
    conf = l0 + max(3 * sigma, 0.15 * l0)
    det = l0 + max(2 * sigma, 0.10 * l0)
    for kk in range(5, 1, -1):
        if n - kk < 1:
            continue
        tail = va[n - kk:]
        if median(tail) > conf and sum(1 for x in tail if x > det) >= kk - 1:
            if va[n - kk - 1] <= det:
                midp = (ta[n - kk - 1] + ta[n - kk]) / 2
                if ta[-1] - midp < 7:
                    return "insufficient_data"
    return "no_change"


def classify(t, v):
    thr = floor_split(v)
    ta = [x for x, y in zip(t, v) if thr is None or y > thr]
    va = [y for x, y in zip(t, v) if thr is None or y > thr]
    n = len(ta)
    if n < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None

    k = max(6, n // 4)
    l0 = median(va[:k])
    sigma = mad_sigma(va[:k], l0)
    sig_lev = level_noise(va)
    flags = {"spike_like": False, "unconfirmed": False}

    def scan(w):
        i = 8
        while i <= n - 8:
            left = va[max(0, i - w):i]
            right = va[i:i + w]
            if len(left) < 4 or len(right) < 4:
                i += 1
                continue
            lm, rm = median(left), median(right)
            jump = rm - lm
            # Cheap pre-test first; the z-test only runs on candidates.
            if jump < max(3.0 * sig_lev, 0.10 * lm):
                i += 1
                continue
            sp = ((mad_sigma(left, lm) ** 2
                   + mad_sigma(right, rm) ** 2) / 2) ** 0.5
            se = sp * (1.0 / len(left) + 1.0 / len(right)) ** 0.5
            z = jump / se if se > 0 else (999.0 if jump > 0 else 0.0)
            if z < 4.5:
                i += 1
                continue

            lb = lm
            sigb = mad_sigma(left, lm)
            onset = (ta[i - 1] + ta[i]) / 2 if i > 0 else ta[0]
            # Episode end: the level has fallen back below the
            # half-height between the baseline and the peak so far, and
            # stays there (median of the readings starting 3 past the
            # candidate end, so a window straddling the transition does
            # not count).  A mere dip during a slow rise does not end
            # the episode, because the peak so far keeps growing.
            eth = lb + 0.5 * jump
            e = n
            peak_far = median(va[max(0, i - 2):i + 1])
            for j in range(i + 1, n - 1):
                m3 = median(va[max(0, j - 2):j + 1])
                if m3 > peak_far:
                    peak_far = m3
                if va[j] < eth:
                    seg = va[j + 3:j + 10]
                    if len(seg) >= 3 and median(seg) < lb + 0.5 * (peak_far - lb):
                        e = j
                        break

            pre_ok = i >= 6 and (ta[i - 1] - ta[0] >= 10 if i > 0 else False)
            post_ok = (n - i >= 7) and (ta[-1] - ta[i] >= 14)

            if e == n:
                # Elevation persists to the end: step or sustained rise.
                post_seg = va[i + 3:] if n - i - 3 >= 5 else va[i:]
                post_level = median(post_seg)
                if not pre_ok:
                    flags["unconfirmed"] = True
                    i += 1
                    continue
                if not post_ok:
                    i += 1
                    continue
                if post_level <= lb + max(2 * sigb, 0.12 * lb):
                    i += 1
                    continue
                # Recurring operating levels look like a step at their
                # last switch: if the pre-onset stretch already holds
                # two or more high phases, this is a level pattern.
                hi_thr = lb + max(2 * sigb, 0.10 * lb)
                phases, run = 0, 0
                for x in va[:i]:
                    run = run + 1 if x > hi_thr else 0
                    if run == 3:
                        phases += 1
                if phases >= 2:
                    i += 1
                    continue
                post = va[i:]
                nl = len(post)
                # Rise vs step: compare thirds of the post-change
                # segment (the first quarter is contaminated by the
                # transition itself when the trigger fired early
                # across a gap).
                m1 = median(post[:nl // 3]) if nl >= 3 else post[0]
                m2 = median(post[nl // 3:2 * nl // 3]) if nl >= 3 else post[0]
                m3 = median(post[2 * nl // 3:]) if nl >= 3 else post[-1]
                if m3 >= 1.10 * m2 and m3 >= 1.25 * m1:
                    return "sustained_rise", onset
                if jump >= 0.5 * (post_level - lb):
                    onset = refine_onset(ta, va, i, w, jump)
                elif jump < 0.25 * (post_level - lb):
                    best_j2, best_jmp = i, jump
                    for jj in range(max(8, i), min(n - 7, i + 2000)):
                        l2 = va[max(0, jj - w):jj]
                        r2 = va[jj:jj + w]
                        if len(l2) >= 8 and len(r2) >= 8:
                            jmp = median(r2) - median(l2)
                            if jmp > best_jmp:
                                best_jmp, best_j2 = jmp, jj
                    if best_j2 > 0:
                        onset = (ta[best_j2 - 1] + ta[best_j2]) / 2
                return "step_stable", onset

            # The elevation ended: spike, or a transient/glitch to skip.
            eth2 = lb + max(2 * sigb, 0.15 * lb)
            elev = sum(1 for x in va[i:e] if x > eth2)
            ep_span = ta[e - 1] - ta[i]
            peak = max(median(va[max(0, j - 4):j + 1]) for j in range(i, e))
            after = va[e:e + 7]
            rec_level = median(after) if after else lb
            shape_ok = (elev >= 4 and ep_span >= 2.5
                        and peak >= lb + max(3 * sigb, 0.45 * lb)
                        and rec_level < lb + max(3 * sigb, 0.20 * lb))
            if shape_ok and pre_ok and post_ok:
                if flags["spike_like"]:
                    # A second spike-like bump means recurring levels,
                    # not a lone spike.
                    return "no_change", None
                if jump >= 0.5 * (peak - lb):
                    onset = refine_onset(ta, va, i, w, jump)
                return "spike_recovery", onset
            if shape_ok:
                # Spike-like but unconfirmable: remember it, keep scanning.
                flags["spike_like"] = True
            i = e  # transient/glitch: resume scanning after the episode
        return None

    for w in (12, 5):
        got = scan(w)
        if got is not None:
            return got
    if flags["spike_like"] or flags["unconfirmed"]:
        return "insufficient_data", None
    return tail_check(ta, va, l0, sigma), None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.readline())
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = json.dumps({"label": label, "onset_time": onset}) + "\n"
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(out)


if __name__ == "__main__":
    main()
