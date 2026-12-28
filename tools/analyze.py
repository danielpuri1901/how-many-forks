"""A result block (tools/report.py) -> table, chart and the result section of the README.

  python3 tools/analyze.py results/gpu.txt            write results/summary.csv, results/chart.svg, README.md
  python3 tools/analyze.py results/gpu.txt --check    fail if the committed files differ
  python3 tools/analyze.py results/cpu-check.txt --print   only print the table
"""
import hashlib
import math
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FORKS = [1, 2, 4, 8, 16, 64]


def parse(path):
    text = pathlib.Path(path).read_text().replace("\r", "")
    found = re.search(r"BEGIN HOW-MANY-FORKS\n(.*?)END HOW-MANY-FORKS sha256=([0-9a-f]{64})", text, re.S)
    body, digest = found.group(1), found.group(2)
    if hashlib.sha256(body.encode()).hexdigest() != digest:
        sys.exit("the block does not match its sha256: it was not copied exactly")
    meta, steps, moves = "", {}, []
    for line in body.splitlines():
        if line.startswith("m "):
            meta = line[2:]
        elif line.startswith("s,"):
            k, *values = line.split(",")[1:]
            steps[int(k)] = [float(v) for v in values]
        else:
            for part in line.split(";"):
                f = part.split(",")
                shares = [int(v) / 1000 for v in f[7:]]
                moves.append({"truth": float(f[2]), "half1": float(f[3]), "half2": float(f[4]),
                              "p": float(f[6]), "fork": shares[0:6], "atstate": shares[6:12],
                              "fromstart": shares[12:18]})
    return meta, steps, moves


def interval(values, seed=0, resamples=10000):
    """95% percentile bootstrap of the mean, resampling moves. fsum gives the same digits in every Python version."""
    rng, n = random.Random(seed), len(values)
    means = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return math.fsum(values) / n, means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def table(moves):
    rows = []
    for i, k in enumerate(FORKS):
        row = {"forks": k}
        for method in ("fork", "atstate", "fromstart"):
            row[method] = interval([m[method][i] for m in moves])
        row["difference"] = interval([m["fork"][i] - m["atstate"][i] for m in moves])
        rows.append(row)
    return rows


def verdict(rows, moves):
    halves = sum((m["half1"] > 0) != (m["half2"] > 0) for m in moves)
    if len(moves) < 30:
        return f"No conclusion: only {len(moves)} decisive moves, and the plan asks for 30."
    lines = []
    mean, low, high = rows[FORKS.index(8)]["difference"]
    if low > 0:
        lines.append("**At 8 forks, forks beat whole-run credit that starts at the same state and uses the same number of steps.**")
    else:
        lines.append("**The forks failed the rule that was fixed before the run.**\n"
                     "At 8 forks they do not beat whole-run credit that starts at the same state and uses the same number of steps.")
    lines.append(f"The right sign: {100 * rows[FORKS.index(8)]['fork'][0]:.1f}% with forks, "
                 f"{100 * rows[FORKS.index(8)]['atstate'][0]:.1f}% with whole-run credit, "
                 f"{100 * rows[FORKS.index(8)]['fromstart'][0]:.1f}% with the usual GRPO credit from the start of the game.")
    lines.append(f"Forks minus whole-run credit: {100 * mean:+.1f} points (95% interval {100 * low:+.1f} to {100 * high:+.1f}).")
    if halves:
        lines.append(f"The truth failed: its two halves disagree on {halves} decisive moves.")
    else:
        lines.append(f"The two halves of the truth agree on all {len(moves)} decisive moves.")
    enough = [r["forks"] for r in rows if r["fork"][0] >= 0.95]
    lines.append(f"Forks needed for a share of 95%: {enough[0]}." if enough
                 else "No fork count up to 64 reaches a share of 95%.")
    return "\n".join(lines)


def by_likelihood(moves):
    """Not in the plan: the same comparison for the rarer and the likelier half of the decisive moves."""
    order, half = sorted(moves, key=lambda m: m["p"]), len(moves) // 2
    out = ["### Seen after the run", "",
           "This split was not in the plan, so treat it as a lead and not as a test.",
           "We sorted the decisive moves by how likely the policy was to pick them and cut the list in half.", "",
           "| Moves | Policy picks the move | Forks, N = 8 | Whole-run credit | Difference in points |", "|---|---|---|---|---|"]
    for name, group in (("rarer half", order[:half]), ("likelier half", order[half:])):
        i = FORKS.index(8)
        mean, low, high = interval([m["fork"][i] - m["atstate"][i] for m in group])
        out.append(f"| {name} | {100 * group[0]['p']:.0f}% to {100 * group[-1]['p']:.0f}% | "
                   f"{show(interval([m['fork'][i] for m in group]))} | {show(interval([m['atstate'][i] for m in group]))} | "
                   f"{100 * mean:+.1f} ({100 * low:+.1f} to {100 * high:+.1f}) |")
    return "\n".join(out + ["", "A likely reason: whole runs from the state rarely try a rare move, so few runs show what it leads to.",
                            "A fork always tries it.",
                            "For a likely move, whole runs try it often, and the same runs also give the average to compare with."])


def show(value):
    mean, low, high = value
    return f"{100 * mean:.1f} ({100 * low:.1f} to {100 * high:.1f})"


def markdown(rows, steps):
    out = ["| Forks per side | Steps per estimate | Forks | Whole-run credit, same budget | GRPO from game start |",
           "|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['forks']} | {steps[r['forks']][0]:.0f} | {show(r['fork'])} | "
                   f"{show(r['atstate'])} | {show(r['fromstart'])} |")
    return "\n".join(out)


def chart(rows):
    width, height, left, top = 640, 360, 60, 20
    x = lambda i: left + i * (width - left - 30) / (len(FORKS) - 1)
    y = lambda share: top + (1 - share) / 0.6 * (height - top - 80)  # 40% to 100%
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif" '
             f'font-size="13"><rect width="{width}" height="{height}" fill="white"/>']
    for share in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        parts.append(f'<line x1="{left}" x2="{width - 30}" y1="{y(share):.1f}" y2="{y(share):.1f}" stroke="#ddd"/>'
                     f'<text x="{left - 8}" y="{y(share) + 4:.1f}" text-anchor="end">{share:.0%}</text>')
    for i, k in enumerate(FORKS):
        parts.append(f'<text x="{x(i):.1f}" y="{height - 62}" text-anchor="middle">{k}</text>')
    parts.append(f'<text x="{width / 2}" y="{height - 44}" text-anchor="middle">forks per side (equal step budget)</text>')
    series = [("fork", "#1f4fd8", "forks"), ("atstate", "#d9480f", "whole-run credit"),
              ("fromstart", "#777", "GRPO from game start")]
    for n, (key, colour, name) in enumerate(series):
        points = " ".join(f"{x(i):.1f},{y(max(r[key][0], 0.4)):.1f}" for i, r in enumerate(rows))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for i, r in enumerate(rows):
            _, low, high = r[key]
            parts.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(max(low, 0.4)):.1f}" '
                         f'y2="{y(max(high, 0.4)):.1f}" stroke="{colour}" stroke-width="2"/>')
        parts.append(f'<rect x="{60 + 190 * n}" y="{height - 26}" width="12" height="12" fill="{colour}"/>'
                     f'<text x="{78 + 190 * n}" y="{height - 16}">{name}</text>')
    return "".join(parts) + "</svg>\n"


def outputs(path):
    meta, steps, moves = parse(path)
    rows = table(moves)
    summary = "forks,method,share,low,high,steps\n" + "".join(
        f"{r['forks']},{m},{r[m][0]:.4f},{r[m][1]:.4f},{r[m][2]:.4f},{steps[r['forks']][j]:.1f}\n"
        for r in rows for j, m in enumerate(("fork", "atstate", "fromstart")))
    finished, planned = (re.search(rf"\b{key}=(\d+)", meta).group(1) for key in ("moves", "states"))
    coverage = f"The run finished {int(finished):,} of {int(planned):,} moves, and {len(moves)} of them are decisive."
    section = (f"<!-- results:start -->\n{coverage}\n{verdict(rows, moves)}\n\n![Share of decisive moves with the right sign]"
               f"(results/chart.svg)\n\n{markdown(rows, steps)}\n\n"
               f"Each share is a percentage with its 95% interval over {len(moves)} decisive moves.\n\n"
               f"{by_likelihood(moves)}\n"
               f"<!-- results:end -->")
    readme = (ROOT / "README.md").read_text()
    readme, count = re.subn(r"<!-- results:start -->.*?<!-- results:end -->", lambda _: section, readme, flags=re.S)
    assert count == 1, "README.md has no result markers"
    return {"results/summary.csv": summary, "results/chart.svg": chart(rows), "README.md": readme}


if __name__ == "__main__":
    if "--print" in sys.argv:
        meta, steps, moves = parse(sys.argv[1])
        print(meta)
        if moves:
            rows = table(moves)
            print(markdown(rows, steps))
            print(verdict(rows, moves))
    else:
        for name, text in outputs(sys.argv[1]).items():
            if "--check" in sys.argv:
                assert (ROOT / name).read_text() == text, f"{name} does not match {sys.argv[1]}"
            else:
                (ROOT / name).write_text(text)
