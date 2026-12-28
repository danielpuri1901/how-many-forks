"""results.csv (one line per move) -> the short block that is read off the notebook's log page."""
import csv
import hashlib
import sys

FORKS = [1, 2, 4, 8, 16, 64]
METHODS = ["fork", "atstate", "fromstart"]


def block(path, meta=()):
    text = open(path).read()
    lines = text[: text.rfind("\n") + 1].splitlines()  # a killed program may leave half a line
    notes = [line[2:] for line in lines if line.startswith("# ")]
    rows = list(csv.DictReader(line for line in lines if not line.startswith("#")))
    decisive = [r for r in rows if r["decisive"] == "1"]
    gap = max((abs(float(r["truth"]) - float(r["exact"])) / (float(r["se"]) + 1e-4) for r in rows), default=0)
    out = ["m " + " ".join([*meta, *notes, f"moves={len(rows)}", f"decisive={len(decisive)}",
                            f"max_gap_to_exact_in_se={gap:.2f}"])]
    for k in FORKS:  # mean simulated steps per estimate
        steps = [sum(float(r[f"{m}steps{k}"]) for r in decisive) / max(len(decisive), 1) for m in METHODS]
        out.append(f"s,{k}," + ",".join(f"{v:.1f}" for v in steps))
    moves = []
    for r in decisive:  # shares of repeats with the right sign, in thousandths
        shares = [str(round(1000 * float(r[m + str(k)]))) for m in METHODS for k in FORKS]
        moves.append(",".join(["d", r["state"], r["truth"], r["half1"], r["half2"], r["exact"],
                               f"{float(r['p_action']):.3f}", *shares]))
    per_line = max(1, -(-len(moves) // 180))
    out += [";".join(moves[i : i + per_line]) for i in range(0, len(moves), per_line)]
    body = "".join(line + "\n" for line in out)
    digest = hashlib.sha256(body.encode()).hexdigest()
    return f"BEGIN HOW-MANY-FORKS\n{body}END HOW-MANY-FORKS sha256={digest}\n"


if __name__ == "__main__":
    print(block(sys.argv[1], sys.argv[2:]), end="")
