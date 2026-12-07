"""Merge longdoc_qa.py JSON outputs into one seed-complete table.

Built for quota-limited Colab: run one seed per session, download each JSON,
then combine them locally. Later files win when the same (arm, seed) pair
appears twice, so re-running a seed is safe.

    python merge_longdoc.py s0.json s1.json s2.json \
        --out merged.json --md merged.md

Arms do not need the same number of seeds. A single-seed arm prints its value
without a ± and the footer lists the seeds actually present per arm.
"""
import argparse
import json
import sys

from longdoc_qa import markdown, print_table, summarize

ARM_ORDER = {"palimpsest10": 0, "dense10": 1, "dense50": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--md", default="")
    args = ap.parse_args()

    results, index = [], {}
    for path in args.jsons:
        with open(path, encoding="utf-8") as f:
            blob = json.load(f)
        for r in blob.get("results", []):
            key = (r.get("arm"), r.get("seed"))
            if key in index:
                print(f"replace {key} from {path}", file=sys.stderr)
                results[index[key]] = r
            else:
                index[key] = len(results)
                results.append(r)

    results.sort(key=lambda r: (r.get("seed", 0),
                                ARM_ORDER.get(r.get("arm"), 9)))

    print_table(results)
    md = markdown(results)

    counts = {}
    for r in results:
        counts[r.get("arm")] = counts.get(r.get("arm"), 0) + 1
    if len(set(counts.values())) > 1:
        lines = md.splitlines()
        if lines and lines[-1].startswith("_mean ± std"):
            lines[-1] = ("_seeds: " + ", ".join(f"{a} {n}" for a, n in
                                                counts.items()) + "._")
            md = "\n".join(lines)

    print("\n" + md)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"results": results, "summary": summarize(results),
                       "markdown": md}, f, indent=2)
        print(f"\nwrote {args.out}")
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
