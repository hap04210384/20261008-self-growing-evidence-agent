# -*- coding: utf-8 -*-
"""A5 差分测试扩展版：三个测试族
  A: 均匀随机小库 (100 cases)
  B: tie密集库——项概率从离散集合抽样制造大量同支持度 (100 cases)
  C: 手工构造（含编辑反例） (6 cases)
判定基准：Proposition 1 精确语义（A1报告第一节四条件）。输出 results JSON + 汇总。
"""
import itertools, json, os, random, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXE = os.path.join(ROOT, "code", "engine_anyfim", "code",
                   "AnyFIM-Anytime", "AnytimeMining", "AnytimeMining.exe")
WORK = os.path.join(ROOT, "results", "prop1_differential")
os.makedirs(WORK, exist_ok=True)


def parse_stages(result_file):
    text = open(result_file, encoding="utf-8", errors="replace").read()
    stages = []
    for m in re.finditer(r"=+ (\d+)th stage MFIs Number: (\d+) =+\n(.*?)(?=\n=+|\Z)", text, re.S):
        sets = []
        for lm in re.finditer(r"\{([^}]*)\}\s+support:", m.group(3)):
            sets.append(tuple(sorted(int(x) for x in lm.group(1).split())))
        stages.append(sets)
    return stages


def expected_emission(db, universe, theta, G):
    """Prop.1 精确语义：X⊆G, σ(X)≥θ, max(X)∈U_k, 无G中e使σ(X∪{e})≥θ。"""
    G = sorted(G)
    cache = {}
    def supp(x):
        x = frozenset(x)
        if x not in cache:
            cache[x] = sum(1 for t in db if x <= t)
        return cache[x]
    out = []
    for r in range(1, len(G) + 1):
        for c in itertools.combinations(G, r):
            if max(c) not in universe or supp(c) < theta:
                continue
            if any(supp(set(c) | {e}) >= theta for e in G if e not in c):
                continue
            out.append((tuple(sorted(c)), supp(c)))
    return sorted(out)


def run_one(db, tag):
    fpath = os.path.join(WORK, f"a5_{tag}.txt")
    with open(fpath, "w") as f:
        f.write("\n".join(" ".join(map(str, sorted(t))) for t in db) + "\n")
    items = sorted({i for t in db for i in t})
    subprocess.run([EXE, fpath, str(len(items))], capture_output=True, text=True, timeout=180)
    stages = parse_stages(f"{fpath}-{len(items)}-stages=Results.txt")
    freq = {i: sum(1 for t in db if i in t) for i in items}
    order = sorted(items, key=lambda i: (-freq[i], i))
    G = [i for i in items if freq[i] >= freq[order[-1]]]
    n_stage = 0
    for k, emitted in enumerate(stages, start=1):
        n_stage += 1
        exp = expected_emission(db, order[:k], freq[order[k - 1]], G)
        emi_sorted = sorted((x, None) for x in emitted)
        if [x for x, _ in emi_sorted] != [x for x, _ in exp]:
            return False, n_stage, f"stage{k} mismatch: exp={exp} emi={emitted}"
        if len(emi_sorted) != len(set(x for x, _ in emi_sorted)):
            return False, n_stage, f"stage{k} has within-round duplicates"
    return True, n_stage, ""


def gen_uniform(rng):
    n_items = rng.randint(3, 8)
    n_trans = rng.randint(6, 20)
    items = list(range(1, n_items + 1))
    db = []
    for _ in range(n_trans):
        t = {i for i in items if rng.random() < rng.uniform(0.3, 0.9)}
        db.append(t if t else {rng.choice(items)})
    return db


def gen_tiedense(rng):
    """项参与概率取自离散集合 → 大量项同频数 → tie group 密集。"""
    n_items = rng.randint(4, 8)
    n_trans = rng.randint(8, 24)
    items = list(range(1, n_items + 1))
    probs = [rng.choice([0.25, 0.4, 0.55, 0.7]) for _ in items]
    db = []
    for _ in range(n_trans):
        t = {i for i in items if rng.random() < probs[i - 1]}
        db.append(t if t else {rng.choice(items)})
    return db


def main():
    rng = random.Random(20261211)
    cases = []
    for i in range(100):
        cases.append((f"u{i:03d}", gen_uniform(rng), "uniform"))
    for i in range(100):
        cases.append((f"t{i:03d}", gen_tiedense(rng), "tie-dense"))
    cases.append(("editor_example", [ {1,2,3},{1,2},{1,2},{1},{2} ], "handcrafted"))
    cases.append(("hc_two_item", [ {1,2},{1,2},{1},{1} ], "handcrafted"))
    cases.append(("hc_isolate", [ {1,2},{1,2},{3},{4} ], "handcrafted"))
    cases.append(("hc_boundary", [ {1,2,3},{1,2,3},{1,2,3},{1,2},{1,3},{2,3},{1},{2},{3},{4} ], "handcrafted"))
    cases.append(("hc_chain4", [ {1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2,3,4},{1,2},{1,2},{1,3},{2,4},{1},{2},{3},{4} ], "handcrafted"))
    cases.append(("hc_alltie", [ {1},{2},{3},{4},{1,2},{3,4},{1,2,3,4} ], "handcrafted"))

    results, total_stages, fails = [], 0, 0
    for tag, db, fam in cases:
        ok, ns, msg = run_one(db, tag)
        total_stages += ns
        if not ok:
            fails += 1
            print(f"[FAIL] {tag} ({fam}): {msg}")
        results.append({"tag": tag, "family": fam, "items": len({i for t in db for i in t}),
                        "trans": len(db), "stages": ns, "pass": ok, "msg": msg})
    summary = {"cases": len(cases), "failed": fails, "total_stages": total_stages,
               "families": {"uniform": 100, "tie-dense": 100, "handcrafted": 6}}
    with open(os.path.join(WORK, "a5_differential_results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
