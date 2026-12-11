# -*- coding: utf-8 -*-
"""冒烟测试：同一批窗口/同一库，用一轮的二元提示词(diag.SYS)重问 deepseek，
验证二分类下降是否由"命名折叠进提示词"导致。"""
import json
import os
import sys
import random
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import exp_naming_loro as en
import exp_llm_diagnosis as diag
import exp_llm_loro as loro

OUT = os.path.join(en.ROOT, "results", "naming", "smoke_binary.jsonl")


def build_cases(grp, s):
    runs = {os.path.basename(p): p for p in loro.group_runs(grp)}
    meta = en.LIBS[f"{grp}|{s}"]
    lib_rows = meta["loro"]
    lib_files = [runs[f] for f in meta["lib_runs"]]
    test_files = [runs[f] for f in meta["test_runs"]]
    _, lib_labels, _ = en.windows_of_classed(lib_files)
    test_txns, test_labels, test_classes = en.windows_of_classed(test_files)
    rng = random.Random(f"{grp}|{s}")
    faulty = [i for i, l in enumerate(test_labels) if l == 1]
    normal = [i for i, l in enumerate(test_labels) if l == 0]
    need = min(en.N_PER_CLASS, len(faulty), len(normal))
    pick = rng.sample(normal, need) + rng.sample(faulty, need)
    cases = []
    for i in pick:
        for mode in ("nolib", "loro"):
            cases.append({"group": grp, "split": s, "idx": i,
                          "truth_bin": "faulty" if test_labels[i] == 1
                          else "normal",
                          "truth_cls": test_classes[i]
                          if test_labels[i] == 1 else "normal",
                          "window": sorted(test_txns[i]),
                          "mode": mode,
                          "library": lib_rows if mode == "loro" else []})
    return cases


def main():
    grp, s = "valve1", 0
    cases = build_cases(grp, s)
    model = "deepseek-chat"
    todo = []
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            r = json.loads(line)
            if not str(r.get("raw", "")).startswith("__ERROR__"):
                done.add((r["model"], r["idx"], r["mode"]))
    for c in cases:
        if (model, c["idx"], c["mode"]) not in done:
            d = dict(c)
            d["model"] = model
            todo.append(d)
    print("todo:", len(todo), flush=True)
    fout = open(OUT, "a", encoding="utf-8")

    def work(c):
        user = diag.user_prompt(c, bool(c["library"]))
        body = json.dumps({
            "model": c["model"],
            "messages": [{"role": "system", "content": diag.SYS},
                         {"role": "user", "content": user}],
            "temperature": 0})
        req = urllib.request.Request(
            diag.MODELS[c["model"]][0], data=body.encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {diag.MODELS[c['model']][1]}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                reply = json.loads(resp.read().decode("utf-8"))
            raw = reply["choices"][0]["message"]["content"]
        except Exception as e:
            raw = f"__ERROR__ {e}"
        rec = {"model": c["model"], "group": c["group"], "split": c["split"],
               "idx": c["idx"], "mode": c["mode"],
               "truth_bin": c["truth_bin"], "truth_cls": c["truth_cls"],
               "raw": raw}
        try:
            js = en.extract_json(raw)
            rec["diagnosis"] = (js or {}).get("diagnosis")
        except Exception:
            rec["diagnosis"] = None
        with en._lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    import urllib.request
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, todo))
    fout.close()

    recs = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    for mode in ("nolib", "loro"):
        rs = [r for r in recs if r["mode"] == mode]
        acc = sum(1 for r in rs if r.get("diagnosis") == r["truth_bin"]) \
            / max(1, len(rs))
        nn = [r for r in rs if r["truth_bin"] == "normal"]
        fpr = sum(1 for r in nn if r.get("diagnosis") == "faulty") \
            / max(1, len(nn))
        print(f"{mode}: n={len(rs)} acc={acc:.3f} fpr={fpr:.3f}")


if __name__ == "__main__":
    main()
