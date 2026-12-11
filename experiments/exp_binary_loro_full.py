# -*- coding: utf-8 -*-
"""exp_binary_loro_full.py —— 二修补跑：全量 594 窗口 × 3 模型 × nolib/loro，
用一轮的二元提示词（diag.SYS，诊断专用协议），与 baselines 同窗口对比二分类。
与 exp_naming_loro 同 splits / 同窗口 / 同库，仅 system/user prompt 为二元版。
产物：results/naming/calls_binary.jsonl（断点续跑）"""
import json
import os
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import exp_naming_loro as en
import exp_llm_diagnosis as diag
import exp_llm_loro as loro

OUT = os.path.join(en.ROOT, "results", "naming", "calls_binary.jsonl")
WORKERS = int(os.environ.get("WORKERS", "8"))


def build_cases(grp, s):
    runs = {os.path.basename(p): p for p in loro.group_runs(grp)}
    meta = en.LIBS[f"{grp}|{s}"]
    lib_rows = meta["loro"]
    lib_files = [runs[f] for f in meta["lib_runs"]]
    test_files = [runs[f] for f in meta["test_runs"]]
    test_txns, test_labels, test_classes = en.windows_of_classed(test_files)
    import random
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


_lock = threading.Lock()
_counter = {"n": 0}


def main():
    all_cases = []
    for grp in en.GROUPS:
        for s in en.SPLITS:
            all_cases.extend(build_cases(grp, s))
    todo = []
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            try:
                r = json.loads(line)
                if not str(r.get("raw", "")).startswith("__ERROR__"):
                    done.add((r["model"], r["group"], r["split"], r["idx"],
                              r["mode"]))
            except Exception:
                pass
    for c in all_cases:
        for m in diag.MODELS:
            if (m, c["group"], c["split"], c["idx"], c["mode"]) not in done:
                d = dict(c)
                d["model"] = m
                todo.append(d)
    print(f"LLM binary calls todo: {len(todo)} (done {len(done)})",
          flush=True)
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
                     "Authorization":
                         f"Bearer {diag.MODELS[c['model']][1]}"})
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
            rec["cited_patterns"] = (js or {}).get("cited_patterns")
        except Exception:
            rec["diagnosis"] = None
        with _lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            _counter["n"] += 1
            if _counter["n"] % 200 == 0:
                print(f"  {_counter['n']}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(work, todo))
    fout.close()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
