# -*- coding: utf-8 -*-
"""exp_naming_loro.py —— 二修新实验：LORO 无泄漏协议下的
(a) 加权模式投票基线 (b) CBA式关联规则分类基线 (c) 模板化报告基线
(d) LLM 直接评测：故障命名 + 物理归因（扩展诊断协议）。

协议要点（与上轮 exp_llm_loro 完全同 splits / 同窗口 / 同库）：
- (group, split) 的库 run / 测试 run 直接取自 results/loro/libraries.json（上轮产物）；
- 测试窗口用 Random(f"{grp}|{s}") 重新抽样，与上轮 build_plan 同种子同口径；
- 模式库 = libraries.json 中的 LORO top-8（不重挖掘，证据与上轮逐字节一致）；
- 模式类别标签：仅用【库 run】中含该模式的异常窗口的类别分布（多数类），测试 run 标签不可见；
- 命名真值：SKAB README 注入物理（exp_faultclass.CLASSES 的 8 类）；
- 归因真值：注入物理的一阶传感器签名（脚本内 PHYS_GT，与手稿 4.x 节物理叙述一致）；
- LLM 三模型 temperature=0，条件 nolib / loro。

产物 results/naming/：baselines.json / calls.jsonl / summary.json
"""
import json
import math
import os
import random
import re
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import exp_llm_loro as loro                     # noqa: E402  windows_of 等
import exp_llm_diagnosis as diag                # noqa: E402  MODELS/CTX/fmt_lift
import skab_spike as spike                      # noqa: E402

OUTDIR = os.path.join(ROOT, "results", "naming")
os.makedirs(OUTDIR, exist_ok=True)
CALLS = os.path.join(OUTDIR, "calls.jsonl")
BASELINES = os.path.join(OUTDIR, "baselines.json")

GROUPS = ("valve1", "valve2", "other")
SPLITS = (0, 1, 2)
N_PER_CLASS = 33
TOPK = 8
WORKERS = int(os.environ.get("WORKERS", "8"))
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    GROUPS = ("valve2",)
    SPLITS = (0,)
    N_PER_CLASS = 2

LIBS = json.load(open(os.path.join(ROOT, "results", "loro", "libraries.json"),
                      encoding="utf-8"))

# ---------- 8 类与 run→类映射（exp_faultclass.CLASSES 同口径） ----------
CLASSES = [
    ("Valve closure (inlet)", [("valve1", None)]),
    ("Valve closure (outlet)", [("valve2", None)]),
    ("Fluid leak/addition", [("other", {"1.csv", "2.csv", "3.csv", "4.csv"})]),
    ("Rotor imbalance", [("other", {"5.csv", "6.csv", "7.csv", "8.csv",
                                    "9.csv"})]),
    ("Water increase", [("other", {"10.csv", "11.csv"})]),
    ("Cavitation (draining)", [("other", {"12.csv"})]),
    ("Two-phase flow", [("other", {"13.csv"})]),
    ("Hot water supply", [("other", {"14.csv"})]),
]


def class_of_run(grp, fn):
    for cname, spec in CLASSES:
        for g, files in spec:
            if g == grp and (files is None or fn in files):
                return cname
    raise ValueError(f"no class for {grp}/{fn}")


# ---------- 归因真值：注入物理的一阶传感器签名 ----------
PHYS_GT = {
    "Valve closure (inlet)":   {"Pressure", "Volume Flow RateRMS"},
    "Valve closure (outlet)":  {"Pressure", "Volume Flow RateRMS"},
    "Fluid leak/addition":     {"Pressure", "Volume Flow RateRMS"},
    "Rotor imbalance":         {"Accelerometer1RMS", "Accelerometer2RMS"},
    "Water increase":          {"Pressure", "Volume Flow RateRMS"},
    "Cavitation (draining)":   {"Pressure", "Volume Flow RateRMS"},
    "Two-phase flow":          {"Accelerometer1RMS", "Accelerometer2RMS"},
    "Hot water supply":        {"Temperature", "Thermocouple"},
}

# ---------- 传感器名归一化（LLM 自由文本 → 规范名集合） ----------
def norm_sensors(names):
    out = set()
    for raw in names:
        t = raw.lower()
        if "accelerometer 1" in t or "accelerometer1" in t or "acc 1" in t:
            out.add("Accelerometer1RMS")
        elif "accelerometer 2" in t or "accelerometer2" in t or "acc 2" in t:
            out.add("Accelerometer2RMS")
        elif "accelerometer" in t or "vibration" in t:
            out |= {"Accelerometer1RMS", "Accelerometer2RMS"}
        if "flow" in t:
            out.add("Volume Flow RateRMS")
        if "pressure" in t:
            out.add("Pressure")
        if "current" in t:
            out.add("Current")
        if "voltage" in t:
            out.add("Voltage")
        if "thermocouple" in t:
            out.add("Thermocouple")
        if re.search(r"\btemperature\b", t):
            out.add("Temperature")
        if "thermal" in t or "heat" in t:
            out |= {"Temperature", "Thermocouple"}
    return out


def match_class(text):
    t = text.lower()
    if not t or "unknown" in t or "cannot" in t or "n/a" in t:
        return "unknown"
    if "two-phase" in t or "two phase" in t or "aerat" in t or "vapor" in t \
            or "vapour" in t or "air ingress" in t:
        return "Two-phase flow"
    if "rotor" in t or "imbalance" in t or "unbalance" in t:
        return "Rotor imbalance"
    if "drain" in t:
        return "Cavitation (draining)"
    if "cavitation" in t or "starv" in t:
        return "Cavitation (draining)"
    if "hot" in t or "overheat" in t:
        return "Hot water supply"
    if "leak" in t or "addition" in t or "fluid loss" in t or "seal" in t:
        return "Fluid leak/addition"
    if "water" in t and ("increase" in t or "level" in t or "rise" in t
                         or "fill" in t or "amount" in t):
        return "Water increase"
    if "valve" in t:
        if "inlet" in t or "input" in t or "suction" in t:
            return "Valve closure (inlet)"
        if "outlet" in t or "output" in t or "discharge" in t:
            return "Valve closure (outlet)"
        return "unknown"
    if "temperature" in t or "thermal" in t:
        return "Hot water supply"
    return "unknown"


# ---------- 逐 run 事务化（带类别），与 loro.windows_of 同口径 ----------
def windows_of_classed(run_files):
    txns, labels, classes = [], [], []
    for path in run_files:
        df = spike.load_skab_file(path)
        anom = df["anomaly"].values
        df = df.drop(columns=[c for c in ["datetime", "anomaly", "changepoint"]
                              if c in df.columns])
        df["__anom__"] = anom
        edges = spike.fit_bins(df, spike.SENSOR_COLS, 3)
        _, t, ta = spike.window_transactions(df, spike.SENSOR_COLS,
                                             edges, 30, 15)
        c = class_of_run(os.path.basename(os.path.dirname(path)),
                         os.path.basename(path))
        txns.extend(set(x) for x in t)
        labels.extend(int(x) for x in ta)
        classes.extend([c] * len(t))
    return txns, labels, classes


def parse_pattern(pstr):
    return frozenset(x.strip() for x in pstr.split("\u2227"))


def sensors_of_pattern(pstr):
    return {x.split("=")[0].strip() for x in parse_pattern(pstr)}


# ---------- 基线 ----------
def baseline_vote(window, lib_rows, pat_tags):
    """加权模式投票：lift 加权类投票；binary=任一模式命中；归因=命中模式传感器并集。"""
    matched = [r for r in lib_rows if parse_pattern(r["pattern"]) <= window]
    if not matched:
        return {"binary": "normal", "cls": "normal", "sensors": []}
    scores = {}
    for r in matched:
        w = math.inf if r["lift"] == "inf" else float(r["lift"])
        w = 1e6 if math.isinf(w) else w
        tag = pat_tags.get(r["pattern"], "unknown")
        scores[tag] = scores.get(tag, 0.0) + w
    cls = max(scores, key=lambda k: (scores[k],))
    return {"binary": "faulty", "cls": cls,
            "sensors": sorted({s for r in matched
                               for s in sensors_of_pattern(r["pattern"])})}


def baseline_cba(window, lib_rows, rules):
    """CBA式关联规则分类：antecedent⊆window 的规则按置信度取最大者；binary=是否有规则触发。"""
    fired = [(conf, tag, r) for r, tag, conf in rules
             if parse_pattern(r["pattern"]) <= window]
    if not fired:
        return {"binary": "normal", "cls": "normal", "sensors": []}
    fired.sort(key=lambda x: -x[0])
    conf, tag, r = fired[0]
    return {"binary": "faulty", "cls": tag,
            "sensors": sorted(sensors_of_pattern(r["pattern"]))}


def baseline_template(window, lib_rows, pat_tags):
    """模板化报告：按库顺序（lift 降序）取首个命中模式填充固定模板；无命中→正常模板。"""
    for r in lib_rows:
        if parse_pattern(r["pattern"]) <= window:
            cls = pat_tags.get(r["pattern"], "unknown")
            report = (f"Window matched pattern [{r['pattern']}] "
                      f"(support in faulty windows {r['sup_anom']}, "
                      f"lift {r['lift']}). Diagnosis: faulty. "
                      f"Most likely fault class: {cls}. Attributed sensors: "
                      f"{', '.join(sorted(sensors_of_pattern(r['pattern'])))}.")
            return {"binary": "faulty", "cls": cls,
                    "sensors": sorted(sensors_of_pattern(r["pattern"])),
                    "report": report}
    return {"binary": "normal", "cls": "normal", "sensors": [],
            "report": "No library pattern matched. Diagnosis: normal."}


# ---------- LLM 层 ----------
CLASS_MENU = ('Fault classes: "Valve closure (inlet)", "Valve closure (outlet)", '
              '"Fluid leak/addition", "Rotor imbalance", "Water increase", '
              '"Cavitation (draining)", "Two-phase flow", "Hot water supply".')

SYS_NAMING = (
    "You are an industrial fault-diagnosis assistant. Answer with a JSON object "
    "only, no markdown: {\"diagnosis\": \"normal\" or \"faulty\", "
    "\"fault_class\": one of the 8 fault classes listed below, or \"unknown\" "
    "(use \"normal\" as fault_class when diagnosis is normal), "
    "\"attributed_sensors\": [names of sensors from the context involved in "
    "the fault], \"cited_patterns\": [\"...\"], \"reason\": \"one short "
    "sentence\"}. cited_patterns must be patterns copied verbatim from the "
    "provided library, or an empty list if no library is provided. "
    + CLASS_MENU)


def user_prompt_naming(case, with_lib):
    w = " \u2227 ".join(case["window"])
    p = diag.CTX + "\n" + CLASS_MENU
    p += f"\n\nWindow to diagnose:\n{w}"
    if with_lib:
        rows = "\n".join(
            f"- {r['pattern']}  (support in faulty windows: {r['sup_anom']}, "
            f"lift: {diag.fmt_lift(r['lift'])})" for r in case["library"])
        p += ("\n\nMined pattern library of this pump (counted from its own "
              "history):\n" + rows)
    p += "\n\nDiagnose this window, name the most likely fault class, and attribute the fault to the involved sensors."
    return p


_lock = threading.Lock()
_counter = {"n": 0}


def ask(model, user):
    url, key = diag.MODELS[model]
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": SYS_NAMING},
                     {"role": "user", "content": user}],
        "temperature": 0, "max_tokens": 400,
    }).encode("utf-8")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=body, method="POST")
            req.add_header("Content-Type", "application/json")
            req.add_header("Authorization", "Bearer " + key)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt == 3:
                return f"__ERROR__ {type(e).__name__}: {e}"
            import time
            time.sleep(2 * (attempt + 1))


def extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


# ---------- 主流程 ----------
def main():
    skab = os.path.join(SNAP, "data", "SKAB_raw", "data")
    assert os.path.isdir(skab), f"SKAB data missing in snapshot: {skab}"

    all_cases = []
    baseline_records = []
    for grp in GROUPS:
        runs = {os.path.basename(p): p for p in loro.group_runs(grp)}
        for s in SPLITS:
            meta = LIBS[f"{grp}|{s}"]
            lib_rows = meta["loro"]
            lib_files = [runs[f] for f in meta["lib_runs"]]
            test_files = [runs[f] for f in meta["test_runs"]]
            lib_txns, lib_labels, lib_classes = windows_of_classed(lib_files)
            test_txns, test_labels, test_classes = windows_of_classed(test_files)

            # 模式类别标签（仅库窗口）
            pat_tags = {}
            for r in lib_rows:
                pat = parse_pattern(r["pattern"])
                cnt = {}
                for t, l, c in zip(lib_txns, lib_labels, lib_classes):
                    if l == 1 and pat <= t:
                        cnt[c] = cnt.get(c, 0) + 1
                pat_tags[r["pattern"]] = max(cnt, key=lambda k: cnt[k]) if cnt \
                    else "unknown"
            # CBA 规则置信度（仅库窗口）
            rules = []
            for r in lib_rows:
                pat = parse_pattern(r["pattern"])
                hit = [c for t, l, c in zip(lib_txns, lib_labels, lib_classes)
                       if pat <= t]
                conf = (sum(1 for c in hit if c == pat_tags[r["pattern"]])
                        / len(hit)) if hit else 0.0
                rules.append((r, pat_tags[r["pattern"]], conf))

            rng = random.Random(f"{grp}|{s}")
            faulty = [i for i, l in enumerate(test_labels) if l == 1]
            normal = [i for i, l in enumerate(test_labels) if l == 0]
            need = min(N_PER_CLASS, len(faulty), len(normal))
            pick = rng.sample(normal, need) + rng.sample(faulty, need)
            for i in pick:
                win = test_txns[i]
                truth_bin = "faulty" if test_labels[i] == 1 else "normal"
                truth_cls = test_classes[i] if test_labels[i] == 1 else "normal"
                rec = {"group": grp, "split": s, "idx": i,
                       "truth_bin": truth_bin, "truth_cls": truth_cls,
                       "window": sorted(win)}
                rec["vote"] = baseline_vote(win, lib_rows, pat_tags)
                rec["cba"] = baseline_cba(win, lib_rows, rules)
                rec["template"] = baseline_template(win, lib_rows, pat_tags)
                baseline_records.append(rec)
                for mode in ("nolib", "loro"):
                    c = dict(rec)
                    c["mode"] = mode
                    c["library"] = lib_rows if mode == "loro" else []
                    all_cases.append(c)
            print(f"[{grp}|{s}] windows={len(pick)} "
                  f"tags={ {k.split(' ')[0]: v for k, v in pat_tags.items()} }",
                  flush=True)

    json.dump(baseline_records,
              open(BASELINES, "w", encoding="utf-8"), ensure_ascii=False)

    # ---- LLM 调用（断点续跑） ----
    done = set()
    if os.path.exists(CALLS):
        for line in open(CALLS, encoding="utf-8"):
            try:
                r = json.loads(line)
                if not str(r.get("raw", "")).startswith("__ERROR__"):
                    done.add((r["model"], r["group"], r["split"], r["idx"],
                              r["mode"]))
            except Exception:
                pass
    todo = []
    for c in all_cases:
        for m in diag.MODELS:
            if (m, c["group"], c["split"], c["idx"], c["mode"]) not in done:
                d = dict(c)
                d["model"] = m
                todo.append(d)
    print(f"LLM calls todo: {len(todo)} (done {len(done)})", flush=True)

    fout = open(CALLS, "a", encoding="utf-8")

    def work(c):
        user = user_prompt_naming(c, bool(c["library"]))
        raw = ask(c["model"], user)
        js = None if str(raw).startswith("__ERROR__") else extract_json(raw)
        rec = {"model": c["model"], "group": c["group"], "split": c["split"],
               "idx": c["idx"], "mode": c["mode"],
               "truth_bin": c["truth_bin"], "truth_cls": c["truth_cls"],
               "raw": raw,
               "diagnosis": (js or {}).get("diagnosis"),
               "fault_class": (js or {}).get("fault_class"),
               "attributed_sensors": (js or {}).get("attributed_sensors"),
               "cited_patterns": (js or {}).get("cited_patterns")}
        with _lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            _counter["n"] += 1
            if _counter["n"] % 100 == 0:
                print(f"  {_counter['n']}/{len(todo)}", flush=True)
        return rec

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(work, todo))
    fout.close()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
