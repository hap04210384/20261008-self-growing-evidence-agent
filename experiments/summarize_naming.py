# -*- coding: utf-8 -*-
"""summarize_naming.py —— 汇总命名/归因实验结果。

输入：results/naming/calls.jsonl（LLM）+ baselines.json（三基线）
输出：results/naming/summary.json + 控制台表格（供手稿新表使用）

指标：
- binary: 窗口级 正常/故障 准确率与 FPR
- naming: 故障窗上的类别命名准确率（别名归一后精确匹配）+ 弃权率
- attribution: 故障窗上 归因传感器集合 vs 注入物理真值 的 Jaccard / 精确一致率
- faithfulness（LLM loro 条件）: 引用模式逐字存在于库中的比例
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from exp_naming_loro import match_class, norm_sensors, PHYS_GT, LIBS  # noqa: E402

OUTDIR = os.path.join(ROOT, "results", "naming")
CALLS = os.path.join(OUTDIR, "calls.jsonl")
BASELINES = os.path.join(OUTDIR, "baselines.json")
SUMMARY = os.path.join(OUTDIR, "summary.json")


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    u = a | b
    return len(a & b) / len(u) if u else 1.0


def agg_binary(records, key_bin):
    n = len(records)
    if not n:
        return {"n": 0}
    correct = sum(1 for r in records if r[key_bin] == r["truth_bin"])
    fp = sum(1 for r in records if r["truth_bin"] == "normal"
             and r[key_bin] == "faulty")
    nn = sum(1 for r in records if r["truth_bin"] == "normal")
    return {"n": n, "acc": correct / n, "fpr": fp / nn if nn else None}


def agg_naming(records, key_cls):
    """故障窗上的命名准确率；cls 取值已归一或为 'normal'/'unknown'。"""
    faulty = [r for r in records if r["truth_cls"] != "normal"]
    if not faulty:
        return {"n_faulty": 0}
    correct = sum(1 for r in faulty if r.get(key_cls) == r["truth_cls"])
    abstain = sum(1 for r in faulty if r.get(key_cls) in ("unknown", None))
    return {"n_faulty": len(faulty),
            "naming_acc": correct / len(faulty),
            "abstain": abstain / len(faulty)}


def agg_attr(records, key_sens):
    faulty = [r for r in records if r["truth_cls"] != "normal"]
    if not faulty:
        return {"n_faulty": 0}
    js, exact, n = [], 0, 0
    for r in faulty:
        gt = PHYS_GT[r["truth_cls"]]
        got = set(r.get(key_sens) or [])
        # 故障窗上给不出归因 = 漏报，记 0 分（否则无命中即免责，机械基线被虚高）
        n += 1
        j = jaccard(got, gt)
        js.append(j)
        if got == gt:
            exact += 1
    return {"n_faulty": len(faulty), "n_attributed": n,
            "attr_jaccard": sum(js) / n if n else None,
            "attr_exact": exact / n if n else None}


def main():
    calls = [json.loads(l) for l in open(CALLS, encoding="utf-8")]
    bl = json.load(open(BASELINES, encoding="utf-8"))

    # ---- LLM 归一 ----
    for r in calls:
        r["bin_pred"] = r.get("diagnosis")
        r["cls_norm"] = ("normal" if r.get("fault_class") == "normal"
                         else match_class(str(r.get("fault_class") or "")))
        r["sens_norm"] = sorted(norm_sensors(r.get("attributed_sensors") or []))

    summary = {"llm": {}, "baselines": {}}

    models = sorted({r["model"] for r in calls})
    for m in models:
        for mode in ("nolib", "loro"):
            recs = [r for r in calls if r["model"] == m and r["mode"] == mode]
            cell = {"binary": agg_binary(recs, "bin_pred"),
                    "naming": agg_naming(recs, "cls_norm"),
                    "attr": agg_attr(recs, "sens_norm")}
            if mode == "loro":
                libs_ok, libs_n = 0, 0
                for r in recs:
                    libpats = {x["pattern"] for x in
                               LIBS[f'{r["group"]}|{r["split"]}']["loro"]}
                    for cp in (r.get("cited_patterns") or []):
                        libs_n += 1
                        if cp in libpats:
                            libs_ok += 1
                cell["citation_faithfulness"] = (libs_ok / libs_n
                                                 if libs_n else None)
            summary["llm"][f"{m}|{mode}"] = cell

    for method in ("vote", "cba", "template"):
        for r in bl:
            r["bin_pred"] = r[method]["binary"]
            r["cls_norm"] = r[method]["cls"]
            r["sens_norm"] = r[method]["sensors"]
        summary["baselines"][method] = {
            "binary": agg_binary(bl, "bin_pred"),
            "naming": agg_naming(bl, "cls_norm"),
            "attr": agg_attr(bl, "sens_norm"),
        }

    json.dump(summary, open(SUMMARY, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # ---- 控制台表格 ----
    def fmt(x, pct=True):
        return f"{x*100:.1f}" if isinstance(x, float) else "-"

    print(f"{'method':28s} {'binAcc':>7s} {'FPR':>6s} {'nameAcc':>8s} "
          f"{'abst':>5s} {'jac':>6s} {'exact':>6s}")
    for m in models:
        for mode in ("nolib", "loro"):
            c = summary["llm"][f"{m}|{mode}"]
            print(f"{m+'|'+mode:28s} {fmt(c['binary'].get('acc')):>7s} "
                  f"{fmt(c['binary'].get('fpr')):>6s} "
                  f"{fmt(c['naming'].get('naming_acc')):>8s} "
                  f"{fmt(c['naming'].get('abstain')):>5s} "
                  f"{fmt(c['attr'].get('attr_jaccard')):>6s} "
                  f"{fmt(c['attr'].get('attr_exact')):>6s}")
    for method in ("vote", "cba", "template"):
        c = summary["baselines"][method]
        print(f"{method:28s} {fmt(c['binary'].get('acc')):>7s} "
              f"{fmt(c['binary'].get('fpr')):>6s} "
              f"{fmt(c['naming'].get('naming_acc')):>8s} "
              f"{'-':>5s} "
              f"{fmt(c['attr'].get('attr_jaccard')):>6s} "
              f"{fmt(c['attr'].get('attr_exact')):>6s}")
    print("\nsaved:", SUMMARY)


if __name__ == "__main__":
    main()
