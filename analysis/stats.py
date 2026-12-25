"""比较两组模型，给出差值和 95% 区间。只用 CPU。
  python analysis/stats.py test sft_fix_s0.multi,sft_fix_s1.multi fix_kl_lr_s0.multi,fix_kl_lr_s1.multi [strict]
第一个参数是数据集，后面两个是要比较的两组，同一组的多个种子用逗号隔开，最后是比较哪一项（见 pack_scores.py）。

多个种子先按题取平均，再做配对自助法。按数据库整组重采样：同一个库的题目难度相关，按题重采样会低估误差。
"""

import json
import os
import sys
from collections import defaultdict

import numpy as np

RES = os.environ.get("RES", "results")


class Scores:
    """逐题成绩，来自 $RES/scores_<数据集>.json，格式见 pack_scores.py。模型名带评测方式，例如 fix_kl_lr_s0.multi。"""

    def __init__(self, split):
        d = json.load(open(f"{RES}/scores_{split}.json", encoding="utf-8"))
        self.items, self.models = d["items"], d["models"]

    def _items(self, name):
        return self.items["errset" if name.endswith(".errset") else "all"]

    def summary(self, name):
        return self.models[name]["summary"]

    def digits(self, name, key):
        """每道题一个数，顺序和 items 一致。"""
        return [int(c) for c in self.models[name][key]]

    def by_question(self, names, key):
        """几个种子按题取平均：{题号: 平均}，以及 {题号: 数据库}"""
        D, db = defaultdict(list), {}
        for name in names:
            it = self._items(name)
            for q, b, v in zip(it["id"], it["db"], self.digits(name, key)):
                D[q].append(float(v))
                db[q] = b
        return {q: float(np.mean(v)) for q, v in D.items()}, db

    def compare(self, a, b, key="strict", key_b=None, B=10000, seed=0):
        """b 减 a。a、b 是模型名的列表；key_b 不给就和 key 一样。"""
        A, db = self.by_question(a, key)
        C, _ = self.by_question(b, key_b or key)
        ids = sorted(A.keys() & C.keys())
        assert len(ids) == len(A) == len(C), "两组题目不一致"
        by_db = defaultdict(list)
        for q in ids:
            by_db[db[q]].append(C[q] - A[q])
        s = np.array([sum(v) for v in by_db.values()])
        n = np.array([len(v) for v in by_db.values()])
        pick = np.random.default_rng(seed).integers(0, len(s), (B, len(s)))
        lo, hi = np.percentile(s[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
        mean = lambda D: np.mean([D[q] for q in ids])
        return dict(a=mean(A), b=mean(C), diff=s.sum() / n.sum(), lo=lo, hi=hi, n=len(ids), dbs=len(s))


if __name__ == "__main__":
    split, a, b = sys.argv[1:4]
    key = sys.argv[4] if len(sys.argv) > 4 else "strict"
    r = Scores(split).compare(a.split(","), b.split(","), key)
    print(
        f"{key}: {r['a']:.3f} -> {r['b']:.3f}，差 {r['diff'] * 100:+.1f} 个点，"
        f"95% 区间 [{r['lo'] * 100:+.1f}, {r['hi'] * 100:+.1f}]（{r['n']} 题，{r['dbs']} 个库）"
    )
