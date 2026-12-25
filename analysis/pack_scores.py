"""把逐题评测压成一个小文件：python analysis/pack_scores.py test|val
原始的逐题文件在 $SA/evals/，含每道题的完整对话，一个数据集就有一两百 MB，没有上传。
汇总表和置信区间只需要“每道题对没对、查了几次”，压缩后不到 1 MB，放进仓库，没有显卡和数据也能重算（report.py、stats.py）。

输出 $RES/scores_<数据集>.json：
  items   每种评测的题号和所属数据库。multi 和 single 是同一批题；errset 是固定的一批报错现场
  models  "模型.评测方式" -> 汇总数（summary）和逐题成绩。逐题成绩是一个字符串，第 i 个字符对应 items 里的第 i 题：
            strict / exec     判对没有（原始库和改动库都一致 / 只看原始库）
            first_strict      假如只交第一条 SQL，判对没有
            explicit          最后有没有明确交出 SQL
            calls             真正执行了几次查询
            again             第一次查成功以后，有没有继续查
            tried, readable   写了几次工具调用；其中标准解析器读得出几次
"""

import glob
import json
import os
import re
import sys

from sqlenv import hermes, parse

META = "model data split mode adapter out limit kv_gb seqs rank temperature max_calls save_errset errset parser n_samples".split()


def pack(path, mode):
    """一个逐题文件 -> (题号, 数据库, 各项逐题成绩)"""
    ids, dbs, S = [], [], {}
    for line in open(path, encoding="utf-8"):
        t = json.loads(line)
        ids.append(t["id"])
        dbs.append(t["db_id"])
        row = dict(strict=t["strict"], exec=t["exec"])
        if mode in ("multi", "errset"):
            ran = [ok for _, ok in t["sqls"]]
            wrote = [
                x for x in t["turns"][::2] if parse(x)[0] in ("call", "bad")
            ]  # 偶数位是模型写的，奇数位是数据库返回的
            row.update(
                first_strict=t["first_strict"],
                explicit=t["explicit"],
                calls=t["calls"],
                again=True in ran and ran.index(True) + 1 < len(ran),
                tried=len(wrote),
                readable=sum(map(hermes, wrote)),
            )
        for k, v in row.items():
            assert 0 <= int(v) <= 9
            S.setdefault(k, []).append(str(int(v)))
    return ids, dbs, {k: "".join(v) for k, v in S.items()}


def main(split):
    src = os.environ["SA"] + "/evals"
    res = os.environ.get("RES", "results")
    items, models = {}, {}
    prefixes = {"test": ["test_"], "val": ["val_", "std_"]}[split]  # std_：换成标准解析器，在验证集上重测
    for f in sorted(x for p in prefixes for x in glob.glob(f"{src}/{p}*.jsonl")):
        base = os.path.basename(f)[: -len(".jsonl")]
        name = base if base.startswith("std_") else base[len(split) + 1 :]
        if re.search(r"_n\d+\.single$", name):  # 投票用的多次采样，只收投票后的结果
            continue
        name = name.replace(".single.vote", ".vote")
        mode = name.rsplit(".", 1)[1]
        ids, dbs, scores = pack(f, mode)
        kind = "errset" if mode == "errset" else "all"
        if kind not in items:
            items[kind] = dict(id=ids, db=dbs)
        assert items[kind]["id"] == ids, f"{name} 的题目和别的模型不一样"
        if mode == "vote":
            T = [json.loads(x) for x in open(f, encoding="utf-8")]
            n = len(T)
            summary = dict(
                n=n,
                strict=sum(t["strict"] for t in T) / n,
                exec=sum(t["exec"] for t in T) / n,
                gen_tok=sum(t["n_gen"] for t in T) / n,
            )
        else:
            summary = json.load(open(f.replace(".jsonl", ".summary.json"), encoding="utf-8"))
            summary = {k: v for k, v in summary.items() if k not in META}
            summary["n"] = len(ids)  # 早先几份汇总里的 n 记的是每题采样几次，统一成题数
        models[name] = dict(summary=summary, **scores)
    out = f"{res}/scores_{split}.json"
    row = lambda d: ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in d.items())
    with open(out, "w", encoding="utf-8", newline="\n") as w:
        w.write(
            '{\n "items": {\n' + row(items) + '\n },\n "models": {\n' + row(dict(sorted(models.items()))) + "\n }\n}\n"
        )
    print(out, len(models), "份评测", os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1])
