"""看模型怎么一步步做题：把每一轮说的话和数据库的返回都打印出来。
用法：python demo.py --id test-2112                                          原始模型（首页的例子）
      python demo.py --id test-2112 --adapter $SA/runs/fix_kl_lr_s0/adapter    训练后的模型
      python demo.py --db car_1 --q "How many car makers are there?"  自己提问（没有标准答案，不判分）
多个题目用逗号隔开：--id test-2112,dev-121"""

import argparse
import json
import os

from sqlenv import Judge, render


def show(t, gold=True):
    it = t["item"]
    print("=" * 80 + f"\n[{it['id']}] 数据库 {it['db_id']}\n问题：{it['question']}")
    for i, x in enumerate(t["turns"]):
        print(f"\n--- {'模型' if i % 2 == 0 else '数据库'} ---\n{x}")
    print(f"\n最终 SQL：{t['sql']}")
    if gold:
        print(f"标准 SQL：{' '.join(it['query'].split())}\n判分：exec={t['exec']} strict={t['strict']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    S = os.environ.get("SA", "")
    ap.add_argument("--id")
    ap.add_argument("--db")
    ap.add_argument("--q")
    ap.add_argument("--adapter")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--data", default=S + "/spider")
    ap.add_argument("--model", default=S + "/models/Qwen2.5-1.5B-Instruct")
    a = ap.parse_args()
    assert a.id or (a.db and a.q), "给 --id，或者同时给 --db 和 --q"
    from transformers import AutoTokenizer

    from rollout import Roller, load_llm

    llm = load_llm(a.model, rank=16 if a.adapter else 0)
    tok = AutoTokenizer.from_pretrained(a.model)
    J = Judge(a.data)
    if a.adapter:
        from peft import PeftModel

        from shared import SamplerLora, build_hf_on_vllm

        lora = SamplerLora(llm, PeftModel.from_pretrained(build_hf_on_vllm(llm, a.model), a.adapter).cuda())
    if a.id:
        by = {x["id"]: x for s in ("dev", "test", "train") for x in json.load(open(f"{a.data}/{s}.json"))}
        items = [by[i] for i in a.id.split(",")]
    else:
        items = [dict(id="自己提的问题", db_id=a.db, question=a.q, query="select 1", inst={})]
    for t in Roller(llm, tok, J, not a.single).run(items, 1, 0.0):
        show(t, gold=bool(a.id))
        if not a.id and t["sql"]:
            print("执行结果：\n" + render(J.db(a.db), t["sql"])[0])
