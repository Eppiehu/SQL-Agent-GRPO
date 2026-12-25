"""评测。python eval.py --data D --split val --mode multi|single [--adapter A] --out x.jsonl [--limit N] [--n 4 --temperature 1]"""

import argparse
import json
import os
import time

from rollout import Roller, load_llm, summary
from sqlenv import Judge


def dump(T, path, meta):
    s = dict(meta, n_samples=meta["n"], **summary(T))
    json.dump(s, open(path.replace(".jsonl", ".summary.json"), "w"), indent=1)
    keys = (
        "sql",
        "status",
        "exec",
        "strict",
        "explicit",
        "first",
        "first_exec",
        "first_strict",
        "sqls",
        "calls",
        "errs",
        "bad",
        "turns",
    )
    with open(path, "w") as f:
        for t in T:
            f.write(
                json.dumps(
                    {k: t[k] for k in keys if k in t}
                    | dict(
                        id=t["item"]["id"],
                        db_id=t["item"]["db_id"],
                        question=t["item"]["question"],
                        gold=t["item"]["query"],
                        n_gen=sum(t["m"]),
                        n_all=len(t["p"]) + len(t["c"]),
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("SA", "") + "/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--mode", default="multi,single")
    ap.add_argument("--adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kv_gb", type=float, default=1.2)
    ap.add_argument("--seqs", type=int, default=96, help="同时生成多少条")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--max_calls", type=int, default=3)
    ap.add_argument("--save_errset", help="把本次多轮评测中第一次报错的现场存成固定错误集")
    ap.add_argument("--errset", help="再从这批固定的报错现场接着采样，比较改错能力")
    ap.add_argument(
        "--parser",
        choices=["loose", "hermes"],
        default="loose",
        help="loose = 自己写的宽松解析；hermes = 标准解析器读不出来的调用不执行，返回报错",
    )
    a = ap.parse_args()
    from transformers import AutoTokenizer

    items = json.load(open(f"{a.data}/{a.split}.json"))[: a.limit or None]
    llm = load_llm(a.model, rank=a.rank if a.adapter else 0, kv_gb=a.kv_gb, seqs=a.seqs)
    tok = AutoTokenizer.from_pretrained(a.model)
    J = Judge(a.data)
    if a.adapter:
        from peft import PeftModel

        from shared import SamplerLora, build_hf_on_vllm

        lora = SamplerLora(llm, PeftModel.from_pretrained(build_hf_on_vllm(llm, a.model), a.adapter).cuda())
    for mode in a.mode.split(","):
        r = Roller(llm, tok, J, mode == "multi", a.max_calls, parser=a.parser)
        t0 = time.time()
        T = r.run(items, a.n, a.temperature, seed=0, full=True)
        s = dump(T, a.out.replace("{mode}", mode), dict(vars(a), mode=mode, sec=round(time.time() - t0)))
        print("SUMMARY", mode, json.dumps(s))
        if mode == "multi" and a.save_errset:
            E = [
                dict(item=t["item"], state=t["err_state"])
                for t in T
                if t["err_state"] and t["err_state"]["used"] < a.max_calls
            ]
            json.dump(E, open(a.save_errset, "w"))
            print("报错现场", len(E))
        if mode == "multi" and a.errset:
            E = [(x["item"], x["state"]) for x in json.load(open(a.errset))]
            T = r.run(E, a.n, a.temperature, seed=0, full=True)
            print(
                "SUMMARY errset", json.dumps(dump(T, a.out.replace("{mode}", "errset"), dict(vars(a), mode="errset")))
            )
