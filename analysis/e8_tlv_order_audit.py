#!/usr/bin/env python3
"""E8 Protobuf->Custom TLV 失败性质审计 (ANALYSIS 阶段, 不调用 subject).

发现: e8 verified 表里 Protobuf->TLV = 0.48 是全 E8 唯一非天花板格。
下钻 results/raw/e8/e8_calls.jsonl 证明: 52% "失败" 是字段顺序错位
(pred 是 gt 的排列, value 多集合完全正确), 仅 0.3% 是真 value 算错。
根因: run_e8.py L126-130 prompt 要求 "按 TAG 升序输出", 但 GT 用原始字段序
=> 评分口径内在矛盾, 非模型结构归纳缺陷。

复算: python3 analysis/e8_tlv_order_audit.py
"""
import json, os
from collections import Counter

RAW = os.path.join(os.path.dirname(__file__), "..", "results", "raw", "e8", "e8_calls.jsonl")

def main():
    rows = [json.loads(l) for l in open(RAW)]
    print("== E8 Protobuf->Custom TLV 失败性质审计 ==")
    for arm in ["zero_shot", "cross_rep", "randomized"]:
        sub = [r for r in rows if r["transfer_row"] == "Protobuf->Custom TLV" and r["arm"] == arm]
        correct = sum(1 for r in sub if r["pred"] == r["gt"])
        perm = sum(1 for r in sub if r["pred"] != r["gt"] and sorted(r["pred"]) == sorted(r["gt"]))
        valwrong = sum(1 for r in sub if r["pred"] != r["gt"] and sorted(r["pred"]) != sorted(r["gt"]))
        rev = sum(1 for r in sub if r["pred"] != r["gt"] and r["pred"] == r["gt"][::-1])
        print(f"  {arm:10s}: n={len(sub)} exact={correct} order_only_err={perm} (of which exact_reversal={rev}) true_value_err={valwrong}")
    # order-invariant accuracy
    print("\n== order-invariant (multiset) value accuracy ==")
    for arm in ["zero_shot", "cross_rep", "randomized"]:
        sub = [r for r in rows if r["transfer_row"] == "Protobuf->Custom TLV" and r["arm"] == arm]
        oi = sum(1 for r in sub if sorted(r["pred"]) == sorted(r["gt"])) / len(sub)
        strict = sum(1 for r in sub if r["pred"] == r["gt"]) / len(sub)
        print(f"  {arm:10s}: strict_order={strict:.2f}  order_invariant={oi:.2f}")

if __name__ == "__main__":
    main()
