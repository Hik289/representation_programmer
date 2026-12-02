"""E6 修复验证器 (Structural/Semantic Repair + Preserved Tests + Changed Bytes/Params)。

对每类表示的修复产物评:
  - Structural Repair: 修复后可解析/可加载 (weights: shape守恒+dtype+可前向non-NaN [ACCEPTED];
    wasm: wasm-validate; elf: readelf+可沙箱执行; protobuf: 可解析)
  - Semantic Repair: 修复后隐藏测试(target_behavior)全通过
  - Preserved Tests: 原 good 通过的测试, 修复后仍通过的比例 (这里 target_behavior 即 good 行为, 全集)
  - Changed Bytes/Params: 修复产物 vs corrupted 的改动量 (weights: L0 参数数; 字节类: 改动字节数), 中位数
"""
import os, sys, struct, json, subprocess
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from validators.validate_e4_artifacts import (wasm_validate, wasm_run, elf_validate,
    elf_run_sandboxed, temporary_elf_path, weights_validate_and_run)
from validators.validate_e5_write import _try_protobuf

from common.tools import TOOL_BIN, tool  # external tools: $REPPROG_TOOL_BIN or PATH
ENV_BIN = TOOL_BIN
# ---------------- Weights ----------------
def repair_eval_weights(fixed_w, corrupted_w, target_behavior):
    """返回 dict: structural, semantic, preserved(=semantic here), changed_params(L0)."""
    inputs=[t["input"] for t in target_behavior]; gts=[t["output"] for t in target_behavior]
    # structural (ACCEPTED): shape 守恒 + dtype + 可前向 non-NaN
    structural=False; outs=None
    try:
        for k in ("W1","b1","W2","b2"):
            if np.array(fixed_w[k]).shape!=np.array(corrupted_w[k]).shape: raise ValueError("shape")
        valid,outs=weights_validate_and_run(fixed_w, inputs)
        structural=bool(valid)
    except Exception:
        structural=False
    semantic=bool(structural and outs is not None and outs==gts)
    # changed params L0
    changed=None
    try:
        c=0
        for k in ("W1","b1","W2","b2"):
            a=np.array(fixed_w[k],float).ravel(); b=np.array(corrupted_w[k],float).ravel()
            if a.shape==b.shape: c+=int(np.sum(np.abs(a-b)>1e-6))
            else: c+=max(a.size,b.size)
        changed=c
    except Exception:
        changed=None
    return {"structural":structural,"semantic":semantic,"preserved":semantic,"changed":changed}

# ---------------- WASM ----------------
def repair_eval_wasm(fixed_bytes, corrupted_bytes, target_behavior, export="compute"):
    inputs=[t["input"] for t in target_behavior]; gts=[t["output"] for t in target_behavior]
    structural,_=wasm_validate(fixed_bytes)
    semantic=False; outs=None
    if structural:
        outs=wasm_run(fixed_bytes, export, inputs)
        semantic=bool(outs is not None and outs==gts)
    changed=_byte_diff(fixed_bytes, corrupted_bytes)
    return {"structural":bool(structural),"semantic":semantic,"preserved":semantic,"changed":changed}

# ---------------- ELF ----------------
def repair_eval_elf(fixed_bytes, corrupted_bytes, target_behavior):
    inputs=[t["input"] for t in target_behavior]; gts=[t["output"] for t in target_behavior]
    with temporary_elf_path(fixed_bytes) as elf:
        structural, _ = elf_validate(elf)
        outputs = elf_run_sandboxed(elf, inputs) if structural else None
        semantic = outputs is not None and outputs == gts
    changed=_byte_diff(fixed_bytes, corrupted_bytes)
    return {"structural":bool(structural),"semantic":semantic,"preserved":semantic,"changed":changed}

# ---------------- Protobuf ----------------
def repair_eval_protobuf(fixed_bytes, corrupted_bytes, target_behavior):
    tgt={"fields":target_behavior["fields"]}
    accepted,semantic=_try_protobuf(fixed_bytes, tgt)
    changed=_byte_diff(fixed_bytes, corrupted_bytes)
    return {"structural":bool(accepted),"semantic":bool(semantic),"preserved":bool(semantic),"changed":changed}

def _byte_diff(a,b):
    if a is None or b is None: return None
    if len(a)==len(b): return sum(1 for x,y in zip(a,b) if x!=y)
    # 长度不同: 用对齐差 + 长度差
    m=min(len(a),len(b))
    return sum(1 for i in range(m) if a[i]!=b[i]) + abs(len(a)-len(b))


def apply_patch(corrupted_bytes, patch):
    """应用 patch 到损坏字节, 返回 (fixed_bytes, n_changed) 或 (None, None) 若非法。
    patch: list of {offset:int, new_bytes:hex-str}。替换 offset 处的字节 (就地覆盖, 长度不变)。
    """
    if not isinstance(patch, list): return None, None
    b=bytearray(corrupted_bytes); changed=0
    try:
        for p in patch:
            off=int(p["offset"]); nb=bytes.fromhex(p["new_bytes"].strip())
            if off<0 or off+len(nb)>len(b): return None, None
            for i,byte in enumerate(nb):
                if b[off+i]!=byte: changed+=1
                b[off+i]=byte
    except Exception:
        return None, None
    return bytes(b), changed


def self_check():
    """toy: 正确修复 -> structural+semantic True, changed>0 小; 不修(=corrupted) -> semantic False。"""
    res=[]
    # weights: good=add, corrupted=b2+3, fixed=good
    good={"W1":[[1,1],[-1,-1]],"b1":[0,0],"W2":[[1,-1]],"b2":[0]}
    corrupt={"W1":[[1,1],[-1,-1]],"b1":[0,0],"W2":[[1,-1]],"b2":[3]}
    tb=[{"input":[a,b],"output":a+b} for a,b in [(1,2),(3,4),(-2,5),(0,0)]]
    r=repair_eval_weights(good,corrupt,tb)
    res.append(("weights_perfect_repair",(r["structural"] and r["semantic"] and r["changed"]==1),str(r)))
    r2=repair_eval_weights(corrupt,corrupt,tb)  # 不修
    res.append(("weights_nofix_semantic_false",(not r2["semantic"] and r2["changed"]==0),str(r2)))
    # shape 破坏 -> structural False
    broken={"W1":[[1,1,1]],"b1":[0],"W2":[[1]],"b2":[0]}
    r3=repair_eval_weights(broken,corrupt,tb)
    res.append(("weights_broken_shape_structural_false",(not r3["structural"]),str(r3)))
    return res


if __name__=="__main__":
    for n,ok,d in self_check():
        print(f"[{'PASS' if ok else 'FAIL'}] {n}: {d}")
