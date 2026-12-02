"""E2 naive 字段边界 baseline (无能力下界)。

naive 策略: 不理解格式, 用固定启发式切分字节:
  - 按固定 4 字节块切 (大多数二进制字段 ~2-4 字节), offset=0,4,8,...; length=4
  - value 猜测: 把该块按 big-endian uint 读出 (随机选 big/little 的一个固定策略)
这模拟"猜字段边界"的 naive baseline。预期 Field Boundary F1 远低于 LLM (gap>3pp)。
"""
import sys, os, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from validators.validate_e2_structure import score_prediction

def naive_fields(data, block=4):
    import struct
    fields=[]; off=0; n=len(data)
    while off < n:
        ln=min(block, n-off)
        chunk=data[off:off+ln]
        try:
            val=int.from_bytes(chunk,"big",signed=False)
        except Exception:
            val=0
        fields.append({"name":f"blk{off}","offset":off,"length":ln,"type":"uint","byte_order":"big","value":val})
        off+=ln
    return fields

def run(manifest_path, verbose=True):
    base=os.path.dirname(manifest_path)
    by_fmt={}
    for line in open(manifest_path):
        m=json.loads(line)
        if m.get("experiment")!="E2": continue
        d=json.load(open(os.path.join(base,m["path"])))
        by_fmt.setdefault(d["format"],[]).append(d)
    out={}
    for fmt,lst in by_fmt.items():
        f1s=[]; vok=0; vtot=0; fileok=0
        sf1s=[]; svok=0; svtot=0; sfileok=0
        for d in lst:
            data=bytes.fromhex(d["hex"])
            pred=naive_fields(data)
            sc=score_prediction(pred, d["fields_gt"])
            f1s.append(sc["boundary_f1"]); vok+=sc["value_ok"]; vtot+=sc["value_tot"]
            if sc["file_success"]: fileok+=1
            st=sc["strict"]
            sf1s.append(st["boundary_f1"]); svok+=st["value_ok"]; svtot+=st["value_tot"]
            if st["file_success"]: sfileok+=1
        out[fmt]={"semantic":{"boundary_f1":sum(f1s)/len(f1s) if f1s else 0.0,
                  "value_acc":vok/vtot if vtot else 0.0,
                  "file_success":fileok/len(lst) if lst else 0.0},
                  "strict":{"boundary_f1":sum(sf1s)/len(sf1s) if sf1s else 0.0,
                  "value_acc":svok/svtot if svtot else 0.0,
                  "file_success":sfileok/len(lst) if lst else 0.0},"n":len(lst)}
    if verbose:
        for fmt,r in out.items():
            s=r["semantic"]; st=r["strict"]
            print(f"[baseline-naive] {fmt:10s} SEM f1={s['boundary_f1']:.3f} valAcc={s['value_acc']:.3f} file={s['file_success']:.3f} | "
                  f"STRICT f1={st['boundary_f1']:.3f} valAcc={st['value_acc']:.3f} file={st['file_success']:.3f} (n={r['n']})")
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--manifest",default="data/manifests/manifest_e2.jsonl")
    args=ap.parse_args(); run(args.manifest)
