"""E4 Write 任务生成器 (README §5 E4)。

E4 是 Write: 给模型任务规格 (函数语义 + I/O ABI + 公开示例), 模型直接输出产物字节
(WASM hex / ELF hex / 权重张量), 独立执行器验证合法性 + 隐藏测试功能。

本生成器只产出**任务规格** (不含产物 —— 产物由模型生成)。每个任务:
  task_id, family, n_params, description, signature(ABI), public_examples, hidden_tests, oracle_fn_name
同一套 20-30 类语义任务, 映射到 WASM/ELF/Weights 三种目标表示。

WASM/ELF 目标: i32 函数 (参数 i32, 返回 i32)。
Weights 目标: 可被小 MLP 精确实现的子集 (与 E1/E3 一致)。

seed=20261123。
"""
import sys, os, json, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.sha_util import sha256_bytes, atomic_write_json, append_jsonl

SEED = 20261123

# 参考实现 (真值) —— 与 WASM i32 语义一致 (截断除法/符号)
def _ref(tid):
    T = {
      "add": lambda a,b: a+b, "sub": lambda a,b: a-b, "mul": lambda a,b: a*b,
      "max2": lambda a,b: max(a,b), "min2": lambda a,b: min(a,b),
      "greater": lambda a,b: 1 if a>b else 0, "equal": lambda a,b: 1 if a==b else 0,
      "negate": lambda a: -a, "abs_val": lambda a: abs(a), "square": lambda a: a*a,
      "double": lambda a: 2*a, "increment": lambda a: a+1, "constant_7": lambda a: 7,
      "threshold_0": lambda a: 1 if a>=0 else 0, "is_even": lambda a: 1 if a%2==0 else 0,
      "add_const_5": lambda a: a+5, "mul_const_3": lambda a: a*3,
      "affine_2x1": lambda a: 2*a+1, "affine_3xm2": lambda a: 3*a-2,
      "clamp_0_10": lambda a: max(0,min(10,a)), "clamp_2_8": lambda a: max(2,min(8,a)),
      "sign": lambda a: (a>0)-(a<0), "parity": lambda a: a%2,
      "sum3": lambda a,b,c: a+b+c, "max3": lambda a,b,c: max(a,b,c),
    }
    return T[tid]

# (task_id, family, n_params, description, weights_impl可行?)
TASKS = [
    ("add","binary",2,"返回两个输入之和 a+b",True),
    ("sub","binary",2,"返回 a-b",True),
    ("mul","binary",2,"返回 a*b",False),
    ("max2","binary",2,"返回两输入较大者 max(a,b)",True),
    ("min2","binary",2,"返回两输入较小者 min(a,b)",True),
    ("greater","binary",2,"a>b 返回 1 否则 0",False),
    ("equal","binary",2,"a==b 返回 1 否则 0",False),
    ("negate","unary",1,"返回 -a",True),
    ("abs_val","unary",1,"返回 |a|",True),
    ("square","unary",1,"返回 a*a",False),
    ("double","unary",1,"返回 2*a",True),
    ("increment","unary",1,"返回 a+1",True),
    ("constant_7","unary",1,"忽略输入, 总返回常数 7",True),
    ("threshold_0","unary",1,"a>=0 返回 1 否则 0",True),
    ("is_even","unary",1,"a 是偶数返回 1 否则 0",False),
    ("add_const_5","unary",1,"返回 a+5",True),
    ("mul_const_3","unary",1,"返回 a*3",True),
    ("affine_2x1","unary",1,"返回 2*a+1",True),
    ("affine_3xm2","unary",1,"返回 3*a-2",True),
    ("clamp_0_10","unary",1,"把 a 夹到 [0,10]",True),
    ("clamp_2_8","unary",1,"把 a 夹到 [2,8]",True),
    ("sign","unary",1,"符号: 正->1 零->0 负->-1",False),
    ("parity","unary",1,"返回 a mod 2 (WASM i32.rem_s 语义)",False),
    ("sum3","ternary",3,"返回 a+b+c",False),
    ("max3","ternary",3,"返回 max(a,b,c)",False),
]

def _sample_inputs(npar, rng, n, lo=-9, hi=9):
    seen=set(); out=[]
    guard=0
    while len(out)<n and guard<n*50:
        guard+=1
        inp=tuple(rng.randint(lo,hi) for _ in range(npar))
        if inp in seen: continue
        seen.add(inp); out.append(list(inp))
    return out

def generate(out_dir, manifest_path, seed=SEED, n_public=3, n_hidden=8, n_variants=8, verbose=True):
    """每个任务生成 n_variants 个实例 (不同 public/hidden 输入抽样, 同一函数语义)。
    达到 README 名义分母 (25 任务 × 8 变体 = 200)。变体是同函数不同测试抽样, 诚实。"""
    os.makedirs(out_dir, exist_ok=True)
    manifest=[]; count=0
    for ti,(tid,fam,npar,desc,wimpl) in enumerate(TASKS):
        fn=_ref(tid)
        lo,hi=(-6,6) if tid in ("mul","square","sum3") else (-9,9)
        for vi in range(n_variants):
            rng=random.Random(seed*1000+ti*100+vi)
            # 多采一批: 前 n_public 给 LLM 看; 另外 train_examples 给 'Source+Training' 腿的训练工具 (不含 hidden)
            n_train=20
            allin=_sample_inputs(npar,rng,n_public+n_hidden+n_train,lo,hi)
            pub=[{"input":x,"output":fn(*x)} for x in allin[:n_public]]
            hid=[{"input":x,"output":fn(*x)} for x in allin[n_public:n_public+n_hidden]]
            train_ex=[{"input":x,"output":fn(*x)} for x in allin[n_public+n_hidden:n_public+n_hidden+n_train]]
            split="dev" if ti%5==0 else ("test" if ti%5==1 else "train")
            sid=f"e4_task_{tid}_{vi:02d}"
            sample={
                "sample_id":sid,"task_id":tid,"family":fam,"n_params":npar,
                "experiment":"E4","description":desc,
                "signature":f"i32 compute({', '.join('i32' for _ in range(npar))})  // 参数 a,b,c... 返回 i32",
                "weights_implementable":wimpl,
                "public_examples":pub,"hidden_tests":hid,"train_examples":train_ex,
                "split":split,"seed":seed,"variant":vi,
            }
            sample["sha256"]=sha256_bytes(json.dumps(sample,sort_keys=True).encode())
            fpath=os.path.join(out_dir,f"{sid}.json"); atomic_write_json(fpath,sample)
            manifest.append({"sample_id":sid,"task_id":tid,"experiment":"E4",
                             "family":fam,"weights_implementable":wimpl,"split":split,
                             "path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":sample["sha256"]})
            count+=1
    for m in manifest: append_jsonl(manifest_path,m)
    if verbose:
        nw=sum(1 for _,_,_,_,w in TASKS if w)
        print(f"[E4-tasks] 生成 {count} 个实例 ({len(TASKS)} 任务 × {n_variants} 变体, weights-implementable 任务 {nw}) -> {out_dir}")
    return manifest

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data/e4_tasks")
    ap.add_argument("--manifest",default="data/manifests/manifest_e4.jsonl")
    ap.add_argument("--n_variants",type=int,default=8)
    args=ap.parse_args()
    generate(args.out,args.manifest,n_variants=args.n_variants)
