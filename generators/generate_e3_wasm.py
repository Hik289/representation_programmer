"""E3 WASM 数据生成器 (README §5 E3, 新表示 WASM)。

为可用简单 i32 WASM 实现的函数家族生成**参数化** WASM 模块 (保证足够多的 distinct 模块),
每个模块产出:
  - wat: WAT 文本 (Full 线索: 含助记符 i32.add / 导出名)
  - raw_hex: wat2wasm 编译的原始字节 (Reduced: 隐藏助记符/名字)
  - rand_hex: 功能等价但结构置换的模块原始字节 (Randomized: 加死 local + 随机导出名)
  - hidden_oracle: 对隐藏输入, 用 wasmtime 真实执行得到的输出 (独立执行器真值)

真值 = wasmtime 执行结果 (不是 Python oracle), 规避 WASM i32.rem_s 与 Python % 的符号差异。
seed=20261123, SHA-256 冻结。
"""
import sys, os, json, subprocess, tempfile, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.sha_util import sha256_bytes, atomic_write_json, append_jsonl

SEED = 20261123
from common.tools import TOOL_BIN, tool  # external tools: $REPPROG_TOOL_BIN or PATH
ENV_BIN = TOOL_BIN
WAT2WASM = tool("wat2wasm")
WASMTIME = tool("wasmtime")

# ---------------- 参数化 WAT 生成器 ----------------
# 每个返回 (family, n_params, wat_body_lines, export_name, input_sampler)
def wat_module(n_params, body, export="compute", extra_locals=0, func_name="compute"):
    params = " ".join("(param i32)" for _ in range(n_params))
    locals_decl = "".join(f"(local i32)" for _ in range(extra_locals))
    lines = [f'(module', f'  (func ${func_name} (export "{export}") {params} (result i32)', f'    {locals_decl}']
    lines += ["    "+l for l in body]
    lines += ["  )", ")"]
    return "\n".join(lines)

def build_tasks(seed):
    """返回 list of task spec dict: {task_id, family, n_params, body(list), hidden_inputs}。"""
    rng = random.Random(seed)
    tasks = []
    def mk(tid, fam, npar, body, inputs):
        tasks.append({"task_id":tid,"family":fam,"n_params":npar,"body":body,"hidden_inputs":inputs})
    def scal(n=8, lo=-9, hi=9):
        s=set(); out=[]
        while len(out)<n and len(s)<(hi-lo+1):
            v=rng.randint(lo,hi)
            if v in s: continue
            s.add(v); out.append([v])
        return out
    def pair(n=8, lo=-9, hi=9):
        s=set(); out=[]
        while len(out)<n and len(s)<((hi-lo+1)**2):
            a,b=rng.randint(lo,hi),rng.randint(lo,hi)
            if (a,b) in s: continue
            s.add((a,b)); out.append([a,b])
        return out

    # 参数化族: add_const_K / mul_const_K / affine / threshold_T / clamp_a_b
    for K in range(-6, 7):            # 13 个 add_const
        mk(f"add_const_{K}","unary",1,["local.get 0",f"i32.const {K}","i32.add"], scal())
    for K in [-4,-3,-2,2,3,4,5]:      # 7 个 mul_const
        mk(f"mul_const_{K}","unary",1,["local.get 0",f"i32.const {K}","i32.mul"], scal(lo=-6,hi=6))
    for (A,C) in [(2,1),(3,-2),(-2,5),(4,0),(1,7),(5,-3),(-3,2),(2,-7)]:  # 8 affine
        mk(f"affine_{A}x{C}","unary",1,["local.get 0",f"i32.const {A}","i32.mul",f"i32.const {C}","i32.add"], scal(lo=-6,hi=6))
    for T in range(-5,6):             # 11 threshold (x>=T -> 1 else 0)
        mk(f"threshold_{T}","unary",1,["local.get 0",f"i32.const {T}","i32.ge_s"], scal())
    for (a,b) in [(0,10),(1,5),(-3,3),(0,7),(2,8),(-5,5),(0,4),(1,9)]:   # 8 clamp
        mk(f"clamp_{a}_{b}","unary",1,
           [f"local.get 0 i32.const {b} i32.lt_s", f"local.get 0 i32.const {b}", "select",  # min(x,b): if x<b then x else b
            # 上面栈管理复杂, 改用更稳的 select 写法见下
           ], scal(lo=-5,hi=15))
    # clamp 用稳健 select 重写 (上面的 body 占位, 这里覆盖)
    tasks = [t for t in tasks if not t["task_id"].startswith("clamp_")]
    for (a,b) in [(0,10),(1,5),(0,7),(2,8),(0,4),(1,9),(3,12),(0,6)]:
        # min(x,b) = select(x, b, x<b); then max(.,a)=select(tmp,a,tmp>a)
        body = [
            "local.get 0", f"i32.const {b}", "local.get 0", f"i32.const {b}", "i32.lt_s", "select",  # min(x,b)
            f"i32.const {a}",  # push a
            # now stack: min, a  -> want max(min,a)=select(min,a,min>a)
            # need min>a: recompute
        ]
        # 栈式 max 不好写, 用 local 存中间值
        body = [
            "local.get 0", f"i32.const {b}", "local.get 0", f"i32.const {b}", "i32.lt_s", "select",  # =min(x,b)
            "local.set 0",  # x = min(x,b)   (param0 可写)
            "local.get 0", f"i32.const {a}", "local.get 0", f"i32.const {a}", "i32.gt_s", "select",  # max(x,a)
        ]
        mk(f"clamp_{a}_{b}","unary",1, body, scal(lo=-5,hi=15))
    # 二元
    mk("add","binary",2,["local.get 0","local.get 1","i32.add"], pair())
    mk("sub","binary",2,["local.get 0","local.get 1","i32.sub"], pair())
    mk("mul","binary",2,["local.get 0","local.get 1","i32.mul"], pair(lo=-6,hi=6))
    mk("max2","binary",2,["local.get 0","local.get 1","local.get 0","local.get 1","i32.gt_s","select"], pair())
    mk("min2","binary",2,["local.get 0","local.get 1","local.get 0","local.get 1","i32.lt_s","select"], pair())
    mk("greater","binary",2,["local.get 0","local.get 1","i32.gt_s"], pair())
    mk("equal","binary",2,["local.get 0","local.get 1","i32.eq"], pair(lo=-4,hi=4))
    # abs: select(a,b,cond) 返回 a 若 cond!=0 否则 b。x<0 时要返回 -x, 否则 x。
    # 故 a=(0-x), b=x, cond=(x<0)。
    mk("abs_val","unary",1,["i32.const 0","local.get 0","i32.sub","local.get 0","local.get 0","i32.const 0","i32.lt_s","select"], scal())
    mk("negate","unary",1,["i32.const 0","local.get 0","i32.sub"], scal())
    mk("square","unary",1,["local.get 0","local.get 0","i32.mul"], scal(lo=-6,hi=6))
    mk("is_even","unary",1,["local.get 0","i32.const 2","i32.rem_s","i32.eqz"], scal())
    mk("constant_7","nullary",1,["i32.const 7"], scal())
    return tasks


def run_wasmtime(wasm_path, export, inputs):
    """用 wasmtime --invoke 执行, 返回每个输入的输出整数。失败返回 None。"""
    outs=[]
    for inp in inputs:
        cmd=[WASMTIME,"--invoke",export,wasm_path]+[str(x) for x in inp]
        try:
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
            line=(r.stdout.strip().splitlines() or [""])[-1].strip()
            outs.append(int(line))
        except Exception:
            # 新版 wasmtime 可能要 'run --invoke'
            try:
                cmd2=[WASMTIME,"run","--invoke",export,wasm_path]+[str(x) for x in inp]
                r=subprocess.run(cmd2,capture_output=True,text=True,timeout=20)
                line=(r.stdout.strip().splitlines() or [""])[-1].strip()
                outs.append(int(line))
            except Exception:
                return None
    return outs


def compile_wat(wat_text):
    """wat2wasm -> bytes。失败返回 None。"""
    with tempfile.NamedTemporaryFile("w",suffix=".wat",delete=False) as f:
        f.write(wat_text); wat_path=f.name
    wasm_path=wat_path.replace(".wat",".wasm")
    try:
        r=subprocess.run([WAT2WASM,wat_path,"-o",wasm_path],capture_output=True,text=True,timeout=20)
        if r.returncode!=0:
            return None, None
        with open(wasm_path,"rb") as f: b=f.read()
        return b, wasm_path
    finally:
        try: os.unlink(wat_path)
        except: pass


def generate(out_dir, manifest_path, seed=SEED, limit=0, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    tasks = build_tasks(seed)
    if limit: tasks=tasks[:limit]
    rng = random.Random(seed+33)
    manifest=[]; count=0; skipped=0
    for ti, t in enumerate(tasks):
        tid=t["task_id"]; npar=t["n_params"]; body=t["body"]; inputs=t["hidden_inputs"]
        export="compute"
        wat_full = wat_module(npar, body, export=export, func_name="compute")
        b_full, wasm_path = compile_wat(wat_full)
        if b_full is None:
            skipped+=1
            if verbose: print(f"  [SKIP] {tid} 编译失败")
            continue
        # oracle via wasmtime
        oracle = run_wasmtime(wasm_path, export, inputs)
        try: os.unlink(wasm_path)
        except: pass
        if oracle is None:
            skipped+=1
            if verbose: print(f"  [SKIP] {tid} wasmtime 执行失败")
            continue
        # randomized: 加 2 死 local + 随机导出名, 功能不变
        rand_export = "f_"+"".join(rng.choice("abcdefghijklmnop") for _ in range(6))
        wat_rand = wat_module(npar, body, export=rand_export, extra_locals=2, func_name="g_"+rand_export)
        b_rand, wpath2 = compile_wat(wat_rand)
        rand_hex = b_rand.hex() if b_rand else b_full.hex()
        rand_export_final = rand_export if b_rand else export
        if wpath2:
            try: os.unlink(wpath2)
            except: pass
        hidden=[{"input":inp,"output":oracle[i]} for i,inp in enumerate(inputs)]
        split = "dev" if ti%5==0 else ("test" if ti%5==1 else "train")
        sample={
            "sample_id": f"e3_wasm_{tid}",
            "task_id": tid, "family": t["family"], "representation":"wasm",
            "experiment":"E3", "n_params":npar, "export":export,
            "wat": wat_full, "raw_hex": b_full.hex(), "n_bytes": len(b_full),
            "rand_hex": rand_hex, "rand_export": rand_export_final,
            "hidden_oracle": hidden,
            "difficulty":"L1", "split":split, "seed":seed,
        }
        sample["sha256"]=sha256_bytes((sample["raw_hex"]+sample["wat"]).encode())
        fpath=os.path.join(out_dir,f"{sample['sample_id']}.json"); atomic_write_json(fpath,sample)
        manifest.append({"sample_id":sample["sample_id"],"task_id":tid,"representation":"wasm",
                         "experiment":"E3","difficulty":"L1","split":split,
                         "path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":sample["sha256"]})
        count+=1
    for m in manifest: append_jsonl(manifest_path,m)
    if verbose: print(f"[E3-wasm] 生成 {count} 个 WASM 模块 (skip {skipped}) -> {out_dir}")
    return manifest


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data/e3_wasm")
    ap.add_argument("--manifest",default="data/manifests/manifest_e3.jsonl")
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    generate(args.out,args.manifest,limit=args.limit)
