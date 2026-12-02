"""E6 bug 注入器 (README §5 E6 + e6_weight_metric_def.md ACCEPTED 定义)。

为四类表示各生成 100 个"损坏产物 + 目标行为 + 一个失败实例":
  - Neural Weights: 权重扰动 (常量/操作/阈值错)。good MLP 来自解析构造 (E4/E1 的精确实现)。
  - WASM: 语义 bug (改 opcode/常量/比较)。good WASM 来自 E3 的模块。
  - ELF: 语义 bug (改 .text 机器码里的常量/操作)。good ELF 来自 clang 编译的 C。
  - Raw Binary·Protobuf: 格式损坏 (varint/字段 tag/length 错)。good 来自 E5 protobuf 编码器。

每个样本保存: corrupted (损坏产物) + target_behavior (I/O oracle) + one_failing_example + good_ref (原始正确产物, 仅用于 Changed Bytes/Params 评分, 不给模型) + bug_type。
只保留"注入后确实破坏功能 (原 good 通过隐藏测试, corrupted 不通过)"的样本。

seed=20261123。
"""
import sys, os, json, struct, random, subprocess, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.sha_util import sha256_bytes, atomic_write_json, append_jsonl

SEED=20261123
from common.tools import TOOL_BIN, tool  # external tools: $REPPROG_TOOL_BIN or PATH
ENV_BIN = TOOL_BIN
# ---------------- Weights 注入 ----------------
# good MLP: 用 E4 的精确构造 (复用 generate_weights 的 builders 思路, 这里简化内置)
def _good_weights(task):
    """返回 (weights dict, fn) task in: add/sub/negate/double/increment/constant_7/abs_val/threshold_0/clamp_0_10 等"""
    T={
     "add": ({"W1":[[1,1],[-1,-1]],"b1":[0,0],"W2":[[1,-1]],"b2":[0]}, lambda a,b:a+b, 2),
     "sub": ({"W1":[[1,-1],[-1,1]],"b1":[0,0],"W2":[[1,-1]],"b2":[0]}, lambda a,b:a-b, 2),
     "negate": ({"W1":[[1],[-1]],"b1":[0,0],"W2":[[-1,1]],"b2":[0]}, lambda a:-a, 1),
     "double": ({"W1":[[1],[-1]],"b1":[0,0],"W2":[[2,-2]],"b2":[0]}, lambda a:2*a, 1),
     "increment": ({"W1":[[1],[-1]],"b1":[0,0],"W2":[[1,-1]],"b2":[1]}, lambda a:a+1, 1),
     "constant_7": ({"W1":[[1],[-1]],"b1":[0,0],"W2":[[0,0]],"b2":[7]}, lambda a:7, 1),
     "abs_val": ({"W1":[[1],[-1]],"b1":[0,0],"W2":[[1,1]],"b2":[0]}, lambda a:abs(a), 1),
     "threshold_0": ({"W1":[[1],[1]],"b1":[1,0],"W2":[[1,-1]],"b2":[0]}, lambda a:1 if a>=0 else 0, 1),
     "clamp_0_10": ({"W1":[[1],[1]],"b1":[0,-10],"W2":[[1,-1]],"b2":[0]}, lambda a:max(0,min(10,a)), 1),
    }
    return T[task]

def _mlp_fwd(w, x):
    W1=np.array(w["W1"],float);b1=np.array(w["b1"],float);W2=np.array(w["W2"],float);b2=np.array(w["b2"],float)
    xv=np.array(x,float); h=np.maximum(W1@xv+b1,0.0); y=W2@h+b2
    return int(round(y.item()))

def _corrupt_weights(w, rng, bug):
    import copy
    wc=copy.deepcopy(w)
    if bug=="const":   # 改 b2 偏置
        wc["b2"]=[wc["b2"][0]+rng.choice([-3,-2,2,3])]
    elif bug=="op":    # 改 W2 某系数符号/值
        i=rng.randrange(len(wc["W2"][0])); wc["W2"][0][i]=wc["W2"][0][i]+rng.choice([-2,-1,1,2]) or 1
    elif bug=="thresh":# 改 b1 边界
        i=rng.randrange(len(wc["b1"])); wc["b1"][i]=wc["b1"][i]+rng.choice([-2,-1,1,2])
    return wc

# ---------------- WASM 注入 ----------------
def _wat_tasks():
    return {
     "add":("(param i32 i32)",["local.get 0","local.get 1","i32.add"],lambda a,b:a+b,2),
     "sub":("(param i32 i32)",["local.get 0","local.get 1","i32.sub"],lambda a,b:a-b,2),
     "mul":("(param i32 i32)",["local.get 0","local.get 1","i32.mul"],lambda a,b:a*b,2),
     "add_const_5":("(param i32)",["local.get 0","i32.const 5","i32.add"],lambda a:a+5,1),
     "threshold_0":("(param i32)",["local.get 0","i32.const 0","i32.ge_s"],lambda a:1 if a>=0 else 0,1),
     "double":("(param i32)",["local.get 0","i32.const 2","i32.mul"],lambda a:2*a,1),
    }

def _wat_text(params, body, export="compute"):
    return f'(module\n  (func ${export} (export "{export}") {params} (result i32)\n    '+"\n    ".join(body)+"\n  )\n)"

def _corrupt_wat(body, rng, bug):
    b=list(body)
    if bug=="opcode":  # 换算术/比较 opcode
        swaps={"i32.add":"i32.sub","i32.sub":"i32.add","i32.mul":"i32.add","i32.ge_s":"i32.gt_s"}
        for i,ln in enumerate(b):
            for k,v in swaps.items():
                if k in ln: b[i]=ln.replace(k,v); return b, True
    elif bug=="const": # 改常量
        for i,ln in enumerate(b):
            m_=None
            if "i32.const" in ln:
                parts=ln.split("i32.const")
                try:
                    val=int(parts[1].strip()); b[i]=f"i32.const {val+rng.choice([-3,-1,1,3])}";
                    # keep prefix
                    b[i]=parts[0]+"i32.const "+str(val+rng.choice([-3,-1,1,3])); return b, True
                except: pass
    return b, False

def _compile_wat(wat):
    with tempfile.NamedTemporaryFile("w",suffix=".wat",delete=False) as f: f.write(wat); wp=f.name
    op=wp.replace(".wat",".wasm")
    try:
        r=subprocess.run([tool("wat2wasm"),wp,"-o",op],capture_output=True,text=True,timeout=15)
        if r.returncode!=0: return None
        return open(op,"rb").read()
    finally:
        for p in (wp,op):
            try: os.unlink(p)
            except: pass

def _wasm_run(wasm_bytes, inputs, export="compute"):
    with tempfile.NamedTemporaryFile(suffix=".wasm",delete=False) as f: f.write(wasm_bytes); wp=f.name
    try:
        outs=[]
        for inp in inputs:
            r=subprocess.run([tool("wasmtime"),"--invoke",export,wp]+[str(x) for x in inp],capture_output=True,text=True,timeout=15)
            if r.returncode!=0: return None
            outs.append(int(r.stdout.strip().splitlines()[-1]))
        return outs
    except Exception: return None
    finally:
        try: os.unlink(wp)
        except: pass

# ---------------- ELF 注入 (freestanding tiny ELF, 改 C 逻辑里的常量/操作) ----------------
# 用 -nostdlib freestanding -> ELF ~8.8KB (vs -static+libc 1.9MB, 太大塞不进 prompt)
_ELF_PRELUDE=r'''
static long _write(const char*b,long n){long r;__asm__ volatile("syscall":"=a"(r):"a"(1),"D"(1),"S"(b),"d"(n):"rcx","r11","memory");return r;}
static void _exit2(int c){__asm__ volatile("syscall"::"a"(60),"D"(c):"rcx","r11","memory");__builtin_unreachable();}
static int _atoi(const char*s){int r=0,neg=0;if(*s=='-'){neg=1;s++;}while(*s>='0'&&*s<='9')r=r*10+(*s++-'0');return neg?-r:r;}
static int _itoa(int v,char*b){int n=0;char t[16];int neg=v<0;unsigned u=neg?-(unsigned)v:v;if(!u)t[n++]='0';while(u){t[n++]='0'+u%10;u/=10;}int m=0;if(neg)b[m++]='-';while(n)b[m++]=t[--n];return m;}
'''
_ELF_STARTASM='__asm__(".global _start\\n_start:\\n  mov %rsp,%rdi\\n  and $-16,%rsp\\n  call start_c\\n");'

def _elf_tasks():
    return {
     "add_const_5":("int f(int a){return a+5;}",lambda a:a+5,1),
     "mul_const_3":("int f(int a){return a*3;}",lambda a:a*3,1),
     "add":("int f(int a,int b){return a+b;}",lambda a,b:a+b,2),
     "threshold_0":("int f(int a){return a>=0?1:0;}",lambda a:1 if a>=0 else 0,1),
     "double":("int f(int a){return 2*a;}",lambda a:2*a,1),
    }

def _elf_wrap(body_fn, npar):
    args="".join(f"int a{i}=_atoi(argv[{i+1}]);" for i in range(npar))
    call="f("+",".join(f"a{i}" for i in range(npar))+")"
    return (_ELF_PRELUDE + body_fn +
            f"\nvoid start_c(long*sp){{long argc=sp[0];char**argv=(char**)(sp+1);(void)argc;{args}"
            f"int res={call};char out[16];int n=_itoa(res,out);_write(out,n);_exit2(0);}}\n"
            + _ELF_STARTASM)

def _corrupt_c(fn_src, rng):
    """改 C 函数体里的常量或操作符, 制造语义 bug。"""
    import re
    # 改数字常量
    nums=list(re.finditer(r"\b(\d+)\b", fn_src))
    ops=[("+","-"),("*","+"),(">=",">")]
    r=rng.random()
    if nums and r<0.5:
        m=rng.choice(nums); old=m.group(1); new=str(int(old)+rng.choice([-2,-1,1,2]))
        return fn_src[:m.start()]+new+fn_src[m.end():], "const"
    for a,b in ops:
        if a in fn_src:
            return fn_src.replace(a,b,1), "op"
    return fn_src, None

def _compile_c(c_src):
    with tempfile.NamedTemporaryFile("w",suffix=".c",delete=False) as f: f.write(c_src); cp=f.name
    elf=cp.replace(".c","_elf")
    try:
        r=subprocess.run([tool("clang"),cp,"-o",elf,"-nostdlib","-nostartfiles","-static","-O2","-s",
                          "-no-pie","-fno-stack-protector","-w"],capture_output=True,text=True,timeout=25)
        if r.returncode!=0: return None
        return open(elf,"rb").read()
    finally:
        for p in (cp,elf):
            try: os.unlink(p)
            except: pass

# ---------------- Protobuf 注入 (格式损坏: varint/tag/length) ----------------
def _varint(n):
    o=bytearray()
    while True:
        b=n&0x7f;n>>=7
        if n:o.append(b|0x80)
        else:o.append(b);break
    return bytes(o)
def _enc_pb(fields):
    o=bytearray()
    for fno,val in fields: o+=bytes([(fno<<3)|0]); o+=_varint(val)
    return bytes(o)
def _corrupt_pb(fields, rng):
    """格式损坏: 改一个 varint 的 continuation bit / 改 tag 字节。"""
    good=_enc_pb(fields); b=bytearray(good)
    bug=rng.choice(["varint","tag"])
    if bug=="varint" and len(b)>=2:
        # 翻转某字节的最高位 (破坏 varint 边界)
        i=rng.randrange(1,len(b)); b[i]^=0x80
    else:
        # 改 tag 字节的 wire type (非 0) -> 解析失败
        b[0]=(b[0]&0xf8)|rng.choice([1,2,5])
    return bytes(b), bug


def generate(out_dir, manifest_path, seed=SEED, n_each=100, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    rng=random.Random(seed)
    manifest=[]; count=0
    def save(sample, rep, split):
        nonlocal count
        sid=sample["sample_id"]; fpath=os.path.join(out_dir,f"{sid}.json")
        atomic_write_json(fpath,sample)
        manifest.append({"sample_id":sid,"representation":rep,"experiment":"E6","bug_type":sample["bug_type"],
                         "split":split,"path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":sample["sha256"]})
        count+=1
    def split_for(i): return "dev" if i%5==0 else ("test" if i%5==1 else "train")

    # ---- Weights (100) ----
    wtasks=list(_good_weights.__defaults__ or [])  # noop
    wnames=["add","sub","negate","double","increment","constant_7","abs_val","threshold_0","clamp_0_10"]
    i=0; tries=0
    while i<n_each and tries<n_each*20:
        tries+=1
        task=wnames[i%len(wnames)]
        w,fn,npar=_good_weights(task)
        rng2=random.Random(seed*13+i*1000+tries)
        bug=rng2.choice(["const","op","thresh"])
        wc=_corrupt_weights(w,rng2,bug)
        # hidden tests
        lo,hi=(-9,9) if task not in ("clamp_0_10",) else (-5,15)
        ins=[[rng2.randint(lo,hi) for _ in range(npar)] for _ in range(8)]
        gt=[fn(*x) for x in ins]
        good_out=[_mlp_fwd(w,x) for x in ins]
        corrupt_out=[_mlp_fwd(wc,x) for x in ins]
        if good_out!=gt: continue  # good 必须正确
        if corrupt_out==gt: continue  # 必须真破坏
        fail_idx=next((k for k in range(len(ins)) if corrupt_out[k]!=gt[k]),0)
        sample={"sample_id":f"e6_weights_{i:03d}","representation":"weights","experiment":"E6",
                "task_id":task,"bug_type":bug,"n_params":npar,
                "corrupted":wc,"target_behavior":[{"input":ins[k],"output":gt[k]} for k in range(len(ins))],
                "one_failing_example":{"input":ins[fail_idx],"expected":gt[fail_idx],"got":corrupt_out[fail_idx]},
                "good_ref":w,"split":split_for(i),"seed":seed}
        sample["sha256"]=sha256_bytes(json.dumps(sample["corrupted"],sort_keys=True).encode())
        save(sample,"weights",split_for(i)); i+=1

    # ---- WASM (100) ----
    wats=_wat_tasks(); wkeys=list(wats)
    i=0; tries=0
    while i<n_each and tries<n_each*20:
        tries+=1
        key=wkeys[i%len(wkeys)]; params,body,fn,npar=wats[key]
        rng2=random.Random(seed*17+i*1000+tries)
        cbody,ok=_corrupt_wat(body,rng2,rng2.choice(["opcode","const"]))
        if not ok: continue
        good=_compile_wat(_wat_text(params,body)); bad=_compile_wat(_wat_text(params,cbody))
        if good is None or bad is None: continue
        lo,hi=(-6,6) if key=="mul" else (-9,9)
        ins=[[rng2.randint(lo,hi) for _ in range(npar)] for _ in range(8)]
        gt=[fn(*x) for x in ins]
        go=_wasm_run(good,ins); bo=_wasm_run(bad,ins)
        if go!=gt or bo==gt or bo is None: continue
        fi=next((k for k in range(len(ins)) if bo[k]!=gt[k]),0)
        sample={"sample_id":f"e6_wasm_{i:03d}","representation":"wasm","experiment":"E6",
                "task_id":key,"bug_type":"semantic","n_params":npar,"export":"compute",
                "corrupted_hex":bad.hex(),"good_ref_hex":good.hex(),
                "target_behavior":[{"input":ins[k],"output":gt[k]} for k in range(len(ins))],
                "one_failing_example":{"input":ins[fi],"expected":gt[fi],"got":bo[fi]},
                "split":split_for(i),"seed":seed}
        sample["sha256"]=sha256_bytes(bad.hex().encode())
        save(sample,"wasm",split_for(i)); i+=1

    # ---- ELF (100) ----
    elfs=_elf_tasks(); ekeys=list(elfs)
    i=0; tries=0
    while i<n_each and tries<n_each*20:
        tries+=1
        key=ekeys[i%len(ekeys)]; body_fn,fn,npar=elfs[key]
        rng2=random.Random(seed*19+i*1000+tries)
        cbody,btype=_corrupt_c(body_fn,rng2)
        if btype is None: continue
        good=_compile_c(_elf_wrap(body_fn,npar)); bad=_compile_c(_elf_wrap(cbody,npar))
        if good is None or bad is None: continue
        lo,hi=(-9,9)
        ins=[[rng2.randint(lo,hi) for _ in range(npar)] for _ in range(6)]
        gt=[fn(*x) for x in ins]
        # run good/bad via bwrap
        from validators.validate_e4_artifacts import elf_run_sandboxed, temporary_elf_path
        def runelf(artifact):
            with temporary_elf_path(artifact) as path:
                return elf_run_sandboxed(path, ins)
        go=runelf(good); bo=runelf(bad)
        if go!=gt or bo==gt or bo is None: continue
        fi=next((k for k in range(len(ins)) if bo[k]!=gt[k]),0)
        sample={"sample_id":f"e6_elf_{i:03d}","representation":"elf","experiment":"E6",
                "task_id":key,"bug_type":"semantic_"+btype,"n_params":npar,
                "corrupted_hex":bad.hex(),"good_ref_hex":good.hex(),
                "target_behavior":[{"input":ins[k],"output":gt[k]} for k in range(len(ins))],
                "one_failing_example":{"input":ins[fi],"expected":gt[fi],"got":bo[fi]},
                "split":split_for(i),"seed":seed}
        sample["sha256"]=sha256_bytes(bad.hex().encode())
        save(sample,"elf",split_for(i)); i+=1

    # ---- Protobuf (100) ----
    i=0; tries=0
    while i<n_each and tries<n_each*20:
        tries+=1
        rng2=random.Random(seed*23+i*1000+tries)
        nf=rng2.randint(1,4); used=set(); fields=[]
        for _ in range(nf):
            fno=rng2.randint(1,8)
            while fno in used: fno=rng2.randint(1,8)
            used.add(fno); fields.append((fno,rng2.randint(0,100000)))
        fields.sort()
        bad,btype=_corrupt_pb(fields,rng2)
        good=_enc_pb(fields)
        # verify: good parses to fields, bad doesn't
        from validators.validate_e5_write import _try_protobuf
        tgt={"fields":{f"f{fno}":val for fno,val in fields}}
        ga,gs=_try_protobuf(good,tgt); ba,bs=_try_protobuf(bad,tgt)
        if not gs or bs: continue  # good 语义对, bad 必须破坏
        sample={"sample_id":f"e6_protobuf_{i:03d}","representation":"protobuf","experiment":"E6",
                "bug_type":"format_"+btype,
                "corrupted_hex":bad.hex(),"good_ref_hex":good.hex(),
                "target_behavior":{"fields":tgt["fields"]},
                "one_failing_example":{"note":"corrupted bytes do not decode to target fields"},
                "split":split_for(i),"seed":seed}
        sample["sha256"]=sha256_bytes(bad.hex().encode())
        save(sample,"protobuf",split_for(i)); i+=1

    for m in manifest: append_jsonl(manifest_path,m)
    if verbose:
        import collections
        c=collections.Counter(m["representation"] for m in manifest)
        print(f"[E6-inject] 生成 {count} 个 bug 样本 -> {out_dir}; by rep: {dict(c)}")
    return manifest


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data/e6_bugs")
    ap.add_argument("--manifest",default="data/manifests/manifest_e6.jsonl")
    ap.add_argument("--n_each",type=int,default=100)
    args=ap.parse_args()
    generate(args.out,args.manifest,n_each=args.n_each)
