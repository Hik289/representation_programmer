"""rev_2: E8 novel 组合语义任务 (修 Bug2 的 task-template 混杂)。

构造组合/非常见语义任务 (非 add/sub/parity 这种训练常见单操作), 用同一套 VM 原语
(PUSH/LOAD/ADD/SUB/MUL/NEG) 精确实现, 独立解释器验证真值。

2×2 设计: novel/common 任务 × 标准opcode/随机opcode。
关键量: randomization drop on novel = novel标准 − novel随机, 对照 common 的 drop。

novel 任务类 (组合, 不太可能作单一命名操作在训练中反复出现):
  - 多步算术: 2a-b, a*b+a, a*a-b, 3a-7, 2a+3b, (a+b)*2-1
  - 多参: a*b+c, (a+b)-2c, a*b-c
  - 非常见常数: 3a-7, 5a+2, a*4-9
  - 嵌套深度≥3: (a-b)*a, a*a*a (cube), (a+b)*(a-b)=a²-b², a*a+a
"""
import sys, os, json, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.sha_util import sha256_bytes, atomic_write_json, append_jsonl
from generators.generate_e8_transfer import make_vm_mapping, vm_assemble, vm_execute, VM_OPS

SEED=20261123

# novel 任务: (task_id, npar, VM 程序 builder, python fn)
# VM 栈: PUSH imm / LOAD idx / ADD SUB MUL / NEG / HALT
def _novel_defs():
    D=[]
    def add(tid,npar,prog,fn): D.append((tid,npar,prog,fn))
    # 2a-b : LOAD0 PUSH2 MUL LOAD1 SUB HALT
    add("2a_minus_b",2,[("LOAD",0),("PUSH",2),("MUL",),("LOAD",1),("SUB",),("HALT",)], lambda a,b:2*a-b)
    # a*b+a : LOAD0 LOAD1 MUL LOAD0 ADD HALT
    add("ab_plus_a",2,[("LOAD",0),("LOAD",1),("MUL",),("LOAD",0),("ADD",),("HALT",)], lambda a,b:a*b+a)
    # a*a-b : LOAD0 LOAD0 MUL LOAD1 SUB HALT
    add("asq_minus_b",2,[("LOAD",0),("LOAD",0),("MUL",),("LOAD",1),("SUB",),("HALT",)], lambda a,b:a*a-b)
    # 3a-7 : LOAD0 PUSH3 MUL PUSH7 SUB HALT
    add("3a_minus_7",1,[("LOAD",0),("PUSH",3),("MUL",),("PUSH",7),("SUB",),("HALT",)], lambda a:3*a-7)
    # 2a+3b : LOAD0 PUSH2 MUL LOAD1 PUSH3 MUL ADD HALT
    add("2a_plus_3b",2,[("LOAD",0),("PUSH",2),("MUL",),("LOAD",1),("PUSH",3),("MUL",),("ADD",),("HALT",)], lambda a,b:2*a+3*b)
    # (a+b)*2-1 : LOAD0 LOAD1 ADD PUSH2 MUL PUSH1 SUB HALT
    add("aplusb_x2_m1",2,[("LOAD",0),("LOAD",1),("ADD",),("PUSH",2),("MUL",),("PUSH",1),("SUB",),("HALT",)], lambda a,b:(a+b)*2-1)
    # a*b+c : LOAD0 LOAD1 MUL LOAD2 ADD HALT
    add("ab_plus_c",3,[("LOAD",0),("LOAD",1),("MUL",),("LOAD",2),("ADD",),("HALT",)], lambda a,b,c:a*b+c)
    # (a+b)-2c : LOAD0 LOAD1 ADD LOAD2 PUSH2 MUL SUB HALT
    add("aplusb_minus_2c",3,[("LOAD",0),("LOAD",1),("ADD",),("LOAD",2),("PUSH",2),("MUL",),("SUB",),("HALT",)], lambda a,b,c:(a+b)-2*c)
    # a*b-c : LOAD0 LOAD1 MUL LOAD2 SUB HALT
    add("ab_minus_c",3,[("LOAD",0),("LOAD",1),("MUL",),("LOAD",2),("SUB",),("HALT",)], lambda a,b,c:a*b-c)
    # 5a+2 : LOAD0 PUSH5 MUL PUSH2 ADD HALT
    add("5a_plus_2",1,[("LOAD",0),("PUSH",5),("MUL",),("PUSH",2),("ADD",),("HALT",)], lambda a:5*a+2)
    # a*4-9 : LOAD0 PUSH4 MUL PUSH9 SUB HALT
    add("a4_minus_9",1,[("LOAD",0),("PUSH",4),("MUL",),("PUSH",9),("SUB",),("HALT",)], lambda a:a*4-9)
    # (a-b)*a : LOAD0 LOAD1 SUB LOAD0 MUL HALT
    add("aminusb_times_a",2,[("LOAD",0),("LOAD",1),("SUB",),("LOAD",0),("MUL",),("HALT",)], lambda a,b:(a-b)*a)
    # a^3 : LOAD0 LOAD0 MUL LOAD0 MUL HALT
    add("a_cubed",1,[("LOAD",0),("LOAD",0),("MUL",),("LOAD",0),("MUL",),("HALT",)], lambda a:a*a*a)
    # a^2-b^2 : LOAD0 LOAD0 MUL LOAD1 LOAD1 MUL SUB HALT
    add("asq_minus_bsq",2,[("LOAD",0),("LOAD",0),("MUL",),("LOAD",1),("LOAD",1),("MUL",),("SUB",),("HALT",)], lambda a,b:a*a-b*b)
    # a*a+a : LOAD0 LOAD0 MUL LOAD0 ADD HALT
    add("asq_plus_a",1,[("LOAD",0),("LOAD",0),("MUL",),("LOAD",0),("ADD",),("HALT",)], lambda a:a*a+a)
    return D

NOVEL=_novel_defs()
# common 任务 (对照, 复用 E8 的训练常见单操作)
COMMON=[
    ("add",2,[("LOAD",0),("LOAD",1),("ADD",),("HALT",)], lambda a,b:a+b),
    ("sub",2,[("LOAD",0),("LOAD",1),("SUB",),("HALT",)], lambda a,b:a-b),
    ("mul",2,[("LOAD",0),("LOAD",1),("MUL",),("HALT",)], lambda a,b:a*b),
    ("negate",1,[("LOAD",0),("NEG",),("HALT",)], lambda a:-a),
    ("double",1,[("LOAD",0),("PUSH",2),("MUL",),("HALT",)], lambda a:2*a),
    ("add_const_5",1,[("LOAD",0),("PUSH",5),("ADD",),("HALT",)], lambda a:a+5),
]

def _sample_inputs(npar, rng, n, lo=-5, hi=5):
    """novel 任务值域收窄 (-5,5) 防 cube/平方溢出 int32 可读范围。"""
    seen=set(); out=[]
    g=0
    while len(out)<n and g<n*50:
        g+=1
        x=tuple(rng.randint(lo,hi) for _ in range(npar))
        if x in seen: continue
        seen.add(x); out.append(list(x))
    return out

def generate(out_dir, manifest_path, seed=SEED, n_variants=4, verbose=True):
    """每个 novel/common 任务生成 n_variants 个实例 (不同随机 opcode 映射 + 不同测试输入)。
    ~15 novel × 4 = 60 novel; 6 common × 4 = 24 common。"""
    os.makedirs(out_dir,exist_ok=True)
    manifest=[]; count=0
    def emit(kind, defs):
        nonlocal count
        for ti,(tid,npar,prog,fn) in enumerate(defs):
            for vi in range(n_variants):
                rng=random.Random(seed*211 + ti*100 + vi + (0 if kind=="novel" else 9999))
                mapping=make_vm_mapping(rng)   # 随机 opcode 映射 (用于 random arm)
                code_rand=vm_assemble(prog,mapping)
                # 标准/已知映射 (固定, 用于 standard arm) —— 用一个固定 canonical 映射
                canon={"PUSH":1,"LOAD":2,"ADD":3,"SUB":4,"MUL":5,"NEG":6,"HALT":7}
                code_std=vm_assemble(prog,canon)
                lo,hi=(-5,5) if kind=="novel" else (-6,6)
                ins=_sample_inputs(npar,rng,6,lo,hi)
                gt=[fn(*x) for x in ins]
                # 独立解释器验证两套映射都正确
                if [vm_execute(code_rand,mapping,x) for x in ins]!=gt: continue
                if [vm_execute(code_std,canon,x) for x in ins]!=gt: continue
                sid=f"e8v2_{kind}_{tid}_{vi:02d}"
                sample={"sample_id":sid,"kind":kind,"task_id":tid,"npar":npar,"experiment":"E8v2",
                        "code_std_hex":code_std.hex(),"mapping_std":canon,
                        "code_rand_hex":code_rand.hex(),"mapping_rand":mapping,
                        "isa_doc":("栈式VM. PUSH imm(压1字节有符号立即数)/LOAD idx(压输入参数)/"
                                   "ADD SUB MUL(弹2压1)/NEG(弹1压1取负)/HALT(停,栈顶=输出). 每指令1字节opcode, PUSH/LOAD后跟1字节参数."),
                        "hidden_tests":[{"input":ins[k],"output":gt[k]} for k in range(len(ins))],
                        "seed":seed}
                sample["sha256"]=sha256_bytes((code_std.hex()+code_rand.hex()).encode())
                fpath=os.path.join(out_dir,f"{sid}.json"); atomic_write_json(fpath,sample)
                manifest.append({"sample_id":sid,"kind":kind,"task_id":tid,"experiment":"E8v2",
                                 "path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":sample["sha256"]})
                count+=1
    emit("novel",NOVEL); emit("common",COMMON)
    for m in manifest: append_jsonl(manifest_path,m)
    if verbose:
        import collections
        c=collections.Counter(m["kind"] for m in manifest)
        print(f"[E8v2-novel] 生成 {count} 实例 -> {out_dir}; {dict(c)}")
    return manifest

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data/e8v2_novel")
    ap.add_argument("--manifest",default="data/manifests/manifest_e8v2.jsonl")
    ap.add_argument("--n_variants",type=int,default=4)
    args=ap.parse_args()
    generate(args.out,args.manifest,n_variants=args.n_variants)
