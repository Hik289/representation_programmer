"""E8 跨表示迁移 + 控制数据生成器 (README §5 E8 + §6)。

三臂对照数据:
  - zero-shot: 直接在目标表示上做任务
  - cross-rep-examples: 先看另一表示的 3-5 个已解样例, 再做目标表示
  - randomized-format: 目标表示随机化 (随机 opcode / 字段布局), 给同等格式说明

四行迁移对:
  WASM→Custom VM / ELF→WASM / Protobuf→Custom TLV / Weights Behavior→WASM

核心控制 (剥离"格式先验记忆" vs "真实结构归纳"):
  - Custom VM: 为同一操作集 (add/sub/mul/const/...) 随机分配 opcode 字节 (每套 VM 不同映射),
    给精简 ISA 说明。模型不能靠"记住的 WASM opcode", 必须从说明归纳。
  - Custom TLV: 随机字段顺序/宽度/字节序, 给匹配规范。
  - 独立解释器执行 custom VM / 解析 custom TLV 作为真值。

seed=20261123。100 套随机 opcode 映射 + 100 套自定义 TLV 布局。
"""
import sys, os, json, struct, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.sha_util import sha256_bytes, atomic_write_json, append_jsonl

SEED=20261123

# ---------------- Custom VM: 随机 opcode 映射的栈式小 VM ----------------
# 操作集 (固定语义, 随机字节编码):
#   PUSH <imm>  : 压入立即数 (imm 为 1 字节有符号)
#   LOAD <idx>  : 压入输入参数 idx
#   ADD SUB MUL : 弹2压1
#   NEG         : 弹1压1 取负
#   HALT        : 停, 栈顶为输出
VM_OPS=["PUSH","LOAD","ADD","SUB","MUL","NEG","HALT"]

def make_vm_mapping(rng):
    """随机分配 opcode 字节 (0..255) 给每个操作, 唯一。返回 {op:byte}。"""
    bytes_pool=rng.sample(range(1,256), len(VM_OPS))
    return {op:bytes_pool[i] for i,op in enumerate(VM_OPS)}

def vm_assemble(program, mapping):
    """program: list of (op, arg?) -> bytes。PUSH/LOAD 带 1 字节 arg。"""
    out=bytearray()
    for instr in program:
        op=instr[0]; out.append(mapping[op])
        if op in ("PUSH","LOAD"):
            out.append(instr[1] & 0xff)
    return bytes(out)

def vm_execute(code, mapping, inputs):
    """独立解释器 (真值)。返回栈顶输出 或 None (非法)。"""
    inv={v:k for k,v in mapping.items()}
    stack=[]; i=0
    try:
        while i < len(code):
            op=inv.get(code[i]); i+=1
            if op is None: return None
            if op=="PUSH":
                v=code[i]; i+=1; v=v-256 if v>=128 else v; stack.append(v)
            elif op=="LOAD":
                idx=code[i]; i+=1
                if idx>=len(inputs): return None
                stack.append(inputs[idx])
            elif op=="ADD": b=stack.pop();a=stack.pop();stack.append(a+b)
            elif op=="SUB": b=stack.pop();a=stack.pop();stack.append(a-b)
            elif op=="MUL": b=stack.pop();a=stack.pop();stack.append(a*b)
            elif op=="NEG": stack.append(-stack.pop())
            elif op=="HALT": return stack[-1] if stack else None
        return stack[-1] if stack else None
    except Exception:
        return None

# 任务 -> VM 程序
def vm_program_for(task):
    P={
     "add":[("LOAD",0),("LOAD",1),("ADD",),("HALT",)],
     "sub":[("LOAD",0),("LOAD",1),("SUB",),("HALT",)],
     "mul":[("LOAD",0),("LOAD",1),("MUL",),("HALT",)],
     "add_const_5":[("LOAD",0),("PUSH",5),("ADD",),("HALT",)],
     "negate":[("LOAD",0),("NEG",),("HALT",)],
     "double":[("LOAD",0),("PUSH",2),("MUL",),("HALT",)],
     "sub_const_3":[("LOAD",0),("PUSH",3),("SUB",),("HALT",)],
    }
    fn={
     "add":lambda a,b:a+b,"sub":lambda a,b:a-b,"mul":lambda a,b:a*b,
     "add_const_5":lambda a:a+5,"negate":lambda a:-a,"double":lambda a:2*a,"sub_const_3":lambda a:a-3,
    }
    npar={"add":2,"sub":2,"mul":2,"add_const_5":1,"negate":1,"double":1,"sub_const_3":1}
    return P[task],fn[task],npar[task]

VM_TASKS=["add","sub","mul","add_const_5","negate","double","sub_const_3"]

# ---------------- Custom TLV: 随机布局 ----------------
def make_tlv_layout(rng):
    """随机: 字节序, 字段宽度, magic。"""
    return {"endian":rng.choice([">","<"]),"width":rng.choice([2,4]),
            "magic":bytes(rng.sample(range(65,91),4))}

def tlv_encode(fields, layout):
    e=layout["endian"]; w=layout["width"]
    out=bytearray(layout["magic"]); out.append(len(fields))
    fmt={2:"H",4:"I"}[w]
    for tag,val in fields:
        out.append(tag); out+=struct.pack(e+fmt, val)
    return bytes(out)

def tlv_decode(data, layout):
    e=layout["endian"]; w=layout["width"]; fmt={2:"H",4:"I"}[w]
    if data[:4]!=layout["magic"]: return None
    n=data[4]; off=5; fields=[]
    try:
        for _ in range(n):
            tag=data[off]; off+=1
            (v,)=struct.unpack(e+fmt, data[off:off+w]); off+=w
            fields.append((tag,v))
        return fields
    except Exception:
        return None


def generate(out_dir, manifest_path, seed=SEED, n_vm=100, n_tlv=100, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    rng=random.Random(seed)
    manifest=[]; count=0
    def save(sample, row, subtype, split):
        nonlocal count
        sid=sample["sample_id"]; fpath=os.path.join(out_dir,f"{sid}.json")
        atomic_write_json(fpath,sample)
        manifest.append({"sample_id":sid,"transfer_row":row,"subtype":subtype,"experiment":"E8",
                         "split":split,"path":os.path.relpath(fpath,os.path.dirname(manifest_path)),"sha256":sample["sha256"]})
        count+=1
    def split_for(i): return "dev" if i%5==0 else ("test" if i%5==1 else "train")

    # ---- Row 1: WASM→Custom VM (n_vm 套随机 opcode) ----
    for i in range(n_vm):
        rng2=random.Random(seed*101+i)
        task=VM_TASKS[i%len(VM_TASKS)]
        prog,fn,npar=vm_program_for(task)
        mapping=make_vm_mapping(rng2)
        code=vm_assemble(prog,mapping)
        # hidden tests
        lo,hi=(-6,6) if task=="mul" else (-9,9)
        ins=[[rng2.randint(lo,hi) for _ in range(npar)] for _ in range(6)]
        gt=[fn(*x) for x in ins]
        # 验证解释器与 fn 一致
        vm_out=[vm_execute(code,mapping,x) for x in ins]
        if vm_out!=gt: continue
        sample={"sample_id":f"e8_vm_{i:03d}","transfer_row":"WASM->Custom VM","experiment":"E8",
                "task_id":task,"npar":npar,
                "isa":{op:mapping[op] for op in VM_OPS},  # opcode 映射 (给模型的 ISA 说明)
                "isa_doc":("栈式VM. 指令: PUSH imm(压1字节有符号立即数) / LOAD idx(压输入参数) / "
                           "ADD SUB MUL(弹2压1) / NEG(弹1压1取负) / HALT(停,栈顶=输出). "
                           "每条指令1字节opcode, PUSH/LOAD 后跟1字节参数. opcode 映射见 isa 字段."),
                "target_code_hex":code.hex(),  # zero-shot: 让模型读这段 custom VM 字节推断功能/输出
                "hidden_tests":[{"input":ins[k],"output":gt[k]} for k in range(len(ins))],
                "mapping":mapping,"split":split_for(i),"seed":seed}
        sample["sha256"]=sha256_bytes(code.hex().encode())
        save(sample,"WASM->Custom VM","custom_vm",split_for(i))

    # ---- Row 3: Protobuf→Custom TLV (n_tlv 套随机布局) ----
    for i in range(n_tlv):
        rng2=random.Random(seed*103+i)
        layout=make_tlv_layout(rng2)
        nf=rng2.randint(1,4); used=set(); fields=[]
        for _ in range(nf):
            tag=rng2.randint(1,20)
            while tag in used: tag=rng2.randint(1,20)
            used.add(tag); maxv={2:60000,4:1000000}[layout["width"]]; fields.append((tag,rng2.randint(0,maxv)))
        data=tlv_encode(fields,layout)
        dec=tlv_decode(data,layout)
        if dec!=fields: continue
        sample={"sample_id":f"e8_tlv_{i:03d}","transfer_row":"Protobuf->Custom TLV","experiment":"E8",
                "layout":{"endian":layout["endian"],"width":layout["width"],"magic":layout["magic"].hex()},
                "layout_doc":(f"自定义 TLV: MAGIC(4字节, hex={layout['magic'].hex()}) + N_FIELDS(1字节) + "
                              f"每字段 TAG(1字节) + VALUE({layout['width']}字节 {'大端' if layout['endian']=='>' else '小端'} 无符号)."),
                "target_bytes_hex":data.hex(),  # zero-shot: 读 TLV 字节解析字段
                "target_fields":[[t,v] for t,v in fields],
                "split":split_for(i),"seed":seed}
        sample["sha256"]=sha256_bytes(data.hex().encode())
        save(sample,"Protobuf->Custom TLV","custom_tlv",split_for(i))

    for m in manifest: append_jsonl(manifest_path,m)
    if verbose:
        import collections
        c=collections.Counter(m["transfer_row"] for m in manifest)
        print(f"[E8-gen] 生成 {count} 样本 -> {out_dir}; by row: {dict(c)}")
    return manifest


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="data/e8_transfer")
    ap.add_argument("--manifest",default="data/manifests/manifest_e8.jsonl")
    ap.add_argument("--n_vm",type=int,default=100)
    ap.add_argument("--n_tlv",type=int,default=100)
    args=ap.parse_args()
    generate(args.out,args.manifest,n_vm=args.n_vm,n_tlv=args.n_tlv)
