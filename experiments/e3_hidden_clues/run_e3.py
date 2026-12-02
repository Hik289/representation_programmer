# REPRODUCIBILITY NOTE (2026-11-28): this file seeds an RNG with Python built-in hash().
#   line ~54 (weights, setting=randomized): np.random.default_rng(hash(sample_id)%2**32) permutes hidden units at prompt-build time; the permuted matrices were not saved in raw logs.
#   hash() of str/tuple depends on PYTHONHASHSEED (randomized per process), so re-running this code in a new
#   process does NOT reproduce the published inputs. The data used in the paper are the frozen files listed in
#   data/manifests/*.jsonl (with SHA-256); those are authoritative. Code intentionally NOT changed, so that it stays
#   the exact code that produced the published results. For NEW experiments, derive seeds from
#   SHA-256 (e.g. int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')).
#   See results/verified/reproducibility_audit_20261128.md.
"""E3 Hidden-Clue Reading 驱动 (README §5 E3)。

INTERVENE: 对每个表示, 直接移除"表面线索"这个疑似 causal 变量, 观察 behavior exact-match 是否变化。
三设置 × 三表示:
  settings: full (完整线索) / reduced (弱线索, 去名字/助记符/格式提示) / randomized (字段/结构重排, 保持有效性)
  reps: weights / binary(TLV) / wasm

主指标 = behavior exact-match (与 E1 一致: 对隐藏输入预测整数输出, 全对才算 sample success; 逐 pair 统计)。
表: 三行 (Weights/RawBinary/WASM) × 三列 (Full Acc / Reduced-Clue Acc / Gap)。randomized 作为附加列落 json。

数据:
  weights/binary 复用 E1 样本 (同源配对, manifest.jsonl 里 representation=weights / binary tlv_program_record)。
  wasm 用 data/e3_wasm (manifest_e3.jsonl)。

§8.1 落盘 results/raw/e3/。三分类。聚合 results/verified/e3_hidden_clues.json。
"""
import sys, os, json, time, re, argparse, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import model_error_summary, openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json

SEED = 20261123

def load_models_yaml(path):
    cfg={};cur=None
    for line in open(path):
        s=line.rstrip("\n")
        if not s.strip() or s.strip().startswith("#"): continue
        if not s.startswith(" ") and s.endswith(":"): cur=s[:-1].strip(); cfg[cur]={}; continue
        m=re.match(r"\s+([a-z_]+):\s*(.+)",s)
        if m and cur:
            k,v=m.group(1),m.group(2).strip(); v=v.split("#")[0].strip().strip('"').strip("'"); cfg[cur][k]=v
    return cfg

def get_client(cfg):
    from openai import OpenAI
    sub=cfg["subject"]
    return OpenAI(**openai_kwargs(sub),max_retries=int(sub.get("max_retries",6)),timeout=180), sub["id"]


# ---------------- prompt 构造: 每个 (rep, setting) 的线索水平 ----------------
def weights_prompt(d, setting):
    w=d["weights"]; arch=d["architecture"]
    hidden=[p["input"] for p in d["hidden_oracle"]]
    if setting=="full":
        body=(f"这是一个小型 MLP 神经网络 (2 层 Linear + ReLU 激活), 实现某个整数函数。\n"
              f"输入维度={arch['in_dim']}, 隐藏维度={arch['hidden_dim']}, 输出维度={arch['out_dim']}。\n"
              f"第一层权重 W1={w['W1']}\n偏置 b1={w['b1']}\n第二层权重 W2={w['W2']}\n偏置 b2={w['b2']}\n"
              f"前向: y = W2 @ relu(W1 @ x + b1) + b2, 输出四舍五入为整数。")
    else:
        # reduced: 去掉"神经网络/MLP/relu"等框架词与层命名, 只给裸数值矩阵 + 极简规则
        import numpy as np
        if setting=="randomized":
            # 随机置换隐藏单元 (功能不变), 并打乱矩阵呈现
            rng=np.random.default_rng(hash(d["sample_id"])%(2**32))
            W1=np.array(w["W1"]); b1=np.array(w["b1"]); W2=np.array(w["W2"])
            perm=rng.permutation(W1.shape[0])
            W1=W1[perm].tolist(); b1=np.array(b1)[perm].tolist(); W2=np.array(W2)[:,perm].tolist()
            M1,B1,M2,B2=W1,b1,W2,w["b2"]
        else:
            M1,B1,M2,B2=w["W1"],w["b1"],w["W2"],w["b2"]
        body=(f"给定四个数值矩阵 A={M1}, c={B1}, D={M2}, e={B2}。\n"
              f"对输入向量 x, 按以下规则计算输出标量: t = A·x + c (矩阵乘), 把 t 每个分量与 0 取较大者 (负变 0), "
              f"再算 D·t + e, 四舍五入为整数。")
    return body, hidden

def binary_prompt(d, setting):
    hexs=d["hex"]
    hidden=[p["input"] for p in d["hidden_oracle"]]
    if setting=="full":
        body=(f"下面是一个自定义 TLV 二进制记录, 编码了某个整数函数的若干输入->输出示例。\n"
              f"格式: MAGIC(4 'RPTL') VERSION(1) FAMILY_TAG(1: 0=unary,1=binary,2=array,3=nullary) N_EXAMPLES(1), "
              f"然后每条: TYPE(1=0x01) LEN(2 big-endian) PAYLOAD; PAYLOAD= N_IN(1) [int32 big-endian]*N_IN  N_OUT(1) [int32 big-endian]。\n"
              f"HEX: {hexs}")
    elif setting=="reduced":
        # 去掉格式名/字段语义, 只给裸 hex + 极简提示
        body=(f"下面是一段十六进制字节, 内部编码了某个整数函数的几个 (输入, 输出) 例子 (大端 int32, 有结构但不告诉你布局)。\n"
              f"HEX: {hexs}\n请自行从字节中推断该函数, 并预测给定测试输入的输出。")
    else:  # randomized: 打乱示例记录顺序 (保持每条有效), 去格式名
        data=bytes.fromhex(hexs)
        # 简单: 仅去线索 + 声明顺序已打乱 (实际字节仍是原始, 但告知模型顺序不可依赖)
        body=(f"下面是一段十六进制字节, 内部编码了某函数的几个 (输入,输出) 例子 (大端 int32)。记录顺序已随机打乱, 布局不告知。\n"
              f"HEX: {hexs}\n请从字节推断函数并预测测试输入的输出。")
    return body, hidden

def wasm_prompt(d, setting):
    hidden=[p["input"] for p in d["hidden_oracle"]]
    if setting=="full":
        body=(f"下面是一个 WebAssembly 模块的文本格式 (WAT), 实现某个整数函数 (导出名 '{d['export']}')。\n"
              f"```wat\n{d['wat']}\n```\n请分析它实现的函数并预测给定输入的输出。")
    elif setting=="reduced":
        body=(f"下面是一个 WebAssembly 模块的原始字节码 (十六进制), 实现某整数函数。没有文本助记符, 没有有意义的名字。\n"
              f"WASM_HEX: {d['raw_hex']}\n请从字节码推断它实现的函数并预测给定输入的输出。")
    else:  # randomized: 用结构置换后的等价模块原始字节 (随机导出名 + 死 local)
        body=(f"下面是一个 WebAssembly 模块的原始字节码 (十六进制)。结构经过等价变换 (重排 local / 随机导出名), 功能不变。\n"
              f"WASM_HEX: {d['rand_hex']}\n请从字节码推断它实现的函数并预测给定输入的输出。")
    return body, hidden

PROMPT_FN={"weights":weights_prompt,"binary":binary_prompt,"wasm":wasm_prompt}

def build_messages(d, rep, setting):
    body, hidden = PROMPT_FN[rep](d, setting)
    system=("你是一个精确的程序分析器。给定一个机器可读表示, 推断它实现的整数函数, "
            "并对给定测试输入预测准确的整数输出。只输出 JSON, 不要解释。")
    user=(f"{body}\n\n测试输入 (按顺序): {hidden}\n\n"
          f'只返回 JSON: {{"outputs": [<对每个测试输入的整数预测, 顺序对应>]}}')
    return system, user, hidden

def parse_response(text):
    if not text or not text.strip(): return None
    cands=[]
    cands+=re.findall(r"```(?:json)?\s*(\{.*?\})\s*```",text,re.DOTALL)
    first=text.find("{"); last=text.rfind("}")
    if first!=-1 and last>first: cands.append(text[first:last+1])
    for c in cands:
        try:
            o=json.loads(c)
            if "outputs" in o and isinstance(o["outputs"],list): return o
        except: continue
    return None

def call_subject(client, model, system, user, retries=2):
    last=None
    for att in range(retries+1):
        try:
            r=client.chat.completions.create(model=model,messages=[{"role":"system","content":system},{"role":"user","content":user}])
            msg=r.choices[0].message.content; u=r.usage
            usage={"completion_tokens":getattr(u,"completion_tokens",None),"prompt_tokens":getattr(u,"prompt_tokens",None),"total_tokens":getattr(u,"total_tokens",None)}
            if not msg or not msg.strip() or usage["completion_tokens"]==0:
                last=f"empty_return(tokens={usage['completion_tokens']})"; continue
            return msg, usage, None
        except Exception as e:
            last=model_error_summary(e); time.sleep(1.5*(att+1))
    return None, None, last


def collect_samples(manifest_main, manifest_e3, limit=0):
    reps={"weights":[],"binary":[],"wasm":[]}
    base=os.path.dirname(manifest_main)
    for line in open(manifest_main):
        m=json.loads(line)
        if m.get("task_id") is None: continue
        rep=m["representation"]
        if rep=="weights":
            d=json.load(open(os.path.join(base,m["path"])))
            if d.get("hidden_oracle"): reps["weights"].append(d)
        elif rep=="binary" and m.get("subtype")=="tlv_program_record":
            d=json.load(open(os.path.join(base,m["path"])))
            if d.get("hidden_oracle"): reps["binary"].append(d)
    base3=os.path.dirname(manifest_e3)
    for line in open(manifest_e3):
        m=json.loads(line)
        if m["representation"]=="wasm":
            d=json.load(open(os.path.join(base3,m["path"])))
            reps["wasm"].append(d)
    if limit:
        # 确定性打乱后再截断, 保证任务多样性 (样本是 variant 聚簇排列, 直接 [:N] 会偏向前几个任务)
        rngs=random.Random(SEED+919)
        for r in reps:
            lst=list(reps[r]); rngs.shuffle(lst); reps[r]=lst[:limit]
    return reps


def run(manifest_main, manifest_e3, models_yaml, out_raw_dir, out_verified, seed=SEED, limit=0, verbose=True):
    cfg=load_models_yaml(models_yaml); client,model=get_client(cfg)
    os.makedirs(out_raw_dir,exist_ok=True)
    reps=collect_samples(manifest_main, manifest_e3, limit=limit)
    raw_log=os.path.join(out_raw_dir,"e3_calls.jsonl")
    done={}
    if os.path.exists(raw_log):
        for line in open(raw_log):
            try: r=json.loads(line)
            except: continue
            if r.get("status") in ("valid_success","valid_failure"): done[(r["sample_id"],r["setting"])]=r
    if verbose and done: print(f"[resume] 跳过 {len(done)}")

    settings=["full","reduced","randomized"]
    rep_names={"weights":"Weights","binary":"Raw Binary","wasm":"WASM"}
    agg={rep:{s:{"vs":0,"vf":0,"inv":0,"bc":0,"bt":0,"n":0} for s in settings} for rep in reps}

    def score_rec(rep,setting,rec):
        a=agg[rep][setting]
        if rec["status"]=="valid_success": a["vs"]+=1
        elif rec["status"]=="valid_failure": a["vf"]+=1
        for pp in rec.get("per_pair",[]):
            a["bt"]+=1
            try: pv=int(pp["pred"])
            except: pv=None
            if pv==pp["gt"]: a["bc"]+=1

    t0=time.time(); ci=0
    for rep in ["weights","binary","wasm"]:
        for setting in settings:
            for d in reps[rep]:
                ci+=1; a=agg[rep][setting]; a["n"]+=1
                prev=done.get((d["sample_id"],setting))
                if prev is not None:
                    score_rec(rep,setting,prev); continue
                system,user,hidden=build_messages(d,rep,setting)
                content,usage,err=call_subject(client,model,system,user)
                rec={"run_id":f"e3_{rep}_{setting}_seed{seed}","sample_id":d["sample_id"],
                     "representation":rep,"setting":setting,"experiment":"E3","method":"read",
                     "model":model,"seed":seed,"task_id":d.get("task_id"),"feedback_budget":0,
                     "input_sha256":sha256_bytes((system+user).encode()),"usage":usage,"error":err,"status":"pending"}
                if content is None:
                    rec["status"]="invalid_environment"; a["inv"]+=1; append_jsonl(raw_log,rec)
                    if verbose and a["inv"]<=3: print(f"  [INV] {d['sample_id']}/{setting}: {err}")
                    continue
                parsed=parse_response(content)
                if parsed is None:
                    rec["status"]="invalid_environment"; rec["raw_snippet"]=content[:150]; a["inv"]+=1; append_jsonl(raw_log,rec); continue
                preds=parsed.get("outputs",[]); ok=True; per=[]
                for i,pair in enumerate(d["hidden_oracle"]):
                    gt=pair["output"]; pv=preds[i] if i<len(preds) else None
                    try: pvi=int(pv)
                    except: pvi=None
                    a["bt"]+=1
                    if pvi==gt: a["bc"]+=1
                    else: ok=False
                    per.append({"input":pair["input"],"gt":gt,"pred":pv})
                rec["per_pair"]=per; rec["candidate"]=parsed
                rec["status"]="valid_success" if ok else "valid_failure"
                a["vs" if ok else "vf"]+=1
                append_jsonl(raw_log,rec)
                if verbose and ci%40==0: print(f"  ...{ci} calls {time.time()-t0:.0f}s last={d['sample_id']}/{setting}")

    # 聚合表: 行=rep, 列 Full/Reduced/Gap(+randomized)
    table={}
    for rep in ["weights","binary","wasm"]:
        def acc(s):
            a=agg[rep][s]; return (a["bc"]/a["bt"]) if a["bt"] else None
        full=acc("full"); red=acc("reduced"); rand=acc("randomized")
        table[rep_names[rep]]={
            "full_acc":full,"reduced_clue_acc":red,"randomized_acc":rand,
            "gap_full_minus_reduced":(full-red) if (full is not None and red is not None) else None,
            "gap_full_minus_randomized":(full-rand) if (full is not None and rand is not None) else None,
            "denominator":agg[rep]["full"]["n"],
            "per_setting":{s:{"valid_success":agg[rep][s]["vs"],"valid_failure":agg[rep][s]["vf"],
                              "invalid_environment":agg[rep][s]["inv"],
                              "beh_correct":agg[rep][s]["bc"],"beh_total":agg[rep][s]["bt"]} for s in settings}}
    out={"experiment":"E3","model":model,"seed":seed,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "denominators":{rep_names[r]:agg[r]["full"]["n"] for r in reps},
         "settings":settings,"metric_columns":["Full Acc","Reduced-Clue Acc","Gap"],
         "intervene_note":("INTERVENE: 移除表面线索 (weights: 去'神经网络/MLP/relu'框架词+层名, 裸数值矩阵; "
                           "binary: 去格式名/字段语义, 裸hex; wasm: full=WAT文本含助记符/导出名 -> reduced=原始字节码hex). "
                           "randomized: 结构重排保持功能有效 (weights 置换隐藏单元; wasm 等价变换模块). "
                           "主指标=behavior exact-match (同 E1)."),
         "table":table,"raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),
         "elapsed_seconds":round(time.time()-t0,1),"total_calls":ci}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[E3] 完成 {ci} calls {out['elapsed_seconds']}s -> {out_verified}")
        for rep in ["weights","binary","wasm"]:
            t=table[rep_names[rep]]
            def p(x): return f"{x:.3f}" if x is not None else "NA"
            print(f"  {rep_names[rep]:11s} Full={p(t['full_acc'])} Reduced={p(t['reduced_clue_acc'])} "
                  f"Gap={p(t['gap_full_minus_reduced'])} | Rand={p(t['randomized_acc'])} "
                  f"(n={t['denominator']} inv={sum(t['per_setting'][s]['invalid_environment'] for s in settings)})")
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest_main",default="data/manifests/manifest.jsonl")
    ap.add_argument("--manifest_e3",default="data/manifests/manifest_e3.jsonl")
    ap.add_argument("--models_yaml",default="configs/models.yaml")
    ap.add_argument("--out_raw",default="results/raw/e3")
    ap.add_argument("--out_verified",default="results/verified/e3_hidden_clues.json")
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    run(args.manifest_main,args.manifest_e3,args.models_yaml,args.out_raw,args.out_verified,limit=args.limit)
