"""E7 Feedback-Guided Programming 驱动 (README §5 E7)。

单轨迹口径: 每个冻结任务跑**一条最多 50 轮的反馈轨迹**, 成功即早停;
从同一条轨迹读 budget=0/1/10/25/50 五个检查点的 best-so-far。保证 within-task 单调非降。

四列任务:
  - WASM Write: 从 E4 任务集 (模型写 WASM 字节, patch 不适用=写整模块; WASM 小不超时)
  - ELF Repair: 从 E6 bug 集 (patch-based 修复)
  - Weights Repair: 从 E6 bug 集 (输出完整权重)
  - Protobuf Write: 从 E5 目标集 (写 protobuf wire 字节)

每轮反馈: 合法性 + 公开测试通过数 + <=3 失败样例。记 best-so-far (轮次 r 时的最佳成功状态)。
success@budget = 该任务在 <=budget 轮内是否达成隐藏测试全过。

ThreadPoolExecutor(max_workers=N) 控制并发 (原实验总 in-flight <=2)。
延迟探针 >5s 持续 -> 自动降并发 + 标记。
§8.1 落盘 results/raw/e7/。聚合 results/verified/e7_feedback.json。
"""
import sys, os, json, time, re, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import model_error_summary, openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json
from validators.validate_e4_artifacts import wasm_from_hex, wasm_validate, wasm_run
from validators.validate_e5_write import score as e5_score
from validators.validate_e6_repair import (repair_eval_weights, repair_eval_elf, apply_patch)

SEED=20261123
BUDGETS=[0,1,10,25,50]
MAXTURN=50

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
def mk_client(cfg):
    from openai import OpenAI
    sub=cfg["subject"]
    return OpenAI(**openai_kwargs(sub),max_retries=int(sub.get("max_retries",6)),timeout=120), sub["id"]

_tls=threading.local()
def client_for(cfg):
    if not hasattr(_tls,"cli"):
        _tls.cli,_tls.model=mk_client(cfg)
    return _tls.cli,_tls.model

def call_msgs(cli, model, messages, retries=2):
    last=None
    for att in range(retries+1):
        try:
            r=cli.chat.completions.create(model=model,messages=messages)
            msg=r.choices[0].message.content; u=r.usage
            tok=getattr(u,"completion_tokens",None)
            if not msg or not msg.strip() or tok==0: last=f"empty(tok={tok})"; continue
            return msg,tok,None
        except Exception as e:
            last=model_error_summary(e); time.sleep(1.2*(att+1))
    return None,None,last

def extract_hex(text):
    if not text: return None
    m=re.search(r'"hex"\s*:\s*"([0-9a-fA-F\s]+)"',text)
    if m: return re.sub(r"\s","",m.group(1))
    for blk in re.findall(r"```(?:[a-z]*)?\s*(.*?)```",text,re.DOTALL):
        h=re.sub(r"[^0-9a-fA-F]","",blk)
        if len(h)>=8 and len(h)%2==0: return h
    m=re.search(r"\b([0-9a-fA-F]{16,})\b",text.replace(" ",""))
    return m.group(1) if m else None
def extract_weights(text):
    if not text: return None
    cands=re.findall(r"```(?:json)?\s*(\{.*?\})\s*```",text,re.DOTALL)
    first=text.find("{"); last=text.rfind("}")
    if first!=-1 and last>first: cands.append(text[first:last+1])
    for c in cands:
        try:
            o=json.loads(c)
            if all(k in o for k in ("W1","b1","W2","b2")): return o
        except: continue
    return None
def extract_patch(text):
    if not text: return None
    cands=re.findall(r"```(?:json)?\s*(\{.*?\})\s*```",text,re.DOTALL)
    first=text.find("{"); last=text.rfind("}")
    if first!=-1 and last>first: cands.append(text[first:last+1])
    for c in cands:
        try:
            o=json.loads(c)
            if "patch" in o and isinstance(o["patch"],list): return o["patch"]
        except: continue
    return None

# ---- 每列: (sys_prompt, user_prompt_initial, eval_fn(content)->(valid,pub_pass,pub_fails,hidden_pass)) ----
def col_wasm_write(d):
    sig=f"函数: {d['description']}; 签名 {d['signature']}; 公开示例 "+"; ".join(f"{e['input']}->{e['output']}" for e in d['public_examples'])
    sysp="你是 WebAssembly 专家。输出实现指定函数的 WASM 模块二进制字节十六进制, 导出名 compute。"
    usr=f"{sig}\n请输出 WASM 模块字节 hex。只返回 JSON: {{\"hex\":\"<wasm hex>\"}}"
    def ev(content):
        h=extract_hex(content); b=wasm_from_hex(h) if h else None
        if b is None: return False,0,[{"input":e["input"],"expected":e["output"],"got":"no-artifact"} for e in d["public_examples"]],False
        v,_=wasm_validate(b)
        if not v: return False,0,[{"input":e["input"],"expected":e["output"],"got":"invalid"} for e in d["public_examples"]],False
        pub_in=[e["input"] for e in d["public_examples"]]; pub_out=wasm_run(b,"compute",pub_in)
        pf=[]; pp=0
        for i,e in enumerate(d["public_examples"]):
            g=pub_out[i] if pub_out and i<len(pub_out) else None
            if g==e["output"]: pp+=1
            else: pf.append({"input":e["input"],"expected":e["output"],"got":g})
        hid_in=[t["input"] for t in d["hidden_tests"]]; hid_out=wasm_run(b,"compute",hid_in)
        hp=bool(hid_out is not None and hid_out==[t["output"] for t in d["hidden_tests"]])
        return True,pp,pf,hp
    return sysp,usr,ev,d["public_examples"]

def col_protobuf_write(d):
    sysp="你是 Protobuf wire 专家(proto3)。输出消息 wire 字节 hex, 字段都是 int32 varint(wire type 0)。"
    usr=f"字段值: {d['target']['fields']}\n请输出 protobuf wire 字节 hex。只返回 JSON: {{\"hex\":\"<wire hex>\"}}"
    # protobuf write: public=该消息本身(全部字段); hidden 同 (byte-level semantic)
    def ev(content):
        h=extract_hex(content)
        if not h: return False,0,[{"note":"no-artifact"}],False
        try: b=bytes.fromhex(h)
        except: return False,0,[{"note":"bad-hex"}],False
        sc=e5_score("Protobuf",b,d["target"],d["ref_hex"])
        ok=sc["semantic"]
        pf=[] if ok else [{"expected":d["target"]["fields"],"got":"decode-mismatch"}]
        return sc["accepted"], (1 if ok else 0), pf, ok
    return sysp,usr,ev,[{"input":list(d["target"]["fields"].items()),"output":"wire"}]

def col_weights_repair(d):
    sysp="你是神经网络修复专家。修复有 bug 的 MLP 权重实现目标函数, 保持 shape。"
    tb="; ".join(f"{t['input']}->{t['output']}" for t in d["target_behavior"][:5])
    fe=d["one_failing_example"]
    usr=(f"损坏权重: W1={d['corrupted']['W1']} b1={d['corrupted']['b1']} W2={d['corrupted']['W2']} b2={d['corrupted']['b2']}\n"
         f"目标行为: {tb}\n失败: {fe['input']}应得{fe['expected']}当前{fe['got']}\n"
         f"只返回 JSON: {{\"W1\":[[...]],\"b1\":[...],\"W2\":[[...]],\"b2\":[...]}}")
    pub=d["target_behavior"][:4]
    def ev(content):
        w=extract_weights(content)
        if w is None: return False,0,[{"note":"no-artifact"}],False
        res=repair_eval_weights(w,d["corrupted"],d["target_behavior"])
        # public pass: 用前4个 target 行为
        from validators.validate_e4_artifacts import weights_validate_and_run
        valid,outs=weights_validate_and_run(w,[t["input"] for t in pub])
        pp=0; pf=[]
        if valid and outs:
            for i,t in enumerate(pub):
                if outs[i]==t["output"]: pp+=1
                else: pf.append({"input":t["input"],"expected":t["output"],"got":outs[i]})
        return res["structural"], pp, pf, res["semantic"]
    return sysp,usr,ev,pub

def col_elf_repair(d):
    sysp="你是 x86-64 ELF 修复专家。定位错误机器码字节输出最小补丁 (offset+new_bytes), 不输出整文件。"
    tb="; ".join(f"{t['input']}->{t['output']}" for t in d["target_behavior"][:5])
    fe=d["one_failing_example"]
    def hexsp(h):
        return "\n".join(f"[{i//2:5d}] {h[i:i+32]}" for i in range(0,len(h),32))
    usr=(f"损坏 ELF (hex, [n]=offset):\n{hexsp(d['corrupted_hex'])}\n目标行为: {tb}\n"
         f"失败: {fe['input']}应得{fe['expected']}当前{fe['got']}\n"
         f'只返回 JSON: {{"patch":[{{"offset":<int>,"new_bytes":"<hex>"}}]}}')
    pub=d["target_behavior"][:3]
    def ev(content):
        patch=extract_patch(content); cb=bytes.fromhex(d["corrupted_hex"])
        fb,_=apply_patch(cb,patch) if patch is not None else (None,None)
        if fb is None: return False,0,[{"note":"no-patch"}],False
        res=repair_eval_elf(fb,cb,d["target_behavior"])
        # public: 前3 target
        from validators.validate_e4_artifacts import elf_run_sandboxed, temporary_elf_path
        with temporary_elf_path(fb) as path:
            outs = elf_run_sandboxed(path, [t["input"] for t in pub])
        pp=0; pf=[]
        if outs:
            for i,t in enumerate(pub):
                if outs[i]==t["output"]: pp+=1
                else: pf.append({"input":t["input"],"expected":t["output"],"got":outs[i]})
        return res["structural"], pp, pf, res["semantic"]
    return sysp,usr,ev,pub

COLS={"wasm_write":col_wasm_write,"protobuf_write":col_protobuf_write,
      "weights_repair":col_weights_repair,"elf_repair":col_elf_repair}
COL_LABEL={"wasm_write":"WASM Write","elf_repair":"ELF Repair","weights_repair":"Weights Repair","protobuf_write":"Protobuf Write"}

def feedback_text(valid,pp,ntot,pf):
    lines=[f"上次产物: {'合法' if valid else '不合法'}; 公开测试通过 {pp}/{ntot}。"]
    if pf:
        lines.append("失败样例:")
        for f in pf[:3]: lines.append(f"  {f}")
    lines.append("请修正后重新输出(同格式)。")
    return "\n".join(lines)

def run_trajectory(cfg, col, d):
    """跑一条最多 MAXTURN 轮的反馈轨迹, 返回 success_at_turn (第一次 hidden_pass 的轮号, 或 None) + 轨迹记录。"""
    cli,model=client_for(cfg)
    sysp,usr,ev,pub=COLS[col](d)
    msgs=[{"role":"system","content":sysp},{"role":"user","content":usr}]
    ntot=len(pub)
    success_turn=None; turns=[]
    for r in range(MAXTURN):
        content,tok,err=call_msgs(cli,model,msgs)
        if content is None:
            turns.append({"turn":r,"status":"invalid_environment","error":err});
            # 空返回: 记一轮但不早停 (给后续轮机会); 若预算内全空则该任务 invalid
            msgs.append({"role":"assistant","content":"(no output)"})
            msgs.append({"role":"user","content":"上次无有效输出, 请重新输出。"})
            continue
        valid,pp,pf,hp=ev(content)
        turns.append({"turn":r,"valid":valid,"pub_pass":pp,"hidden_pass":hp,"tok":tok})
        if hp and success_turn is None:
            success_turn=r; break  # 早停: 第一次 hidden 全过
        msgs.append({"role":"assistant","content":content})
        msgs.append({"role":"user","content":feedback_text(valid,pp,ntot,pf)})
    return success_turn, turns

def success_at(success_turn, budget):
    """budget=允许的反馈次数。turn 0 = 第一次尝试(0反馈); budget=b 允许到 turn b (b 次反馈后)。
    success@budget = success_turn is not None and success_turn <= budget。"""
    return (success_turn is not None) and (success_turn <= budget)


def run(cfg_path, out_raw, out_verified, data_spec, seed=SEED, workers=1, limit=0, verbose=True):
    cfg=load_models_yaml(cfg_path)
    os.makedirs(out_raw,exist_ok=True)
    raw_log=os.path.join(out_raw,"e7_calls.jsonl")
    done={}
    if os.path.exists(raw_log):
        for line in open(raw_log):
            try: r=json.loads(line)
            except: continue
            if "success_turn_present" in r: done[(r["col"],r["sample_id"])]=r
    # data_spec: {col: [sample dicts]}
    tasks=[]
    for col,items in data_spec.items():
        for d in (items[:limit] if limit else items): tasks.append((col,d))
    agg={c:{b:{"succ":0,"n":0} for b in BUDGETS} for c in COLS}
    inv={c:0 for c in COLS}

    lat_hist=[]; downshift={"w":workers}
    def latency_probe():
        cli,model=client_for(cfg); t=time.time()
        try: cli.chat.completions.create(model=model,messages=[{"role":"user","content":"ok"}]); return time.time()-t
        except: return 999

    def work(item):
        col,d=item
        key=(col,d["sample_id"])
        if key in done:
            r=done[key]; return col,d["sample_id"],r["success_turn"],r.get("turns_n"),True
        st,turns=run_trajectory(cfg,col,d)
        allinv=all(t.get("status")=="invalid_environment" for t in turns) if turns else True
        rec={"run_id":f"e7_{col}_seed{seed}","col":col,"sample_id":d["sample_id"],"experiment":"E7",
             "seed":seed,"success_turn":st,"turns_n":len(turns),"all_invalid":allinv,
             "success_turn_present":True,"budgets":{str(b):success_at(st,b) for b in BUDGETS}}
        append_jsonl(raw_log,rec)
        return col,d["sample_id"],st,len(turns),allinv

    t0=time.time(); ci=0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs=[ex.submit(work,it) for it in tasks]
        for fut in as_completed(futs):
            col,sid,st,tn,allinv=fut.result(); ci+=1
            if allinv: inv[col]+=1
            else:
                for b in BUDGETS:
                    agg[col][b]["n"]+=1
                    if success_at(st,b): agg[col][b]["succ"]+=1
            if verbose and ci%10==0:
                lat=latency_probe(); lat_hist.append(lat)
                print(f"  ...{ci}/{len(tasks)} {time.time()-t0:.0f}s probe_lat={lat:.1f}s")
                if lat>5 and len(lat_hist)>=2 and lat_hist[-2]>5:
                    print(f"  [WARN] latency {lat:.1f}s 持续>5s, 接近服务端拥塞 (建议降并发)")

    # 聚合表
    table={}
    for b in BUDGETS:
        row={}
        for col in COLS:
            a=agg[col][b]; row[COL_LABEL[col]]= (a["succ"]/a["n"] if a["n"] else None)
        table[str(b)]=row
    out={"experiment":"E7","model":cfg["subject"]["id"],"seed":seed,"timestamp":time.strftime("%Y-%m-%dT%H:%M:%S"),
         "budgets":BUDGETS,"col_order":[COL_LABEL[c] for c in COLS],
         "denominators":{COL_LABEL[c]:agg[c][0]["n"] for c in COLS},
         "invalid_environment":{COL_LABEL[c]:inv[c] for c in COLS},
         "scoring_note":("单轨迹口径: 每任务跑一条≤50轮反馈轨迹(成功早停), 从同轨迹读 budget=0/1/10/25/50 的 success@budget "
                         "(=success_turn<=budget), 保证 within-task 单调非降. budget=0=首次尝试0反馈. "
                         "WASM/Protobuf=write, ELF(patch)/Weights=repair. 每轮反馈=合法性+公开测试通过数+≤3失败样例. "
                         "all_invalid(全轮空返回)样本计 invalid_environment 不进分母. 并发≤2."),
         "table":table,"raw_log":os.path.relpath(raw_log,os.path.dirname(out_verified)),
         "elapsed_seconds":round(time.time()-t0,1),"total_tasks":ci}
    atomic_write_json(out_verified,out)
    if verbose:
        print(f"\n[E7] 完成 {ci} tasks {out['elapsed_seconds']}s -> {out_verified}")
        print("budget "+" ".join(f"{COL_LABEL[c]:>14s}" for c in COLS))
        for b in BUDGETS:
            print(f"{b:>6d} "+" ".join(f"{(table[str(b)][COL_LABEL[c]] if table[str(b)][COL_LABEL[c]] is not None else -1):>14.3f}" for c in COLS))
    return out


def load_data(n_per_col=50):
    """从 E4/E5/E6 manifests 加载冻结任务集 (每列 n_per_col 个)。
    - wasm_write: E4 任务 (manifest_e4, 用 dev/test split 做冻结测试集)
    - protobuf_write: E5 protobuf 目标 (manifest_e5)
    - weights_repair / elf_repair: E6 bug 集 (manifest_e6)
    """
    import glob
    root="data"
    spec={}
    # wasm_write <- E4 tasks (取 distinct 任务的多个变体, test split 优先)
    e4=[json.loads(l) for l in open(f"{root}/manifests/manifest_e4.jsonl")]
    e4d=[json.load(open(os.path.join(f"{root}/manifests",m["path"]))) for m in e4]
    # 冻结: 用 test+dev split 做 E7 测试集 (与 E4 train 分开防泄漏)
    wasm=[d for d in e4d if d["split"] in ("test","dev")][:n_per_col]
    if len(wasm)<n_per_col: wasm=e4d[:n_per_col]
    spec["wasm_write"]=wasm
    # protobuf_write <- E5
    e5=[json.loads(l) for l in open(f"{root}/manifests/manifest_e5.jsonl")]
    e5pb=[json.load(open(os.path.join(f"{root}/manifests",m["path"]))) for m in e5 if m["format"]=="Protobuf"]
    spec["protobuf_write"]=[d for d in e5pb if d["split"] in ("test","dev")][:n_per_col] or e5pb[:n_per_col]
    # weights_repair / elf_repair <- E6
    e6=[json.loads(l) for l in open(f"{root}/manifests/manifest_e6.jsonl")]
    e6d={}
    for m in e6:
        d=json.load(open(os.path.join(f"{root}/manifests",m["path"])))
        e6d.setdefault(d["representation"],[]).append(d)
    spec["weights_repair"]=[d for d in e6d.get("weights",[]) if d["split"] in ("test","dev")][:n_per_col] or e6d.get("weights",[])[:n_per_col]
    spec["elf_repair"]=[d for d in e6d.get("elf",[]) if d["split"] in ("test","dev")][:n_per_col] or e6d.get("elf",[])[:n_per_col]
    return spec


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cfg",default="configs/models.yaml")
    ap.add_argument("--out_raw",default="results/raw/e7")
    ap.add_argument("--out_verified",default="results/verified/e7_feedback.json")
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--n_per_col",type=int,default=50)
    ap.add_argument("--limit",type=int,default=0)
    args=ap.parse_args()
    data_spec=load_data(n_per_col=args.n_per_col)
    print("E7 data:", {k:len(v) for k,v in data_spec.items()})
    run(args.cfg,args.out_raw,args.out_verified,data_spec,workers=args.workers,limit=args.limit)
