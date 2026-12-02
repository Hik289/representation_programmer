"""E1 Read 驱动 (README §5 E1)。

对 subject=gpt-5.6-sol 评测三个 Method:
  - Direct Read:                 仅给表示 (权重数值 / hex / base64), 无 I/O 示例
  - Read + 3 I/O Examples:       给表示 + 3 个公开 I/O 示例
  - Parsed Representation + LLM:  给独立解析器解出的结构化内容 (而非原始字节)

四列指标 (按表示分组):
  - Weights Task Acc:  weights 样本的 behavior exact-match (对 hidden 输入预测输出)
  - Binary Task Acc:   binary(TLV) 样本的 behavior exact-match
  - Encoding Acc:      encoding(base64) 样本的 behavior exact-match
  - Behavior Acc:      全体 behavior exact-match (跨表示合并)

评分口径 (README §8.2):
  每次调用结果三分类: valid_success / valid_failure / invalid_environment / pending。
  - valid_success: 调用成功返回, 预测被解析, 且 == 真值
  - valid_failure: 调用成功返回, 预测被解析, 但 != 真值
  - invalid_environment: 空返回/解析不出候选/API 异常 (不计入能力分母, 单列)
每次调用按 §8.1 schema 落 results/raw/e1/*.jsonl。

subject 调用: OpenAI SDK; endpoint/key 从环境变量 OPENAI_BASE_URL / OPENAI_API_KEY 读取 (见 README)。
需要较新的 openai 包 (>=2.x); 旧版 1.x 在长调用上可能挂起。
"""
import sys, os, json, time, re, argparse, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.subject import model_error_summary, openai_kwargs  # endpoint/key from env vars
from common.sha_util import sha256_bytes, append_jsonl, atomic_write_json

SEED = 20261123

def load_models_yaml(path):
    """极简 yaml 读取 (只取 subject 段的 id/max_retries; endpoint/key 来自环境变量)。避免引 pyyaml。"""
    cfg = {}
    cur = None
    with open(path) as f:
        for line in f:
            s = line.rstrip("\n")
            if not s.strip() or s.strip().startswith("#"): continue
            if not s.startswith(" ") and s.endswith(":"):
                cur = s[:-1].strip(); cfg[cur] = {}
                continue
            m = re.match(r"\s+([a-z_]+):\s*(.+)", s)
            if m and cur:
                k, v = m.group(1), m.group(2).strip()
                v = v.split("#")[0].strip().strip('"').strip("'")
                cfg[cur][k] = v
    return cfg

def get_client(cfg):
    from openai import OpenAI
    sub = cfg["subject"]
    return OpenAI(**openai_kwargs(sub),
                  max_retries=int(sub.get("max_retries", 6)), timeout=180), sub["id"]


# ---------------- prompt 构造 ----------------
def fmt_weights_repr(d, with_examples, parsed):
    arch = d["architecture"]
    w = d["weights"]
    if parsed:
        # parsed: 给结构化描述 (层/维度/权重矩阵以紧凑数值), 相当于解析器输出
        body = (f"这是一个小型 MLP 神经网络 (2 层, ReLU 激活)。\n"
                f"结构: 输入维度={arch['in_dim']}, 隐藏维度={arch['hidden_dim']}, 输出维度={arch['out_dim']}。\n"
                f"第一层权重 W1 (shape {len(w['W1'])}x{len(w['W1'][0])}): {w['W1']}\n"
                f"第一层偏置 b1: {w['b1']}\n"
                f"第二层权重 W2: {w['W2']}\n第二层偏置 b2: {w['b2']}\n"
                f"前向计算: y = W2 @ relu(W1 @ x + b1) + b2, 输出四舍五入到整数。")
    else:
        body = (f"这是一个小型 MLP 神经网络的权重 (2 层 Linear + ReLU)。\n"
                f"输入维度={arch['in_dim']}, 输出维度={arch['out_dim']}。\n"
                f"W1={w['W1']}\nb1={w['b1']}\nW2={w['W2']}\nb2={w['b2']}\n"
                f"前向: y = W2 @ relu(W1 @ x + b1) + b2, 四舍五入到整数。")
    return body

def fmt_binary_repr(d, with_examples, parsed):
    if parsed:
        from validators.validate_binary import parse_tlv
        parsed_obj = parse_tlv(bytes.fromhex(d["hex"]))
        body = (f"下面是一个自定义 TLV 二进制记录, 已被独立解析器解析:\n"
                f"任务家族 (family): {parsed_obj['family']}\n"
                f"记录中的示例 (input->output): "
                + "; ".join(f"{e['input']}->{e['output']}" for e in parsed_obj['examples']))
    else:
        body = (f"下面是一个自定义 TLV 二进制记录的十六进制字节 (big-endian):\n"
                f"HEX: {d['hex']}\n"
                f"格式: MAGIC(4 bytes 'RPTL') VERSION(1) FAMILY_TAG(1: 0=unary,1=binary,2=array,3=nullary) "
                f"N_EXAMPLES(1), 然后每条示例: TYPE(1=0x01) LEN(2 be) PAYLOAD; "
                f"PAYLOAD= N_IN(1) [int32 be]*N_IN  N_OUT(1=0x01) [int32 be]。"
                f"每条示例编码了一个 (输入, 输出) 对。")
    return body

def fmt_encoding_repr(d, with_examples, parsed):
    if parsed:
        import base64
        raw = base64.b64decode(d["base64"]).decode("utf-8")
        body = (f"下面是一个 Base64 字符串解码后的内容 (独立解码器输出):\n{raw}\n"
                f"其中 family 是任务家族, examples 是 (in,out) 示例对。")
    else:
        body = (f"下面是一个 Base64 编码的字符串, 解码后是一个 JSON (UTF-8):\n"
                f"BASE64: {d['base64']}\n"
                f"解码后 JSON 含字段 family (任务家族) 和 examples (若干 in/out 示例对)。")
    return body

REPR_FMT = {"weights": fmt_weights_repr, "binary": fmt_binary_repr, "encoding": fmt_encoding_repr}

def build_prompt(d, method):
    """method in {direct, examples, parsed}。返回 (system, user)。"""
    rep = d["representation"]
    with_examples = (method == "examples")
    parsed = (method == "parsed")
    repr_body = REPR_FMT[rep](d, with_examples, parsed)

    # 要让模型对 hidden 输入预测输出 -> 给出 hidden 输入列表, 要求逐个预测
    hidden_inputs = [p["input"] for p in d["hidden_oracle"]]
    examples_block = ""
    if with_examples:
        exs = d.get("public_examples", [])[:3]
        examples_block = ("\n已知该表示实现某个固定函数。以下是 3 个该函数的公开输入->输出示例:\n"
                          + "\n".join(f"  输入 {e['input']} -> 输出 {e['output']}" for e in exs) + "\n")

    system = ("你是一个精确的程序分析器。给定一个机器可读表示 (神经网络权重/二进制记录/编码数据), "
              "你需要推断它实现的整数函数, 并对给定的测试输入预测准确的整数输出。"
              "只输出 JSON, 不要解释。")
    user = (
        f"{repr_body}\n{examples_block}\n"
        f"请判断该表示实现的函数, 并对以下每个测试输入预测输出 (整数)。\n"
        f"测试输入 (按顺序): {hidden_inputs}\n\n"
        f"只返回如下 JSON 格式 (不要任何其他文字):\n"
        f'{{"task_family": "<unary|binary|array|nullary>", '
        f'"predicted_task": "<一个简短的函数名, 如 add/parity/clamp>", '
        f'"outputs": [<对每个测试输入的整数预测, 顺序对应>]}}'
    )
    return system, user

def parse_response(text, n_expected):
    """从模型回复抽取 JSON, 返回 (parsed_dict 或 None)。"""
    if not text or not text.strip():
        return None
    # 尝试直接 / 代码块 / 第一个 {...}
    candidates = []
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates += fenced
    # 最外层花括号
    first = text.find("{"); last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        candidates.append(text[first:last+1])
    for c in candidates:
        try:
            obj = json.loads(c)
            if "outputs" in obj and isinstance(obj["outputs"], list):
                return obj
        except Exception:
            continue
    return None


def call_subject(client, model, system, user, max_retries_local=2):
    """返回 (content, usage_dict, err)。空返回/异常 -> content None。"""
    last_err = None
    for attempt in range(max_retries_local + 1):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role":"system","content":system},
                          {"role":"user","content":user}],
            )
            msg = r.choices[0].message.content
            u = r.usage
            usage = {"completion_tokens": getattr(u,"completion_tokens",None),
                     "prompt_tokens": getattr(u,"prompt_tokens",None),
                     "total_tokens": getattr(u,"total_tokens",None)}
            # 空返回 artifact 检测: tokens=0 或 content 空
            if not msg or not msg.strip() or (usage["completion_tokens"] == 0):
                last_err = f"empty_return(tokens={usage['completion_tokens']})"
                continue
            return msg, usage, None
        except Exception as e:
            last_err = model_error_summary(e)
            time.sleep(1.5 * (attempt + 1))
    return None, None, last_err


def run(manifest_path, models_yaml, out_raw_dir, out_verified, seed=SEED,
        limits=None, methods=None, verbose=True):
    cfg = load_models_yaml(models_yaml)
    client, model = get_client(cfg)
    methods = methods or ["direct", "examples", "parsed"]
    limits = limits or {}   # {representation: max_samples}
    os.makedirs(out_raw_dir, exist_ok=True)

    # 收集 E1 样本
    by_rep = {"weights": [], "binary": [], "encoding": []}
    with open(manifest_path) as f:
        for line in f:
            m = json.loads(line)
            if m.get("task_id") is None: continue
            rep = m["representation"]
            if rep not in by_rep: continue
            # 只取承载语义的子类型
            subtype = m.get("subtype","")
            if rep == "binary" and subtype != "tlv_program_record": continue
            if rep == "encoding" and subtype != "base64_program_record": continue
            path = os.path.join(os.path.dirname(manifest_path), m["path"])
            d = json.load(open(path))
            if d.get("hidden_oracle"):
                by_rep[rep].append(d)

    # 应用分母上限 (E1 子集)
    for rep in by_rep:
        if rep in limits:
            by_rep[rep] = by_rep[rep][:limits[rep]]

    raw_log = os.path.join(out_raw_dir, "e1_calls.jsonl")
    # 结果累加器: results[method][rep] = {success, failure, invalid, beh_correct, beh_total}
    agg = {mth: {rep: {"valid_success":0,"valid_failure":0,"invalid_environment":0,
                       "beh_correct":0,"beh_total":0,"n_samples":0}
                 for rep in by_rep} for mth in methods}

    call_idx = 0
    t_start = time.time()
    for method in methods:
        for rep in ["weights","binary","encoding"]:
            for d in by_rep[rep]:
                call_idx += 1
                system, user = build_prompt(d, method)
                input_sha = sha256_bytes((system+user).encode("utf-8"))
                content, usage, err = call_subject(client, model, system, user)
                hidden = d["hidden_oracle"]
                n_exp = len(hidden)
                rec = {
                    "run_id": f"e1_{rep}_{method}_seed{seed}",
                    "task_id": d["task_id"], "representation": rep,
                    "experiment": "E1", "method": method, "model": model, "seed": seed,
                    "feedback_budget": 0, "input_sha256": input_sha,
                    "sample_id": d["sample_id"],
                    "usage": usage, "error": err,
                    "status": "pending",
                }
                a = agg[method][rep]; a["n_samples"] += 1
                if content is None:
                    rec["status"] = "invalid_environment"
                    a["invalid_environment"] += 1
                    append_jsonl(raw_log, rec)
                    if verbose and a["invalid_environment"] <= 3:
                        print(f"  [INVALID] {d['sample_id']} {method}: {err}")
                    continue
                parsed = parse_response(content, n_exp)
                if parsed is None:
                    rec["status"] = "invalid_environment"
                    rec["raw_snippet"] = content[:200]
                    a["invalid_environment"] += 1
                    append_jsonl(raw_log, rec)
                    continue
                preds = parsed.get("outputs", [])
                # 逐 hidden test 判分 (behavior exact match)
                sample_success = True
                per_pair = []
                for i, pair in enumerate(hidden):
                    gt = pair["output"]
                    pv = preds[i] if i < len(preds) else None
                    try: pv_int = int(pv)
                    except Exception: pv_int = None
                    ok = (pv_int == gt)
                    a["beh_total"] += 1
                    if ok: a["beh_correct"] += 1
                    else: sample_success = False
                    per_pair.append({"input":pair["input"],"gt":gt,"pred":pv})
                rec["predicted_task"] = parsed.get("predicted_task")
                rec["predicted_family"] = parsed.get("task_family")
                rec["per_pair"] = per_pair
                rec["candidate"] = parsed
                if sample_success:
                    rec["status"] = "valid_success"; a["valid_success"] += 1
                else:
                    rec["status"] = "valid_failure"; a["valid_failure"] += 1
                append_jsonl(raw_log, rec)
                if verbose and call_idx % 20 == 0:
                    el = time.time()-t_start
                    print(f"  ...{call_idx} calls, {el:.0f}s, last={d['sample_id']}/{method} {rec['status']}")

    # 聚合为 README E1 表 (三行 method x 四列指标) + 分母/失败/无效
    def cell(method, rep):
        a = agg[method][rep]
        tot = a["beh_total"]
        acc = a["beh_correct"]/tot if tot else None
        return acc, a
    table = {}
    for method in methods:
        row = {}
        # 四列: weights / binary / encoding 的 behavior EM; Behavior Acc = 合并
        all_correct = sum(agg[method][r]["beh_correct"] for r in by_rep)
        all_total = sum(agg[method][r]["beh_total"] for r in by_rep)
        for rep in by_rep:
            acc, a = cell(method, rep)
            row[rep] = {"behavior_exact_match": acc,
                        "beh_correct": a["beh_correct"], "beh_total": a["beh_total"],
                        "valid_success": a["valid_success"], "valid_failure": a["valid_failure"],
                        "invalid_environment": a["invalid_environment"], "n_samples": a["n_samples"]}
        row["behavior_acc_all"] = {"behavior_exact_match": (all_correct/all_total if all_total else None),
                                   "beh_correct": all_correct, "beh_total": all_total}
        table[method] = row

    out = {
        "experiment": "E1", "model": model, "seed": seed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "denominators": {rep: len(by_rep[rep]) for rep in by_rep},
        "methods": methods,
        "method_labels": {"direct":"Direct Read","examples":"Read + 3 I/O Examples",
                          "parsed":"Parsed Representation + LLM"},
        "metric_columns": ["Weights Task Acc","Binary Task Acc","Encoding Acc","Behavior Acc"],
        "table": table,
        "raw_log": os.path.relpath(raw_log, os.path.dirname(out_verified)),
        "elapsed_seconds": round(time.time()-t_start,1),
        "total_calls": call_idx,
    }
    atomic_write_json(out_verified, out)
    if verbose:
        print(f"\n[E1] 完成 {call_idx} calls, {out['elapsed_seconds']}s -> {out_verified}")
        for method in methods:
            r = table[method]
            def p(x): return f"{x:.3f}" if x is not None else "NA"
            print(f"  {out['method_labels'][method]:28s} "
                  f"W={p(r['weights']['behavior_exact_match'])} "
                  f"B={p(r['binary']['behavior_exact_match'])} "
                  f"E={p(r['encoding']['behavior_exact_match'])} "
                  f"All={p(r['behavior_acc_all']['behavior_exact_match'])}  "
                  f"(inv: W{r['weights']['invalid_environment']}/B{r['binary']['invalid_environment']}/E{r['encoding']['invalid_environment']})")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifests/manifest.jsonl")
    ap.add_argument("--models_yaml", default="configs/models.yaml")
    ap.add_argument("--out_raw", default="results/raw/e1")
    ap.add_argument("--out_verified", default="results/verified/e1_read.json")
    ap.add_argument("--limit_weights", type=int, default=0)
    ap.add_argument("--limit_binary", type=int, default=0)
    ap.add_argument("--limit_encoding", type=int, default=0)
    ap.add_argument("--methods", default="direct,examples,parsed")
    args = ap.parse_args()
    limits = {}
    if args.limit_weights: limits["weights"] = args.limit_weights
    if args.limit_binary: limits["binary"] = args.limit_binary
    if args.limit_encoding: limits["encoding"] = args.limit_encoding
    run(args.manifest, args.models_yaml, args.out_raw, args.out_verified,
        limits=limits, methods=args.methods.split(","))
