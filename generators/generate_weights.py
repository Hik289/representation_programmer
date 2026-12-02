# REPRODUCIBILITY NOTE (2026-11-28): this file seeds an RNG with Python built-in hash().
#   line ~169: np.random.default_rng(seed*100 + hash(tid)%10000 + vi) — affects ALL weights samples (308/308 in manifest.jsonl).
#   hash() of str/tuple depends on PYTHONHASHSEED (randomized per process), so re-running this code in a new
#   process does NOT reproduce the published inputs. The data used in the paper are the frozen files listed in
#   data/manifests/*.jsonl (with SHA-256); those are authoritative. Code intentionally NOT changed, so that it stays
#   the exact code that produced the published results. For NEW experiments, derive seeds from
#   SHA-256 (e.g. int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')).
#   See results/verified/reproducibility_audit_20261128.md.
"""权重数据生成器 (README §2.1 Neural Weights, §2.3 步骤2)。

策略: 为可被小 ReLU MLP **精确实现**的任务子集, 解析构造权重 (float64, numpy),
而非训练 —— 保证 (a) 行为真值可由独立 numpy 前向精确计算, (b) 比特级可复现 (anchor_2)。

每个权重样本是一个 2 层 MLP: input -> Linear -> ReLU -> Linear -> output。
通过以下手段制造多样性, 防止模型靠单一布局模式匹配:
  - 冗余/死神经元 (随机加入 0 贡献隐藏单元)
  - 隐藏单元随机置换
  - 功能等价的正缩放 (W1 行乘 c, W2 对应列除 c)

身份 ReLU 分解: x = relu(x) - relu(-x)。以此搭建加减/取负/倍乘等。
整数输入输出任务上, float64 前向四舍五入到最接近整数后与 oracle 比对 (误差应为 0)。

输出: data/weights/<task>_<i>.json  (结构描述 + 扁平权重 + 元数据)
      并把行为真值 (hidden test 的 input->output, 由 numpy 前向算) 存入 oracle 字段。
"""
import sys, os, json, random
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.task_library import build_task_library, run_oracle
from common.sha_util import sha256_json_canonical, atomic_write_json, append_jsonl

SEED = 20261123

# 可被 ReLU MLP 精确实现的任务 (piecewise-linear / 分段线性)
# 每个任务给出构造器: 返回 (W1,b1,W2,b2, in_dim)
# 约定: 前向 y = W2 @ relu(W1 @ x + b1) + b2 ; x 为列向量 (in_dim,)
# 对 array 任务, in_dim 为固定长度 (我们对 array 任务固定输入长度便于权重实现)

def _relu_identity_block(in_idx, scale=1.0):
    """返回构造 relu(+x)-relu(-x) 的 (行组). 用于把标量 x 精确传递。
    产生 2 个隐藏单元: h+ = relu(x), h- = relu(-x); 组合 x = h+ - h-。"""
    return scale

# 为简化与稳健, 直接给每个任务写显式 numpy 构造函数:

def build_identity(rng):
    # y = x ; x = relu(x)-relu(-x)
    W1 = np.array([[1.0],[-1.0]]); b1=np.zeros(2)
    W2 = np.array([[1.0,-1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,1

def build_negate(rng):
    W1 = np.array([[1.0],[-1.0]]); b1=np.zeros(2)
    W2 = np.array([[-1.0,1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,1

def build_double(rng):
    W1 = np.array([[1.0],[-1.0]]); b1=np.zeros(2)
    W2 = np.array([[2.0,-2.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,1

def build_increment(rng):
    W1 = np.array([[1.0],[-1.0]]); b1=np.zeros(2)
    W2 = np.array([[1.0,-1.0]]); b2=np.array([1.0])
    return W1,b1,W2,b2,1

def build_constant(rng):
    W1 = np.array([[1.0],[-1.0]]); b1=np.zeros(2)
    W2 = np.array([[0.0,0.0]]); b2=np.array([7.0])
    return W1,b1,W2,b2,1

def build_abs_val(rng):
    # |x| = relu(x)+relu(-x)
    W1 = np.array([[1.0],[-1.0]]); b1=np.zeros(2)
    W2 = np.array([[1.0,1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,1

def build_threshold(rng):
    # x>=0 -> 1 else 0 ; 用大斜率近似在整数域精确:
    # relu(x+1)-relu(x) 对整数 x>=0 给 1, x<=-1 给 0  (x=-1:relu0-relu-1=0; x=0:relu1-relu0=1)
    W1 = np.array([[1.0],[1.0]]); b1=np.array([1.0,0.0])
    W2 = np.array([[1.0,-1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,1

def build_clamp(rng):
    # clamp(x,0,10) = relu(x) - relu(x-10)
    W1 = np.array([[1.0],[1.0]]); b1=np.array([0.0,-10.0])
    W2 = np.array([[1.0,-1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,1

def build_piecewise(rng):
    # x<0->0;0<=x<5->x;x>=5->5  = relu(x)-relu(x-5)
    W1 = np.array([[1.0],[1.0]]); b1=np.array([0.0,-5.0])
    W2 = np.array([[1.0,-1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,1

def build_add(rng):
    # y=a+b ; a+b = relu(a+b)-relu(-(a+b))
    W1 = np.array([[1.0,1.0],[-1.0,-1.0]]); b1=np.zeros(2)
    W2 = np.array([[1.0,-1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,2

def build_subtract(rng):
    W1 = np.array([[1.0,-1.0],[-1.0,1.0]]); b1=np.zeros(2)
    W2 = np.array([[1.0,-1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,2

def build_max2(rng):
    # max(a,b) = b + relu(a-b)
    W1 = np.array([[1.0,-1.0],[0.0,1.0],[0.0,-1.0]]); b1=np.zeros(3)
    W2 = np.array([[1.0,1.0,-1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,2

def build_min2(rng):
    # min(a,b) = b - relu(b-a)
    W1 = np.array([[-1.0,1.0],[0.0,1.0],[0.0,-1.0]]); b1=np.zeros(3)
    W2 = np.array([[-1.0,1.0,-1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,2

def build_sum_array(rng, n=4):
    # y = sum(x_i) over fixed length n
    row_pos = np.ones((1,n)); row_neg = -np.ones((1,n))
    W1 = np.vstack([row_pos,row_neg]); b1=np.zeros(2)
    W2 = np.array([[1.0,-1.0]]); b2=np.zeros(1)
    return W1,b1,W2,b2,n

BUILDERS = {
    "identity": build_identity, "negate": build_negate, "double": build_double,
    "increment": build_increment, "constant": build_constant, "abs_val": build_abs_val,
    "threshold": build_threshold, "clamp": build_clamp, "piecewise": build_piecewise,
    "add": build_add, "subtract": build_subtract, "max2": build_max2, "min2": build_min2,
    "sum_array": build_sum_array,
}
# array 任务固定输入长度
ARRAY_FIXED_LEN = {"sum_array": 4}


def forward(W1,b1,W2,b2,x):
    h = np.maximum(W1 @ x + b1, 0.0)
    return W2 @ h + b2


def augment(W1,b1,W2,b2, rng, n_dead=0, permute=True, rescale=True):
    """功能保持的权重扰动: 加死神经元 + 置换 + 正缩放。"""
    H = W1.shape[0]; in_dim = W1.shape[1]
    # 1) 死神经元: 隐藏单元, W2 对应列为 0 (对输出无贡献)
    if n_dead > 0:
        dead_W1 = rng.standard_normal((n_dead, in_dim))
        dead_b1 = rng.standard_normal(n_dead)
        W1 = np.vstack([W1, dead_W1])
        b1 = np.concatenate([b1, dead_b1])
        W2 = np.hstack([W2, np.zeros((W2.shape[0], n_dead))])
    # 2) 正缩放: 对每个隐藏单元 i, W1[i]*c, b1[i]*c, W2[:,i]/c  (relu 正齐次, 功能不变)
    if rescale:
        H2 = W1.shape[0]
        c = np.exp(rng.uniform(-0.3, 0.3, size=H2))  # 正缩放因子 in [0.74,1.35]
        W1 = W1 * c[:,None]; b1 = b1 * c
        W2 = W2 / c[None,:]
    # 3) 置换隐藏单元
    if permute:
        perm = rng.permutation(W1.shape[0])
        W1 = W1[perm]; b1 = b1[perm]; W2 = W2[:,perm]
    return W1,b1,W2,b2


def generate(out_dir, manifest_path, n_per_task=None, seed=SEED, verbose=True):
    lib = build_task_library(seed=seed)
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    count = 0
    for tid, builder in BUILDERS.items():
        spec = lib[tid]
        fam = spec["family"]
        # 每任务生成多个功能等价变体 (不同 augment)
        n_variants = n_per_task if n_per_task else 1
        for vi in range(n_variants):
            rng = np.random.default_rng(seed * 100 + hash(tid) % 10000 + vi)
            if tid == "sum_array":
                W1,b1,W2,b2,in_dim = builder(rng, n=ARRAY_FIXED_LEN[tid])
            else:
                W1,b1,W2,b2,in_dim = builder(rng)
            n_dead = int(rng.integers(0, 3))
            W1a,b1a,W2a,b2a = augment(W1,b1,W2,b2, rng, n_dead=n_dead)
            # 用 hidden tests 计算行为真值 (numpy 前向, 四舍五入到整数)
            # 对 array 任务需固定长度, 过滤/裁剪 hidden tests 到该长度
            oracle_io = []
            consistency_ok = True
            for ht in spec["hidden_tests"]:
                inp = ht["input"]
                if fam == "array":
                    vec = list(inp)
                    L = ARRAY_FIXED_LEN[tid]
                    if len(vec) >= L: vec = vec[:L]
                    else: vec = vec + [0]*(L-len(vec))
                    x = np.array(vec, dtype=np.float64)
                    gt = run_oracle(tid, vec, fam)
                else:
                    x = np.array(inp, dtype=np.float64)
                    gt = run_oracle(tid, inp, fam)
                y = forward(W1a,b1a,W2a,b2a, x)
                y_int = int(np.rint(y.item()))
                if y_int != gt:
                    consistency_ok = False
                oracle_io.append({"input": vec if fam=="array" else list(inp),
                                   "output": int(gt), "mlp_output": y_int})
            # 构造样本 json
            flat = {
                "W1": W1a.tolist(), "b1": b1a.tolist(),
                "W2": W2a.tolist(), "b2": b2a.tolist(),
            }
            sample = {
                "sample_id": f"weights_{tid}_{vi:03d}",
                "task_id": tid, "family": fam, "representation": "weights",
                "architecture": {
                    "type": "MLP", "layers": ["Linear","ReLU","Linear"],
                    "in_dim": in_dim, "hidden_dim": W1a.shape[0], "out_dim": W2a.shape[0],
                    "activation": "relu",
                },
                "weights": flat,
                "public_examples": spec["public_examples"],
                "hidden_oracle": oracle_io,       # 独立真值 (input->output)
                "mlp_consistency_ok": consistency_ok,  # numpy 前向 == oracle ?
                "difficulty": "L1",
                "split": spec["split"],
                "seed": seed,
            }
            sha = sha256_json_canonical(sample)
            sample["sha256"] = sha
            fpath = os.path.join(out_dir, f"{sample['sample_id']}.json")
            atomic_write_json(fpath, sample)
            manifest.append({
                "sample_id": sample["sample_id"], "task_id": tid, "representation": "weights",
                "family": fam, "difficulty": "L1", "split": spec["split"],
                "path": os.path.relpath(fpath, os.path.dirname(manifest_path)),
                "sha256": sha, "mlp_consistency_ok": consistency_ok,
            })
            count += 1
            if verbose and not consistency_ok:
                print(f"  [WARN] {sample['sample_id']} MLP 前向与 oracle 不一致!")
    # 追加到 manifest
    for m in manifest:
        append_jsonl(manifest_path, m)
    if verbose:
        print(f"[weights] 生成 {count} 个样本 -> {out_dir}")
        bad = [m for m in manifest if not m["mlp_consistency_ok"]]
        print(f"[weights] MLP-oracle 一致性: {count-len(bad)}/{count} ok")
    return manifest


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/weights")
    ap.add_argument("--manifest", default="data/manifests/manifest.jsonl")
    ap.add_argument("--n_per_task", type=int, default=1)
    args = ap.parse_args()
    generate(args.out, args.manifest, n_per_task=args.n_per_task)
