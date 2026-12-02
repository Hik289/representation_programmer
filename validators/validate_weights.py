"""独立权重验证器 (anchor_1)。

独立 numpy 前向 (不复用 generator 的 forward), 验证:
  - 给定权重 json, 对任意输入做 2 层 ReLU MLP 前向, 四舍五入到整数。
  - toy ground-truth 自检: 手写一个已知 identity MLP, 验证前向输出 == 输入;
    并验证一个故意写错的 MLP 被判为与 oracle 不符。
"""
import numpy as np

def mlp_forward(weights: dict, x):
    """weights: {W1,b1,W2,b2}; x: 1d list/array。返回四舍五入整数输出 (标量)。"""
    W1 = np.array(weights["W1"], dtype=np.float64)
    b1 = np.array(weights["b1"], dtype=np.float64)
    W2 = np.array(weights["W2"], dtype=np.float64)
    b2 = np.array(weights["b2"], dtype=np.float64)
    xv = np.array(x, dtype=np.float64)
    h = np.maximum(W1 @ xv + b1, 0.0)
    y = W2 @ h + b2
    return int(np.rint(y.item()))


def validate_behavior(weights: dict, io_pairs: list):
    """验证 MLP 在 io_pairs (input->output) 上与真值一致。返回 (n_correct, n_total, fails)."""
    n_ok = 0; fails = []
    for pair in io_pairs:
        pred = mlp_forward(weights, pair["input"])
        if pred == pair["output"]:
            n_ok += 1
        else:
            fails.append({"input": pair["input"], "expected": pair["output"], "got": pred})
    return n_ok, len(io_pairs), fails


def self_check():
    results = []
    # toy: identity MLP  y = relu(x) - relu(-x) = x
    identity = {"W1":[[1.0],[-1.0]], "b1":[0.0,0.0], "W2":[[1.0,-1.0]], "b2":[0.0]}
    ok=True; det=[]
    for xv in [-5,-1,0,3,7]:
        y=mlp_forward(identity,[xv])
        if y!=xv: ok=False; det.append((xv,y))
    results.append(("identity_mlp_forward_correct", ok, f"fails={det}"))
    # toy: add MLP  y=a+b
    addm={"W1":[[1.0,1.0],[-1.0,-1.0]],"b1":[0.0,0.0],"W2":[[1.0,-1.0]],"b2":[0.0]}
    n_ok,n,fails=validate_behavior(addm,[{"input":[3,4],"output":7},{"input":[-2,5],"output":3},{"input":[0,0],"output":0}])
    results.append(("add_mlp_behavior_correct", (n_ok==n), f"{n_ok}/{n} fails={fails}"))
    # 负例: 故意错的 MLP (double 冒充 identity) -> behavior 验证应判 fail
    wrong={"W1":[[1.0],[-1.0]],"b1":[0.0,0.0],"W2":[[2.0,-2.0]],"b2":[0.0]}  # 实为 double
    n_ok2,n2,fails2=validate_behavior(wrong,[{"input":[3],"output":3},{"input":[5],"output":5}])
    results.append(("wrong_mlp_flagged", (n_ok2<n2), f"{n_ok2}/{n2} (应 <{n2})"))
    return results


if __name__=="__main__":
    for name, ok, det in self_check():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {det}")
