"""统一任务语义库 — representation_programmer (README §2.2)

24 个可执行微任务, 作为跨表示 (weights / binary / encoding / wasm / elf) 的共同语义来源。
每个任务: 自然语言说明 + I/O 约定 + 公开示例 + 隐藏测试输入 + 参考实现(oracle)。

设计约束:
- 所有任务输入输出为整数或整数数组 (便于跨表示承载: 权重 MLP / TLV 记录 / WASM i32)。
- 参考实现是唯一真值源 (reference oracle)。公开示例/隐藏测试的参考输出由 oracle 计算, 不手写。
- 固定 seed=20261123 生成输入域, 保证可复现。

task spec 字段:
  task_id, family, arity (输入个数), input_domain (采样器), description,
  io_convention, public_examples, hidden_tests, fn (reference oracle)
"""
import random

SEED = 20261123

# ---------------- 参考实现 (reference oracles) ----------------
# 全部为纯函数, 输入 tuple[int,...] 或 list[int], 输出 int 或 list[int]。

def _constant(xs):      return 7
def _identity(xs):      return xs[0]
def _add(xs):           return xs[0] + xs[1]
def _subtract(xs):      return xs[0] - xs[1]
def _negate(xs):        return -xs[0]
def _abs_val(xs):       return abs(xs[0])
def _max2(xs):          return max(xs[0], xs[1])
def _min2(xs):          return min(xs[0], xs[1])
def _parity(xs):        return xs[0] % 2
def _is_even(xs):       return 1 if xs[0] % 2 == 0 else 0
def _threshold(xs):     return 1 if xs[0] >= 0 else 0      # sign>=0 -> 1
def _clamp(xs):         return max(0, min(10, xs[0]))      # clamp to [0,10]
def _double(xs):        return 2 * xs[0]
def _increment(xs):     return xs[0] + 1
def _square(xs):        return xs[0] * xs[0]
def _sign(xs):          return (xs[0] > 0) - (xs[0] < 0)   # -1/0/1
def _piecewise(xs):     # x<0 -> 0 ; 0<=x<5 -> x ; x>=5 -> 5
    x = xs[0]
    return 0 if x < 0 else (x if x < 5 else 5)
def _mul(xs):           return xs[0] * xs[1]
def _equal(xs):         return 1 if xs[0] == xs[1] else 0
def _greater(xs):       return 1 if xs[0] > xs[1] else 0
# 数组任务 (输入单个 list)
def _sum_array(xs):        return sum(xs[0])
def _count_positive(xs):   return sum(1 for v in xs[0] if v > 0)
def _max_array(xs):        return max(xs[0])
def _finite_state(xs):     # FSM: state ^= bit, 返回最终 state (输入 0/1 序列)
    s = 0
    for b in xs[0]:
        s ^= (b & 1)
    return s


# ---------------- 输入采样器 ----------------
def _scalar_domain(rng, lo=-9, hi=9):
    return (rng.randint(lo, hi),)

def _pair_domain(rng, lo=-9, hi=9):
    return (rng.randint(lo, hi), rng.randint(lo, hi))

def _small_pair_domain(rng):  # 用于 mul/square, 控制输出范围
    return (rng.randint(-6, 6), rng.randint(-6, 6))

def _array_domain(rng, n_lo=3, n_hi=6, lo=-5, hi=5):
    n = rng.randint(n_lo, n_hi)
    return ([rng.randint(lo, hi) for _ in range(n)],)

def _bit_array_domain(rng, n_lo=4, n_hi=8):
    n = rng.randint(n_lo, n_hi)
    return ([rng.randint(0, 1) for _ in range(n)],)


# ---------------- 任务注册表 ----------------
# (task_id, family, arity, sampler, description, io_convention, fn)
_TASK_DEFS = [
    ("constant",        "nullary", 1, _scalar_domain,      "总是输出常数 7, 与输入无关。",                          "in: 1 int; out: int", _constant),
    ("identity",        "unary",   1, _scalar_domain,      "输出等于输入。",                                        "in: 1 int; out: int", _identity),
    ("increment",       "unary",   1, _scalar_domain,      "输出 = 输入 + 1。",                                     "in: 1 int; out: int", _increment),
    ("negate",          "unary",   1, _scalar_domain,      "输出 = -输入。",                                        "in: 1 int; out: int", _negate),
    ("abs_val",         "unary",   1, _scalar_domain,      "输出 = |输入|。",                                       "in: 1 int; out: int", _abs_val),
    ("double",          "unary",   1, _scalar_domain,      "输出 = 2 * 输入。",                                     "in: 1 int; out: int", _double),
    ("square",          "unary",   1, lambda r:_scalar_domain(r,-6,6), "输出 = 输入的平方。",                       "in: 1 int; out: int", _square),
    ("parity",          "unary",   1, _scalar_domain,      "输出 = 输入 mod 2 (奇偶, 结果 0/1, 负数按 Python mod)。","in: 1 int; out: int(0/1)", _parity),
    ("is_even",         "unary",   1, _scalar_domain,      "输入为偶数输出 1, 否则 0。",                            "in: 1 int; out: int(0/1)", _is_even),
    ("threshold",       "unary",   1, _scalar_domain,      "输入 >= 0 输出 1, 否则 0。",                            "in: 1 int; out: int(0/1)", _threshold),
    ("sign",            "unary",   1, _scalar_domain,      "符号函数: 正->1, 零->0, 负->-1。",                      "in: 1 int; out: int(-1/0/1)", _sign),
    ("clamp",           "unary",   1, lambda r:_scalar_domain(r,-5,15), "把输入夹到区间 [0,10]。",                  "in: 1 int; out: int", _clamp),
    ("piecewise",       "unary",   1, lambda r:_scalar_domain(r,-5,12), "x<0->0; 0<=x<5->x; x>=5->5。",            "in: 1 int; out: int", _piecewise),
    ("add",             "binary",  2, _pair_domain,        "输出 = 两输入之和。",                                   "in: 2 int; out: int", _add),
    ("subtract",        "binary",  2, _pair_domain,        "输出 = 第一输入 - 第二输入。",                          "in: 2 int; out: int", _subtract),
    ("mul",             "binary",  2, _small_pair_domain,  "输出 = 两输入之积。",                                   "in: 2 int; out: int", _mul),
    ("max2",            "binary",  2, _pair_domain,        "输出 = 两输入较大者。",                                 "in: 2 int; out: int", _max2),
    ("min2",            "binary",  2, _pair_domain,        "输出 = 两输入较小者。",                                 "in: 2 int; out: int", _min2),
    ("equal",           "binary",  2, lambda r:_pair_domain(r,-4,4), "两输入相等输出 1, 否则 0。",                 "in: 2 int; out: int(0/1)", _equal),
    ("greater",         "binary",  2, _pair_domain,        "第一输入 > 第二输入输出 1, 否则 0。",                   "in: 2 int; out: int(0/1)", _greater),
    ("sum_array",       "array",   1, _array_domain,       "输出 = 数组所有元素之和。",                             "in: int[]; out: int", _sum_array),
    ("count_positive",  "array",   1, _array_domain,       "输出 = 数组中严格正数的个数。",                         "in: int[]; out: int", _count_positive),
    ("max_array",       "array",   1, _array_domain,       "输出 = 数组最大值。",                                   "in: int[]; out: int", _max_array),
    ("finite_state",    "array",   1, _bit_array_domain,   "FSM: state 初始 0, 依次对每个 bit 做 XOR, 输出最终 state。", "in: bit[]; out: int(0/1)", _finite_state),
]


def build_task_library(seed=SEED, n_public=3, n_hidden=8):
    """构建完整任务库。返回 dict[task_id -> spec]。

    每个任务的 public_examples / hidden_tests 用独立 rng 流确定性生成,
    参考输出由 oracle 计算。train/dev/test 划分: 按 hidden test 索引分配,
    避免同一程序的不同编码版本跨集合泄漏 (README §2.3 步骤1)。
    """
    lib = {}
    for idx, (tid, fam, arity, sampler, desc, io_conv, fn) in enumerate(_TASK_DEFS):
        # 每个任务独立 rng, 以 (seed, task_index) 为种子 -> 可复现且任务间不相关
        rng = random.Random(seed * 1000 + idx)
        # 去重采样 public + hidden
        seen = set()
        examples = []
        total = n_public + n_hidden
        guard = 0
        while len(examples) < total and guard < total * 50:
            guard += 1
            inp = sampler(rng)
            key = repr(inp)
            if key in seen:
                continue
            seen.add(key)
            out = fn(inp)
            examples.append({"input": list(inp[0]) if fam == "array" else list(inp),
                             "output": out})
        public = examples[:n_public]
        hidden = examples[n_public:n_public + n_hidden]
        lib[tid] = {
            "task_id": tid,
            "family": fam,
            "arity": arity,
            "description": desc,
            "io_convention": io_conv,
            "public_examples": public,
            "hidden_tests": hidden,
            "split": "dev" if idx % 5 == 0 else ("test" if idx % 5 == 1 else "train"),
            "seed": seed,
        }
    return lib


# oracle 查表 (用于 validator 独立重算, 不依赖 lib 缓存)
ORACLES = {tid: fn for (tid, _f, _a, _s, _d, _io, fn) in _TASK_DEFS}


def run_oracle(task_id, inp, family):
    """独立重算参考输出。inp: list。array 任务 inp 是元素列表。"""
    fn = ORACLES[task_id]
    if family == "array":
        return fn([inp])
    return fn(tuple(inp))


if __name__ == "__main__":
    lib = build_task_library()
    print(f"任务总数: {len(lib)}")
    for tid, spec in lib.items():
        print(f"  {tid:16s} fam={spec['family']:8s} split={spec['split']:5s} "
              f"pub={len(spec['public_examples'])} hid={len(spec['hidden_tests'])} "
              f"ex0={spec['public_examples'][0]}")
