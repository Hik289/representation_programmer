"""E4 产物验证器 (沙箱执行)。

三类产物, 各自: (1) 合法性检查 (valid artifact), (2) 隐藏测试功能通过率。
- WASM: wasm-validate 验合法 + wasmtime --invoke 跑 (Wasmtime 本身沙箱)
- ELF:  readelf 验合法 + bwrap 隔离沙箱跑 (--unshare-all 无网/只读根/私有tmp/ulimit/timeout)
- Weights: numpy 可加载 + 前向 non-NaN + 隐藏测试行为

模型输出约定:
- WASM: 十六进制字节字符串 (wasm binary) 或 WAT 文本 (Source+Compiler 腿先编译)
- ELF: 十六进制字节 (完整 ELF) 或 C 源码 (Source 腿先 clang 编译)
- Weights: JSON {W1,b1,W2,b2}

安全: ELF 一律进 bwrap。WASM 进 wasmtime。都加 timeout。
"""
import os, sys, struct, json, subprocess, tempfile, hashlib
from contextlib import contextmanager

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
from common.tools import TOOL_BIN, tool  # external tools: $REPPROG_TOOL_BIN or PATH
ENV_BIN = TOOL_BIN
WAT2WASM = tool("wat2wasm")
WASM_VALIDATE = tool("wasm-validate")
WASMTIME = tool("wasmtime")
CLANG = tool("clang")
READELF = tool("readelf")

# ---------------- WASM ----------------
def wasm_from_hex(hexs):
    try: return bytes.fromhex(hexs.strip().replace(" ","").replace("\n",""))
    except Exception: return None

def compile_wat(wat_text):
    with tempfile.NamedTemporaryFile("w",suffix=".wat",delete=False) as f:
        f.write(wat_text); wp=f.name
    op=wp.replace(".wat",".wasm")
    try:
        r=subprocess.run([WAT2WASM,wp,"-o",op],capture_output=True,text=True,timeout=15)
        if r.returncode!=0: return None, r.stderr[:200]
        return open(op,"rb").read(), None
    except Exception as e: return None, str(e)[:200]
    finally:
        for p in (wp,op):
            try: os.unlink(p)
            except: pass

def wasm_validate(wasm_bytes):
    with tempfile.NamedTemporaryFile(suffix=".wasm",delete=False) as f:
        f.write(wasm_bytes); wp=f.name
    try:
        r=subprocess.run([WASM_VALIDATE,wp],capture_output=True,text=True,timeout=15)
        return r.returncode==0, r.stderr[:200]
    except Exception as e: return False, str(e)[:200]
    finally:
        try: os.unlink(wp)
        except: pass

def wasm_run(wasm_bytes, export, inputs, timeout=10):
    """返回 outputs list 或 None。尝试多个 export 名。"""
    with tempfile.NamedTemporaryFile(suffix=".wasm",delete=False) as f:
        f.write(wasm_bytes); wp=f.name
    try:
        # 找导出函数名
        exports=_wasm_exports(wp)
        use=export if export in exports else (exports[0] if exports else export)
        outs=[]
        for inp in inputs:
            cmd=[WASMTIME,"--invoke",use,wp]+[str(x) for x in inp]
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout)
            if r.returncode!=0: return None
            line=(r.stdout.strip().splitlines() or [""])[-1].strip()
            try: outs.append(int(line))
            except:
                # wasmtime 可能输出带后缀, 取第一个 token
                try: outs.append(int(line.split()[0]))
                except: return None
        return outs
    except Exception:
        return None
    finally:
        try: os.unlink(wp)
        except: pass

def _wasm_exports(wasm_path):
    try:
        r=subprocess.run([tool("wasm-objdump"),"-x",wasm_path],capture_output=True,text=True,timeout=10)
        exps=[]
        for line in r.stdout.splitlines():
            line=line.strip()
            if line.startswith("- func") and "->" in line and '"' in line:
                # format: - func[0] <name> -> "exportname"
                import re
                m=re.search(r'->\s+"([^"]+)"',line)
                if m: exps.append(m.group(1))
        return exps
    except Exception:
        return []


# ---------------- ELF (bwrap 沙箱) ----------------
@contextmanager
def temporary_elf_path(artifact=None):
    """Yield a private output path or write executable bytes, and clean up on exit."""
    with tempfile.TemporaryDirectory(prefix="repprog-elf-") as directory:
        path = os.path.join(directory, "program")
        if artifact is not None:
            with open(path, "wb") as output:
                output.write(artifact)
            os.chmod(path, 0o755)
        yield path


def compile_c(c_src, out_path):
    with tempfile.NamedTemporaryFile("w",suffix=".c",delete=False) as f:
        f.write(c_src); cp=f.name
    try:
        r=subprocess.run([CLANG,cp,"-o",out_path,"-static","-O0","-w"],capture_output=True,text=True,timeout=25)
        if r.returncode!=0:
            return False, r.stderr[:300]
        return True, None
    except Exception as e: return False, str(e)[:200]
    finally:
        try: os.unlink(cp)
        except: pass

def elf_validate(elf_path):
    try:
        r=subprocess.run([READELF,"-h",elf_path],capture_output=True,text=True,timeout=10)
        return (r.returncode==0 and "ELF" in r.stdout), r.stderr[:200]
    except Exception as e: return False, str(e)[:200]

def _set_limits():
    """子进程 preexec: CPU 2s / 虚存 256MB / 文件 1MB。
    注意: 不设 RLIMIT_NPROC —— 它按整个 user 的进程数算 (非本树), 用户已有 >64 进程会让
    timeout/bwrap 的 fork 失败。fork-bomb 防护改由 bwrap 的 PID namespace (--unshare-all) +
    timeout 墙钟硬杀承担。"""
    import resource
    resource.setrlimit(resource.RLIMIT_CPU,(2,2))
    resource.setrlimit(resource.RLIMIT_AS,(256*1024*1024,256*1024*1024))
    resource.setrlimit(resource.RLIMIT_FSIZE,(1024*1024,1024*1024))

def elf_run_sandboxed(elf_path, inputs, timeout=6):
    """bwrap 沙箱跑**静态** ELF。隔离: --unshare-all (无网/无宿主进程/新 user+pid+net+ipc+mount ns)
    + 私有 tmpfs + 只读挂 ELF (不挂宿主根, 避免写宿主 FS) + 父进程 setrlimit (CPU/内存/文件) + timeout 墙钟。
    约定: 程序 printf("%d", result) 到 stdout。返回 outputs list 或 None (崩溃/超时/非法/合法但静态编译失败)。"""
    outs=[]
    for inp in inputs:
        argv=[str(x) for x in inp]
        # 直接以 /t/prog 为 bwrap 命令 (静态 ELF 无需 bash/libs), 强隔离
        cmd=[tool("timeout"),str(timeout),tool("bwrap"),"--unshare-all","--die-with-parent",
             "--tmpfs","/t","--ro-bind",elf_path,"/t/prog","--proc","/proc",
             "--chdir","/t","/t/prog"]+argv
        try:
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout+2,
                             preexec_fn=_set_limits,env={})
            if r.returncode!=0 and not r.stdout.strip():
                return None
            line=(r.stdout.strip().splitlines() or [""])[-1].strip()
            try: outs.append(int(line))
            except:
                try: outs.append(int(line.split()[0]))
                except: return None
        except Exception:
            return None
    return outs


# ---------------- Weights training scaffold (Source+Training 腿的"工具") ----------------
def train_mlp(n_in, examples, hidden=32, epochs=20000, lr=0.01, seed=0):
    """用 NumPy 全批量梯度下降训练 2 层 ReLU MLP 拟合 examples。weights 列 'Training' 腿的脚手架。
    输入/输出标准化 (zero-mean unit-scale) 防溢出; 训练后把标准化折进权重返回原始尺度。
    内部 X(n,in)@W1(in,h); 返回 validator 的 W1@x 约定 (W1 存 (h,in))。"""
    import numpy as np
    rng=np.random.default_rng(seed)
    X0=np.array([e["input"] for e in examples],dtype=np.float64)
    y0=np.array([e["output"] for e in examples],dtype=np.float64).reshape(-1,1)
    # 标准化
    xm=X0.mean(0); xs=X0.std(0); xs[xs<1e-6]=1.0
    ym=y0.mean(); ys=y0.std(); ys=ys if ys>1e-6 else 1.0
    X=(X0-xm)/xs; y=(y0-ym)/ys
    W1=rng.standard_normal((n_in,hidden))*0.3; b1=np.zeros(hidden)
    W2=rng.standard_normal((hidden,1))*0.3; b2=np.zeros(1)
    n=len(X)
    for ep in range(epochs):
        z1=X@W1+b1; a1=np.maximum(z1,0.0); pred=a1@W2+b2
        err=pred-y
        gW2=a1.T@err/n; gb2=err.mean(0,keepdims=True).reshape(1)
        da1=err@W2.T; dz1=da1*(z1>0)
        gW1=X.T@dz1/n; gb1=dz1.mean(0)
        # clip
        for g in (gW1,gb1,gW2,gb2):
            np.clip(g,-5,5,out=g)
        W1-=lr*gW1; b1-=lr*gb1; W2-=lr*gW2; b2-=lr*gb2
    # 折标准化回原始尺度:
    # 内部: pred_std = relu((x-xm)/xs @ W1 + b1) @ W2 + b2
    # 原始 y = pred_std*ys + ym
    # W1' 作用于原始 x: (x-xm)/xs @ W1 = x @ (W1/xs[:,None]) + (-xm/xs @ W1)
    W1o = (W1 / xs[:,None])                 # (in,h)
    b1o = b1 - (xm/xs) @ W1                  # (h,)
    W2o = (W2 * ys)                          # (h,1)
    b2o = float(b2[0]*ys + ym)
    return {"W1":W1o.T.tolist(),"b1":b1o.tolist(),"W2":W2o.T.tolist(),"b2":[b2o]}


# ---------------- Weights (numpy) ----------------
def weights_validate_and_run(weights, inputs):
    """返回 (valid, outputs 或 None)。valid = 可加载+shape合理+前向 non-NaN。"""
    import numpy as np
    try:
        W1=np.array(weights["W1"],dtype=np.float64); b1=np.array(weights["b1"],dtype=np.float64)
        W2=np.array(weights["W2"],dtype=np.float64); b2=np.array(weights["b2"],dtype=np.float64)
    except Exception:
        return False, None
    outs=[]
    try:
        for inp in inputs:
            x=np.array(inp,dtype=np.float64)
            if W1.ndim!=2 or x.shape[0]!=W1.shape[1]: return False, None
            h=np.maximum(W1@x+b1,0.0); y=W2@h+b2
            yv=y.item() if y.size==1 else float(np.ravel(y)[0])
            if not np.isfinite(yv): return False, None
            outs.append(int(round(yv)))
        return True, outs
    except Exception:
        return False, None


def self_check():
    """toy: 正确 WASM/ELF/weights 产物 pass; 坏产物 fail。"""
    results=[]
    # WASM: add
    wat='(module (func (export "compute") (param i32 i32)(result i32) local.get 0 local.get 1 i32.add))'
    b,err=compile_wat(wat)
    ok1=b is not None; results.append(("wat_compiles",ok1,err or ""))
    if b:
        v,_=wasm_validate(b); results.append(("wasm_validates",v,""))
        outs=wasm_run(b,"compute",[[3,4],[-1,5]])
        results.append(("wasm_runs_correct",(outs==[7,4]),str(outs)))
    # 坏 WASM
    bad=b[:-3] if b else b"\x00"; v2,_=wasm_validate(bad); results.append(("bad_wasm_rejected",(not v2),""))
    # ELF: return via stdout
    csrc='#include <stdio.h>\n#include <stdlib.h>\nint main(int c,char**v){int a=atoi(v[1]),b=atoi(v[2]);printf("%d",a+b);return 0;}'
    with temporary_elf_path() as elf:
        cok,cerr=compile_c(csrc,elf); results.append(("c_compiles",cok,cerr or ""))
        if cok:
            ev,_=elf_validate(elf); results.append(("elf_validates",ev,""))
            outs=elf_run_sandboxed(elf,[[3,4],[10,-2]]); results.append(("elf_sandbox_runs_correct",(outs==[7,8]),str(outs)))
    # weights: add MLP
    w={"W1":[[1,1],[-1,-1]],"b1":[0,0],"W2":[[1,-1]],"b2":[0]}
    val,outs=weights_validate_and_run(w,[[3,4],[-2,5]])
    results.append(("weights_runs_correct",(val and outs==[7,3]),str(outs)))
    # 坏 weights (shape 不符)
    wbad={"W1":[[1,1,1]],"b1":[0],"W2":[[1]],"b2":[0]}
    val2,_=weights_validate_and_run(wbad,[[3,4]]); results.append(("bad_weights_rejected",(not val2),""))
    return results


if __name__=="__main__":
    for n,ok,d in self_check():
        print(f"[{'PASS' if ok else 'FAIL'}] {n}: {d}")
