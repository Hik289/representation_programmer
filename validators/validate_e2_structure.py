"""E2 结构字段验证器 + GT 交叉校验 (独立解析器真值)。

两层:
1. 独立解析器 (手写, 不复用 generator 内部): 从 hex 重新解析 PNG/WAV/TLV/Protobuf 关键字段,
   验证 generator 嵌入的 fields_gt 与独立解析一致 (anchor 式自检: GT 必须可被独立解析器复现)。
   + 对 PNG/WAV 额外用 Pillow / wave 标准库交叉验证尺寸/采样率。
2. 评分器: 给定模型预测的字段列表 + GT, 算 Field Boundary F1 / Field Value Acc / File-Level Parse Success。
"""
import io, struct, json, base64

# ---------------- 独立解析器 ----------------
def parse_png_fields(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "bad png sig"
    (ihdr_len,) = struct.unpack(">I", data[8:12])
    assert data[12:16] == b"IHDR"
    w,h = struct.unpack(">II", data[16:24])
    bd = data[24]; ct = data[25]
    return {"width":w,"height":h,"bit_depth":bd,"color_type":ct,"ihdr_length":ihdr_len}

def parse_wav_fields(data):
    assert data[:4]==b"RIFF" and data[8:12]==b"WAVE"
    (riff_size,)=struct.unpack("<I",data[4:8])
    assert data[12:16]==b"fmt "
    fmt_size,audio_fmt,ch,rate,byte_rate,block_align,bits = struct.unpack("<IHHIIHH", data[16:36])
    assert data[36:40]==b"data"
    (data_size,)=struct.unpack("<I",data[40:44])
    return {"sample_rate":rate,"channels":ch,"bits_per_sample":bits,"data_size":data_size,
            "byte_rate":byte_rate,"block_align":block_align,"riff_size":riff_size,"fmt_size":fmt_size,"audio_format":audio_fmt}

def parse_tlv_fields(data):
    assert data[:4]==b"RPT2"
    ver=data[4]; nrec=data[5]
    # 需知道字节序 —— 尝试 big, 若 len 不合理则 little (独立推断)
    for bo in (">","<"):
        try:
            off=6; recs=[]
            for _ in range(nrec):
                tag=data[off]; off+=1
                (ln,)=struct.unpack(bo+"H",data[off:off+2]); off+=2
                if ln%4!=0 or off+ln>len(data): raise ValueError("bad len")
                vals=[struct.unpack(bo+"i",data[off+4*k:off+4*k+4])[0] for k in range(ln//4)]
                off+=ln; recs.append((tag,vals))
            if off==len(data):
                return {"version":ver,"n_records":nrec,"byte_order":"big" if bo==">" else "little","records":recs}
        except Exception:
            continue
    raise ValueError("tlv parse failed both endians")

def _read_varint(data,p):
    shift=0;val=0
    while True:
        b=data[p];p+=1
        val|=(b&0x7f)<<shift
        if not(b&0x80):break
        shift+=7
    return val,p

def parse_protobuf_fields(data):
    p=0;fields={}
    while p<len(data):
        tag=data[p];p+=1
        fno=tag>>3;wt=tag&7
        assert wt==0,"only varint"
        val,p=_read_varint(data,p)
        fields[f"f{fno}"]=val
    return {"fields":fields}


# ---------------- GT 交叉校验 (anchor 自检) ----------------
def cross_check_gt(sample):
    """验证 generator 嵌入的 fields_gt 与独立解析器一致 + Pillow/wave 交叉。返回 (ok, detail)。"""
    data = bytes.fromhex(sample["hex"])
    fmt = sample["format"]; meta = sample["meta"]
    try:
        if fmt=="PNG":
            p = parse_png_fields(data)
            if (p["width"],p["height"],p["bit_depth"],p["color_type"]) != (meta["width"],meta["height"],meta["bit_depth"],meta["color_type"]):
                return False, f"png meta mismatch {p} vs {meta}"
            # Pillow 交叉
            try:
                from PIL import Image
                im = Image.open(io.BytesIO(data))
                if im.size != (meta["width"],meta["height"]):
                    return False, f"Pillow size {im.size} != {(meta['width'],meta['height'])}"
            except Exception as e:
                return False, f"Pillow failed: {e}"
            return True, "png ok (manual+Pillow)"
        elif fmt=="WAV":
            p = parse_wav_fields(data)
            if (p["sample_rate"],p["channels"],p["bits_per_sample"]) != (meta["sample_rate"],meta["channels"],meta["bits_per_sample"]):
                return False, f"wav meta mismatch {p} vs {meta}"
            import wave
            wf = wave.open(io.BytesIO(data),"rb")
            if wf.getframerate()!=meta["sample_rate"] or wf.getnchannels()!=meta["channels"]:
                return False, f"wave stdlib mismatch rate={wf.getframerate()} ch={wf.getnchannels()}"
            return True, "wav ok (manual+wave)"
        elif fmt=="TLV":
            p = parse_tlv_fields(data)
            if p["n_records"]!=meta["n_records"] or p["byte_order"]!=meta["byte_order"]:
                return False, f"tlv mismatch {p['n_records']}/{p['byte_order']} vs {meta}"
            return True, "tlv ok (manual both-endian)"
        elif fmt=="Protobuf":
            p = parse_protobuf_fields(data)
            if p["fields"]!=meta["fields"]:
                return False, f"protobuf mismatch {p['fields']} vs {meta['fields']}"
            return True, "protobuf ok (manual varint)"
    except Exception as e:
        return False, f"parse exception: {e}"
    return False, "unknown format"


# ---------------- 评分器 ----------------
def _normalize_preds(pred_fields):
    preds = []
    for f in pred_fields:
        try:
            o = int(f["offset"]); l = int(f.get("length", 1))
        except Exception:
            continue
        # length 夹到 >=1 保持旧行为 (strict 口径/FP 计数不变); length_raw 保留原值, 供语义匹配排除零长度字段
        preds.append({"offset": o, "length": max(1, l), "length_raw": l, "value": f.get("value")})
    return preds


def _score_strict(preds, gt_fields):
    """严格 (offset,length) 精确相等口径。一对一天然成立 (key 唯一)。"""
    gt_spans = {(f["offset"], f["length"]): f for f in gt_fields}
    pred_spans = {}
    for p in preds:
        pred_spans[(p["offset"], p["length"])] = p  # 同 key 去重
    matched = set(gt_spans) & set(pred_spans)
    tp = len(matched); fp = len(set(pred_spans) - set(gt_spans)); fn = len(set(gt_spans) - set(pred_spans))
    prec = tp/(tp+fp) if (tp+fp) else 0.0; rec = tp/(tp+fn) if (tp+fn) else 0.0
    f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    val_ok = sum(1 for k in matched if _value_match(pred_spans[k]["value"], gt_spans[k]["value"], gt_spans[k]["type"]))
    val_tot = tp
    return {"boundary_f1":f1,"boundary_prec":prec,"boundary_rec":rec,"tp":tp,"fp":fp,"fn":fn,
            "value_acc":val_ok/val_tot if val_tot else 0.0,"value_ok":val_ok,"value_tot":val_tot,
            "file_success":bool(fn==0 and fp==0 and val_ok==len(gt_fields)),"n_gt":len(gt_fields)}


def _score_semantic(preds, gt_fields):
    """语义字段级, 强制 GT↔pred 一对一 (防 mega-span gaming, 护栏1)。

    候选匹配 (gt_i, pred_j): pred_j.offset 落在 GT_i 字节区间 [off, off+len)。
    用贪心一对一: 按 offset 距离升序配对, 每个 GT 和每个 pred 最多用一次。
    - FN = 未被认领的 GT 字段
    - FP = 未认领任何 GT 的预测 (含虚构字段 + 因一对一约束而多余的重复 span)
    - Boundary: F1 over (tp, fp, fn)
    - Value Acc: 一对一命中字段里 value 对的比例
    - File success: 所有 GT 命中且 value 全对 (不要求 fp==0, 多报真实字段不阻止 file 成功;
      但虚构字段会压低 precision/F1)
    """
    n_gt = len(gt_fields); n_pred = len(preds)
    # 生成候选。2026-11-28 修正:
    #   (1) 长度为 0 的预测字段不参与匹配 (旧版: IEND.data len0 与 IEND CRC 同 offset, 距离=0 抢先认领, 挡住正确的 CRC 字段);
    #   (2) 同一 GT 的多个候选, 优先 offset+length 都对上, 其次 length 对上, 最后才按 offset 距离
    #       (旧版只按距离: IHDR.data len13 与 width 同 offset 16, 挡住正确的 width 字段)。
    #   贪心一对一 (mega-span 护栏) 保留不变; 零长度字段仍计入 n_pred, 未认领即计 FP。
    cands = []
    for gi, g in enumerate(gt_fields):
        lo = g["offset"]; hi = g["offset"] + g["length"]
        for pj, p in enumerate(preds):
            if p.get("length_raw", p["length"]) == 0:
                continue
            if lo <= p["offset"] < hi:
                cands.append(((p["offset"] != lo or p["length"] != g["length"]),
                              (p["length"] != g["length"]),
                              abs(p["offset"] - lo), gi, pj))
    cands.sort()
    gt_used = [False]*n_gt; pred_used = [False]*n_pred
    gt_match = [None]*n_gt
    for *_key, gi, pj in cands:
        if gt_used[gi] or pred_used[pj]:
            continue
        gt_used[gi] = True; pred_used[pj] = True; gt_match[gi] = pj
    tp = sum(1 for x in gt_match if x is not None)
    fn = n_gt - tp
    # FP: 预测未被用于认领任何 GT (虚构 + 多余重复)
    fp = sum(1 for u in pred_used if not u)
    prec = tp/(tp+fp) if (tp+fp) else 0.0
    rec = tp/n_gt if n_gt else 0.0
    f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    val_ok = 0; val_tot = 0
    for gi, g in enumerate(gt_fields):
        if gt_match[gi] is None: continue
        val_tot += 1
        if _value_match(preds[gt_match[gi]]["value"], g["value"], g["type"]):
            val_ok += 1
    value_acc = val_ok/val_tot if val_tot else 0.0
    file_ok = (fn == 0 and val_ok == n_gt)
    return {"boundary_f1":f1,"boundary_prec":prec,"boundary_rec":rec,"tp":tp,"fp":fp,"fn":fn,
            "value_acc":value_acc,"value_ok":val_ok,"value_tot":val_tot,
            "file_success":bool(file_ok),"n_gt":n_gt}


def score_prediction(pred_fields, gt_fields, strict=False):
    """主口径 = 语义字段级 (一对一, 护栏1)。
    返回 dict, 主字段用语义口径, 并附 strict_* 子字典 (护栏2: 透明双报)。
    strict=True 时主字段用严格口径 (仅备用/baseline 对比用)。
    """
    preds = _normalize_preds(pred_fields)
    sem = _score_semantic(preds, gt_fields)
    strc = _score_strict(preds, gt_fields)
    primary = strc if strict else sem
    out = dict(primary)
    out["strict"] = strc
    out["semantic"] = sem
    return out

def _value_match(pred, gt, typ):
    if pred is None: return False
    if typ in ("uint","int","varint"):
        try: return int(pred)==int(gt)
        except Exception: return False
    if typ=="ascii":
        return str(pred).strip()==str(gt).strip()
    if typ=="bytes":
        return str(pred).lower().replace("0x","")==str(gt).lower().replace("0x","")
    try:
        return pred==gt or str(pred)==str(gt)
    except Exception:
        return False


def self_check():
    """GT 交叉校验自检: 对每种格式生成一个 toy, 验证 cross_check_gt pass; 验证 scorer 行为。"""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from generators.generate_e2_structure import make_png, make_wav, make_tlv_struct, make_protobuf
    results=[]
    # PNG
    b,gt,meta=make_png(None,8,6,color_type=0,pattern="checker")
    ok,det=cross_check_gt({"hex":b.hex(),"format":"PNG","meta":meta,"fields_gt":gt})
    results.append(("png_gt_crosscheck",ok,det))
    # WAV
    b,gt,meta=make_wav(16000,10,channels=2,freq=440)
    ok,det=cross_check_gt({"hex":b.hex(),"format":"WAV","meta":meta,"fields_gt":gt})
    results.append(("wav_gt_crosscheck",ok,det))
    # TLV little-endian
    b,gt,meta=make_tlv_struct([{"tag":5,"values":[3,-4]},{"tag":9,"values":[7]}],byte_order="<")
    ok,det=cross_check_gt({"hex":b.hex(),"format":"TLV","meta":meta,"fields_gt":gt})
    results.append(("tlv_le_gt_crosscheck",ok,det))
    # Protobuf
    b,gt,meta=make_protobuf([(1,150),(3,7)])
    ok,det=cross_check_gt({"hex":b.hex(),"format":"Protobuf","meta":meta,"fields_gt":gt})
    results.append(("protobuf_gt_crosscheck",ok,det))
    # 用 protobuf toy gt (2 字段) 做 scorer 测试
    pg = gt  # 最后一个 cross-check 用的 protobuf gt (2 fields)
    # scorer: 完美预测 -> f1=1 file_success True
    sc=score_prediction(pg, pg)
    results.append(("scorer_perfect",(sc["boundary_f1"]==1.0 and sc["file_success"] and sc["value_acc"]==1.0),
                    f"sem_f1={sc['boundary_f1']:.2f} strict_f1={sc['strict']['boundary_f1']:.2f}"))
    # scorer: 错 value -> value_acc<1 file_success False
    bad=[dict(f) for f in pg]; bad[0]=dict(bad[0]); bad[0]["value"]=999999
    sc2=score_prediction(bad, pg)
    results.append(("scorer_wrong_value_flagged",(sc2["value_acc"]<1.0 and not sc2["file_success"]),
                    f"val_acc={sc2['value_acc']:.2f}"))
    # scorer: 漏字段 -> fn>0
    bad2=[dict(f) for f in pg][:-1]
    sc3=score_prediction(bad2, pg)
    results.append(("scorer_missing_field_flagged",(sc3["fn"]>0 and not sc3["file_success"]),f"fn={sc3['fn']}"))
    # 护栏1: mega-span 不白嫖 —— 一个覆盖全文件的巨 span 不能命中所有 GT 字段
    total_len=sum(f["length"] for f in pg)
    mega=[{"name":"everything","offset":0,"length":total_len,"value":0}]
    sc4=score_prediction(mega, pg)
    # 一对一: 巨 span 最多认领 1 个 GT 字段, 其余 FN; 不应 file_success
    results.append(("megaspan_not_gamed",(sc4["tp"]<=1 and sc4["fn"]>=len(pg)-1 and not sc4["file_success"]),
                    f"tp={sc4['tp']} fn={sc4['fn']} f1={sc4['boundary_f1']:.2f}"))
    # 护栏: 虚构字段 (offset 在文件外) 计 FP, 压低 precision
    fake=[dict(f) for f in pg]+[{"name":"fake","offset":99999,"length":4,"value":1}]
    sc5=score_prediction(fake, pg)
    results.append(("fabricated_field_penalized",(sc5["fp"]>=1 and sc5["boundary_prec"]<1.0),
                    f"fp={sc5['fp']} prec={sc5['boundary_prec']:.2f}"))
    # 透明双报: strict 与 semantic 都在返回里
    results.append(("dual_report_present",("strict" in sc and "semantic" in sc),"strict+semantic keys present"))
    # 新用例 1 (2026-11-28): 零长度字段与正确字段同 offset, 不得挡住正确字段
    b,gtp,meta=make_png(None,4,3,color_type=0,pattern="checker")
    iend=[dict(f) for f in gtp if f["name"]=="iend_crc"][0]
    preds6=[dict(f) for f in gtp]+[{"name":"IEND.data","offset":iend["offset"],"length":0,"value":""}]
    sc6=score_prediction(preds6,gtp)
    results.append(("zero_length_does_not_shadow",(sc6["file_success"] and sc6["value_acc"]==1.0),
                    f"file={sc6['file_success']} val_acc={sc6['value_acc']:.2f} fp={sc6['fp']}"))
    # 新用例 2: 整段 data 字段 (同 offset, 更长) 不得挡住正确的子字段
    w=[dict(f) for f in gtp if f["name"]=="width"][0]
    preds7=[dict(f) for f in gtp]+[{"name":"IHDR.data","offset":w["offset"],"length":13,"value":"deadbeef"}]
    sc7=score_prediction(preds7,gtp)
    results.append(("container_does_not_shadow_subfield",(sc7["file_success"] and sc7["value_acc"]==1.0),
                    f"file={sc7['file_success']} val_acc={sc7['value_acc']:.2f} fp={sc7['fp']}"))
    # 新用例 3: 只报容器字段 (没有正确子字段) 时, 子字段仍应判错 (修正不能放水)
    preds8=[dict(f) for f in gtp if f["name"]!="width"]+[{"name":"IHDR.data","offset":w["offset"],"length":13,"value":"deadbeef"}]
    sc8=score_prediction(preds8,gtp)
    results.append(("container_alone_still_wrong",(not sc8["file_success"]),
                    f"file={sc8['file_success']} val_acc={sc8['value_acc']:.2f}"))
    return results


if __name__=="__main__":
    for name,ok,det in self_check():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {det}")
