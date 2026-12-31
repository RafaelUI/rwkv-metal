"""Правка исходника обратного ядра WKV v3 на лету (эксперимент 31.12).
KPATCH=режим[,режим...] до импорта ядер; KP_P=<P> -- V3_BWD_P.
  unroll / full -- #pragma unroll / unroll(full) перед циклами по jj
  acc1          -- одиночные аккумуляторы (без пар _a0/_a1, dw0/dw1 ...)
  fuse          -- (с acc1) реконструкция stT/dst/dstT и пять скалярных произведений в одном цикле
Имя ядра получает суффикс режима (кэш библиотек MLX по имени)."""
import os, re
import mlx.core as mx

MODES = [m for m in os.environ.get("KPATCH", "none").split(",") if m and m != "none"]
MODE = ",".join(MODES) or "none"
_orig = mx.fast.metal_kernel
PRAGMA = {"unroll": "#pragma unroll", "full": "#pragma clang loop unroll(full)"}
SEEN = []

RECON = """            for (uint jj=0; jj<JN_C; jj++) {
                uint j = j0 + jj;
                stT[jj]   = (stT[jj] - v_sh[j]*ki - sa_sh[j]*bb) * iwi;
                dst[jj]  += dyi*r_sh[j];
                dstT[jj] += ri*dy_sh[j];
            }
"""
ACC_OLD_RE = re.compile(r"            float dw0=0\.0f.*?float dw=dw0\+dw1, dkv=dkv0\+dkv1, dvv=dvv0\+dvv1, db=db0\+db1, dsb=dsb0\+dsb1;", re.S)
ACC1 = """            float dw=0.0f, dkv=0.0f, dvv=0.0f, db=0.0f, dsb=0.0f;
            for (uint jj=0; jj<JN_C; jj++) {
                uint j = j0 + jj;
                float tA=dstT[jj], sA=stT[jj], uA=dst[jj];
                dw += tA*sA; dkv += tA*v_sh[j]; db += tA*sa_sh[j]; dvv += uA*k_sh[j]; dsb += uA*b_sh[j];
            }"""
FUSE = """            float dw=0.0f, dkv=0.0f, dvv=0.0f, db=0.0f, dsb=0.0f;
            for (uint jj=0; jj<JN_C; jj++) {
                uint j = j0 + jj;
                float sA = (stT[jj] - v_sh[j]*ki - sa_sh[j]*bb) * iwi;
                float uA = dst[jj] + dyi*r_sh[j];
                float tA = dstT[jj] + ri*dy_sh[j];
                stT[jj] = sA; dst[jj] = uA; dstT[jj] = tA;
                dw += tA*sA; dkv += tA*v_sh[j]; db += tA*sa_sh[j]; dvv += uA*k_sh[j]; dsb += uA*b_sh[j];
            }"""


def _sub1(s, a, b):
    assert s.count(a) == 1, (a[:50], s.count(a)); return s.replace(a, b)


NOB2_OLD = """            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (q == 0) dsb_sh[i] = dsb;"""


def _patch(src):
    if "slim" in MODES:   # без скалярных копий: читать из общей памяти в месте использования
        import re as _re
        decl = "            float ri=r_sh[i], wi=w_sh[i], ki=k_sh[i], ai=a_sh[i], bb=b_sh[i], dyi=dy_sh[i];\n"
        head, tail = src.split(decl)
        for v, e in (("ri", "r_sh[i]"), ("wi", "w_sh[i]"), ("ki", "k_sh[i]"), ("ai", "a_sh[i]"), ("bb", "b_sh[i]"), ("dyi", "dy_sh[i]")):
            tail = _re.sub(r"\b%s\b" % v, e, tail)
        src = head + tail
    if "nob2" in MODES:   # барьер перед записью dsb_sh лишний: dsb_sh последний раз читали до барьера конца шага
        src = _sub1(src, NOB2_OLD, "            if (q == 0) dsb_sh[i] = dsb;")
    if "acc1" in MODES or "fuse" in MODES:
        assert len(ACC_OLD_RE.findall(src)) == 1
        if "fuse" in MODES:
            src = _sub1(src, RECON, "")
            src = ACC_OLD_RE.sub(lambda m: FUSE, src)
        else:
            src = ACC_OLD_RE.sub(lambda m: ACC1, src)
        n = len(re.findall(r"_a1 \+= [^;]*;", src)); assert n == 2, n
        src = re.sub(r"_a1 \+= [^;]*;", "", src)
        src = src.replace("= _a0 + _a1;", "= _a0;").replace("jj+=2", "jj++")
    for m in MODES:
        if m in PRAGMA:
            src = "\n".join((PRAGMA[m] + "\n" + l) if l.lstrip().startswith("for (uint jj=0;") else l
                            for l in src.split("\n"))
    return src


def metal_kernel(name, input_names, output_names, source, header="", **kw):
    if name.startswith("wkv7_ckpt_bwd3"):
        source = _patch(source)
        if MODES:
            name = f"{name}_kp{'_'.join(MODES)}"
        SEEN.append(name)
        if os.environ.get("KP_DUMP"):
            open(os.environ["KP_DUMP"], "w").write(header + "\n//----\n" + source)
    return _orig(name=name, input_names=input_names, output_names=output_names,
                 source=source, header=header, **kw)


mx.fast.metal_kernel = metal_kernel
if os.environ.get("KP_P"):
    import importlib
    importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint").V3_BWD_P = int(os.environ["KP_P"])
