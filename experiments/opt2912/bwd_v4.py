"""Обратное ядро WKV v4 (эксперимент 31.12): арифметика v3 без изменений (побитно), меняется расписание:
- общие массивы -- двойной буфер по чётности шага: 2 барьера на шаг вместо 4;
- входы шага g-1 грузятся в регистры в начале шага g (предвыборка), в общую память -- в конце;
- загрузки разнесены по P линиям столбца (у v3 -- только q == 0).
install() подменяет wkv7_checkpoint._get_ckpt_bwd_v3; uninstall() -- обратно."""
import importlib
import mlx.core as mx

CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
_orig_get = CK._get_ckpt_bwd_v3
_cache = {}

# (вход ядра, общий массив)
ARRS = [("r", "r_sh"), ("w", "w_sh"), ("k", "k_sh"), ("v", "v_sh"),
        ("a", "a_sh"), ("b", "b_sh"), ("d_out", "dy_sh"), ("sa_fwd", "sa_sh")]


def get_bwd_v4(H: int, T: int, P: int, w_raw: bool = False, docs: bool = False, prefetch: bool = True,
               spread: bool = True, unroll2: bool = True):
    key = (H, T, P, w_raw, docs, prefetch, spread, unroll2)
    if key in _cache:
        return _cache[key]
    assert P in (2, 4, 8), P
    red = lambda x: CK._xor_reduce(x, P)

    def dot(dst, ea, eb):
        return (f"            float {dst};\n"
                f"            {{ float _a0=0.0f, _a1=0.0f;\n"
                f"              for (uint jj=0; jj<JN_C; jj+=2) {{\n"
                f"                  _a0 += {ea.format(jj='jj')}*{eb.format(j='j0+jj')};\n"
                f"                  _a1 += {ea.format(jj='jj+1')}*{eb.format(j='j0+jj+1')}; }}\n"
                f"              {dst} = _a0 + _a1; }}" + red(dst))

    lanes = ({q: [m for m in range(len(ARRS)) if m % P == q] for q in range(P)} if spread
             else {0: list(range(len(ARRS)))})
    npf = max(len(v) for v in lanes.values())
    load, store = [], []
    for q, ms in lanes.items():
        ld = " ".join(f"pf{n} = (float){ARRS[m][0]}[pb+i];" for n, m in enumerate(ms))
        st = []
        for n, m in enumerate(ms):
            inp, sh = ARRS[m]
            if inp == "w" and w_raw:
                st.append(f"wraw_sh[nb*HEAD_SIZE_C + i] = pf{n}; w_sh[nb*HEAD_SIZE_C + i] = wkv_decay(pf{n});")
            else:
                st.append(f"{sh}[nb*HEAD_SIZE_C + i] = pf{n};")
        load.append(f"if (q == {q}u) {{ {ld} }}")
        store.append(f"if (q == {q}u) {{ {' '.join(st)} }}")
    LOAD = "\n            ".join(load)
    # пролог: q == 0 грузит шаг T-1 прямо в общую память (как v3). Тот же блок ветвлений по линиям,
    # что и в цикле, валит компилятор Metal (XPC_ERROR_CONNECTION_INTERRUPTED, 31.12, Xcode 27.3).
    pro = []
    for inp, sh in ARRS:
        if inp == "w" and w_raw:
            pro.append("wraw_sh[nb*HEAD_SIZE_C + i] = (float)w[pb+i]; w_sh[nb*HEAD_SIZE_C + i] = wkv_decay(wraw_sh[nb*HEAD_SIZE_C + i]);")
        else:
            pro.append(f"{sh}[nb*HEAD_SIZE_C + i] = (float){inp}[pb+i];")
    PRO = "if (q == 0u) { " + " ".join(pro) + " }"
    STORE = "\n            ".join(store)
    dwf = "(-0.606531f * w_sh[cb*HEAD_SIZE_C + i] * (wkv_sig(wraw_sh[cb*HEAD_SIZE_C + i]) * (1.0f - wkv_sig(wraw_sh[cb*HEAD_SIZE_C + i]))))"
    dw = f"dw * {dwf}" if w_raw else "dw"
    reset = CK._docs_bwd_v3() if docs else ""
    fin = "+=" if docs else "="
    pf_decl = "float " + ", ".join(f"pf{n}=0.0f" for n in range(npf)) + ";"
    if prefetch:
        pre_top, pre_end = "if (g > 0u) { uint pb = base - H_C*HEAD_SIZE_C;\n            " + LOAD + " }", \
                           "if (g > 0u) {\n            " + STORE + " }"
    else:   # без предвыборки: загрузка и запись в общую память подряд в конце шага
        pre_top, pre_end = "", "if (g > 0u) { uint pb = base - H_C*HEAD_SIZE_C;\n            " + LOAD + "\n            " + STORE + " }"
    src = r"""
    uint tid  = thread_position_in_threadgroup.x;
    uint i    = tid / P_C, q = tid % P_C;
    uint j0   = q * JN_C;
    uint bhi  = threadgroup_position_in_grid.x;
    uint bidx = bhi / H_C, hi = bhi % H_C;

    threadgroup float r_sh[2*HEAD_SIZE_C], w_sh[2*HEAD_SIZE_C], k_sh[2*HEAD_SIZE_C];
    threadgroup float v_sh[2*HEAD_SIZE_C], a_sh[2*HEAD_SIZE_C], b_sh[2*HEAD_SIZE_C];
    threadgroup float dy_sh[2*HEAD_SIZE_C], sa_sh[2*HEAD_SIZE_C], dsb_sh[2*HEAD_SIZE_C];
    threadgroup float wraw_sh[2*HEAD_SIZE_C];

    float stT[JN_C], dst[JN_C], dstT[JN_C];
    uint hbase = (bidx*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C;
    uint hrow  = hbase + i*HEAD_SIZE_C;
    for (uint jj=0; jj<JN_C; jj++) {
        dst[jj]  = d_h_out[hrow + j0 + jj];
        dstT[jj] = d_h_out[hbase + (j0+jj)*HEAD_SIZE_C + i];
    }
    __PFDECL__
    {   uint pb = ((bidx*T_C + (T_C-1u))*H_C+hi)*HEAD_SIZE_C; uint nb = (T_C-1u) & 1u;
        __PRO__ }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c=(int)N_CHUNKS_C-1; c>=0; c--) {
        uint ckb = ((bidx*H_C+hi)*N_CHUNKS_C+(uint)c)*HEAD_SIZE_C*HEAD_SIZE_C;
        for (uint jj=0; jj<JN_C; jj++) stT[jj] = h_ckpts[ckb + (j0+jj)*HEAD_SIZE_C + i];
        __TLOOP__
            uint g = (uint)c*CHUNK_C + (uint)t;
            __CBNB__
//STEP_BEGIN
            uint base = ((bidx*T_C+g)*H_C+hi)*HEAD_SIZE_C;
            __PRETOP__
            float ri=r_sh[cb*HEAD_SIZE_C + i], wi=w_sh[cb*HEAD_SIZE_C + i], ki=k_sh[cb*HEAD_SIZE_C + i], ai=a_sh[cb*HEAD_SIZE_C + i], bb=b_sh[cb*HEAD_SIZE_C + i], dyi=dy_sh[cb*HEAD_SIZE_C + i];
__DR__
            if (q == 0) dr_out[base+i] = dr;

            float iwi = 1.0f/wi;
            for (uint jj=0; jj<JN_C; jj++) {
                uint j = j0 + jj;
                stT[jj]   = (stT[jj] - v_sh[cb*HEAD_SIZE_C + j]*ki - sa_sh[cb*HEAD_SIZE_C + j]*bb) * iwi;
                dst[jj]  += dyi*r_sh[cb*HEAD_SIZE_C + j];
                dstT[jj] += ri*dy_sh[cb*HEAD_SIZE_C + j];
            }
            float dw0=0.0f,dw1=0.0f, dkv0=0.0f,dkv1=0.0f, dvv0=0.0f,dvv1=0.0f;
            float db0=0.0f,db1=0.0f, dsb0=0.0f,dsb1=0.0f;
            for (uint jj=0; jj<JN_C; jj+=2) {
                uint j = j0 + jj;
                float tA=dstT[jj], tB=dstT[jj+1], sA=stT[jj], sB=stT[jj+1];
                float uA=dst[jj],  uB=dst[jj+1];
                dw0  += tA*sA;            dw1  += tB*sB;
                dkv0 += tA*v_sh[cb*HEAD_SIZE_C + j];   dkv1 += tB*v_sh[cb*HEAD_SIZE_C + j+1];
                db0  += tA*sa_sh[cb*HEAD_SIZE_C + j];  db1  += tB*sa_sh[cb*HEAD_SIZE_C + j+1];
                dvv0 += uA*k_sh[cb*HEAD_SIZE_C + j];   dvv1 += uB*k_sh[cb*HEAD_SIZE_C + j+1];
                dsb0 += uA*b_sh[cb*HEAD_SIZE_C + j];   dsb1 += uB*b_sh[cb*HEAD_SIZE_C + j+1];
            }
            float dw=dw0+dw1, dkv=dkv0+dkv1, dvv=dvv0+dvv1, db=db0+db1, dsb=dsb0+dsb1;__RED5__
            if (q == 0) {
                dw_out[base+i] = __DW__;
                dk_out[base+i] = dkv; dv_out[base+i] = dvv; db_out[base+i] = db;
                dsb_sh[cb*HEAD_SIZE_C + i] = dsb;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
__DA__
            if (q == 0) da_out[base+i] = da;
            for (uint jj=0; jj<JN_C; jj++) {
                uint j = j0 + jj;
                dst[jj]  = dst[jj]*w_sh[cb*HEAD_SIZE_C + j] + dsb*a_sh[cb*HEAD_SIZE_C + j];
                dstT[jj] = dstT[jj]*wi + ai*dsb_sh[cb*HEAD_SIZE_C + j];
            }
            __PREEND__
            threadgroup_barrier(mem_flags::mem_threadgroup);
//STEP_END
        }__RESET__
    }
    for (uint jj=0; jj<JN_C; jj++) dh_in_out[hrow + j0 + jj] __FIN__ dst[jj];
"""
    src = (src.replace("__PFDECL__", pf_decl).replace("__PRO__", PRO)
              .replace("__PRETOP__", pre_top).replace("__PREEND__", pre_end)
              .replace("__DW__", dw).replace("__RESET__", reset).replace("__FIN__", fin)
              .replace("__DR__", dot("dr", "stT[{jj}]", "dy_sh[cb*HEAD_SIZE_C + {j}]"))
              .replace("__DA__", dot("da", "stT[{jj}]", "dsb_sh[cb*HEAD_SIZE_C + {j}]"))
              .replace("__RED5__", "".join(red(x) for x in ("dw", "dkv", "dvv", "db", "dsb"))))
    if unroll2:   # два шага на итерацию: номер буфера -- литерал (CHUNK чётный, чётность g = чётность t)
        b0, b1 = src.index("        __TLOOP__"), src.index("//STEP_END") + len("//STEP_END")
        body = src[src.index("            uint g =", b0):b1]
        one = lambda t, cb: ("            { int t = " + t + ";\n" + body.replace("__CBNB__", f"const uint cb = {cb}u, nb = {1-cb}u;") + "\n            }\n")
        src = (src[:b0] + "        for (int tt=(int)CHUNK_C/2-1; tt>=0; tt--) {\n"
               + one("2*tt+1", 1) + one("2*tt", 0) + src[b1:])
    else:
        src = (src.replace("__TLOOP__", "for (int t=(int)CHUNK_C-1; t>=0; t--) {")
                  .replace("__CBNB__", "uint cb = g & 1u, nb = cb ^ 1u;"))
    hdr = CK._hdr_v3(H, T, P) + (CK._W_HELPERS if w_raw else "")
    kern = mx.fast.metal_kernel(
        name=f"wkv7_ckpt_bwd4_H{H}_T{T}_P{P}" + ("_wraw" if w_raw else "") + ("_docs" if docs else "")
             + ("" if prefetch else "_nopf") + ("" if spread else "_q0") + ("_u2" if unroll2 else ""),
        input_names=["r","w","k","v","a","b","h_ckpts","sa_fwd","d_out","d_h_out"] + (["reset"] if docs else []),
        output_names=["dr_out","dw_out","dk_out","dv_out","da_out","db_out","dh_in_out"],
        header=hdr, source=src, atomic_outputs=False,
    )
    _cache[key] = kern
    return kern


PREFETCH = [True]
SPREAD = [True]
UNROLL2 = [True]


def install():
    CK._get_ckpt_bwd_v3 = lambda H, T, P, w_raw=False, docs=False: get_bwd_v4(H, T, P, w_raw, docs, PREFETCH[0], SPREAD[0], UNROLL2[0])


def uninstall():
    CK._get_ckpt_bwd_v3 = _orig_get
