"""Обратное ядро WKV-7 «v3»: схема v2 (транспонированное состояние), но столбец i
делят P соседних потоков SIMD-группы -- каждый держит 64/P элементов stT/dst/dstT
вместо 64. Скалярные произведения: частичная сумма + simd_shuffle_xor по P линиям.
Цель -- уйти от регистрового предела (3x64 float на поток в v2).

install(P) подменяет обратное ядро в wkv7_checkpoint (только docs=False).
"""
import importlib
import mlx.core as mx

CK = importlib.import_module("rwkv_metal.kernel.wkv7_checkpoint")
HEAD = 64
_cache = {}


def _src(P, w_raw):
    JN = HEAD // P
    red = lambda x: "".join(f"\n            {x} += simd_shuffle_xor({x}, {o});" for o in
                            [P >> s for s in range(1, P.bit_length()) ])
    def dot(dst, ea, eb):
        return (f"            float {dst} = 0.0f;\n"
                f"            {{ float _a0=0.0f,_a1=0.0f;\n"
                f"              for (uint jj=0; jj<JN_C; jj+=2) {{ _a0 += {ea.format(jj='jj')}*{eb.format(j='j0+jj')}; "
                f"_a1 += {ea.format(jj='jj+1')}*{eb.format(j='j0+jj+1')}; }}\n"
                f"              {dst} = _a0+_a1; }}" + red(dst))
    wload = ("wraw_sh[i] = (float)w[base+i]; w_sh[i] = wkv_decay(wraw_sh[i]);" if w_raw
             else "w_sh[i]=w[base+i];")
    dwexpr = ("dw * (-0.606531f * w_sh[i] * (wkv_sig(wraw_sh[i]) * (1.0f - wkv_sig(wraw_sh[i]))))"
              if w_raw else "dw")
    return r"""
    uint tid  = thread_position_in_threadgroup.x;
    uint i    = tid / P_C, q = tid % P_C;
    uint j0   = q * JN_C;
    uint bhi  = threadgroup_position_in_grid.x;
    uint bidx = bhi / H_C, hi = bhi % H_C;

    threadgroup float r_sh[HEAD_SIZE_C], w_sh[HEAD_SIZE_C], k_sh[HEAD_SIZE_C];
    threadgroup float v_sh[HEAD_SIZE_C], a_sh[HEAD_SIZE_C], b_sh[HEAD_SIZE_C];
    threadgroup float dy_sh[HEAD_SIZE_C], sa_sh[HEAD_SIZE_C], dsb_sh[HEAD_SIZE_C];
    threadgroup float wraw_sh[HEAD_SIZE_C];

    float stT[JN_C], dst[JN_C], dstT[JN_C];
    uint hbase = (bidx*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C;
    uint hrow  = hbase + i*HEAD_SIZE_C;
    for (uint jj=0; jj<JN_C; jj++) {
        dst[jj]  = d_h_out[hrow + j0 + jj];
        dstT[jj] = d_h_out[hbase + (j0+jj)*HEAD_SIZE_C + i];
    }
    for (int c=(int)N_CHUNKS_C-1; c>=0; c--) {
        uint ckb = ((bidx*H_C+hi)*N_CHUNKS_C+(uint)c)*HEAD_SIZE_C*HEAD_SIZE_C;
        for (uint jj=0; jj<JN_C; jj++) stT[jj] = h_ckpts[ckb + (j0+jj)*HEAD_SIZE_C + i];
        for (int t=(int)CHUNK_C-1; t>=0; t--) {
            uint base = ((bidx*T_C+(uint)c*CHUNK_C+(uint)t)*H_C+hi)*HEAD_SIZE_C;
            if (q == 0) {
                r_sh[i]=r[base+i]; __WLOAD__ k_sh[i]=k[base+i];
                v_sh[i]=v[base+i]; a_sh[i]=a[base+i]; b_sh[i]=b[base+i];
                dy_sh[i]=d_out[base+i]; sa_sh[i]=sa_fwd[base+i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float ri=r_sh[i], wi=w_sh[i], ki=k_sh[i], ai=a_sh[i], bb=b_sh[i], dyi=dy_sh[i];
__DR__
            if (q == 0) dr_out[base+i] = dr;
            float iwi = 1.0f/wi;
            for (uint jj=0; jj<JN_C; jj++) {
                uint j = j0 + jj;
                stT[jj]   = (stT[jj] - v_sh[j]*ki - sa_sh[j]*bb) * iwi;
                dst[jj]  += dyi*r_sh[j];
                dstT[jj] += ri*dy_sh[j];
            }
            float dw0=0.0f,dw1=0.0f, dkv0=0.0f,dkv1=0.0f, dvv0=0.0f,dvv1=0.0f;
            float db0=0.0f,db1=0.0f, dsb0=0.0f,dsb1=0.0f;
            for (uint jj=0; jj<JN_C; jj+=2) {
                uint j = j0 + jj;
                float tA=dstT[jj], tB=dstT[jj+1], sA=stT[jj], sB=stT[jj+1], uA=dst[jj], uB=dst[jj+1];
                dw0  += tA*sA;         dw1  += tB*sB;
                dkv0 += tA*v_sh[j];    dkv1 += tB*v_sh[j+1];
                db0  += tA*sa_sh[j];   db1  += tB*sa_sh[j+1];
                dvv0 += uA*k_sh[j];    dvv1 += uB*k_sh[j+1];
                dsb0 += uA*b_sh[j];    dsb1 += uB*b_sh[j+1];
            }
            float dw=dw0+dw1, dkv=dkv0+dkv1, dvv=dvv0+dvv1, db=db0+db1, dsb=dsb0+dsb1;
__RED5__
            if (q == 0) {
                dw_out[base+i] = __DW__;
                dk_out[base+i] = dkv; dv_out[base+i] = dvv; db_out[base+i] = db;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (q == 0) dsb_sh[i] = dsb;
            threadgroup_barrier(mem_flags::mem_threadgroup);
__DA__
            if (q == 0) da_out[base+i] = da;
            for (uint jj=0; jj<JN_C; jj++) {
                uint j = j0 + jj;
                dst[jj]  = dst[jj]*w_sh[j] + dsb*a_sh[j];
                dstT[jj] = dstT[jj]*wi + ai*dsb_sh[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint jj=0; jj<JN_C; jj++) dh_in_out[hrow + j0 + jj] = dst[jj];
""".replace("__WLOAD__", wload).replace("__DW__", dwexpr) \
   .replace("__DR__", dot("dr", "stT[{jj}]", "dy_sh[{j}]")) \
   .replace("__DA__", dot("da", "stT[{jj}]", "dsb_sh[{j}]")) \
   .replace("__RED5__", "".join(red(x) for x in ("dw", "dkv", "dvv", "db", "dsb")))


def get(H, T, P, w_raw):
    key = (H, T, P, w_raw)
    if key in _cache:
        return _cache[key]
    hdr = f"""
constant uint HEAD_SIZE_C = {HEAD};
constant uint T_C = {T};
constant uint CHUNK_C = {CK.CHUNK};
constant uint N_CHUNKS_C = {T // CK.CHUNK};
constant uint H_C = {H};
constant uint P_C = {P};
constant uint JN_C = {HEAD // P};
""" + (CK._W_HELPERS if w_raw else "")
    kern = mx.fast.metal_kernel(
        name=f"wkv7_ckpt_bwd3_H{H}_T{T}_P{P}" + ("_wraw" if w_raw else ""),
        input_names=["r", "w", "k", "v", "a", "b", "h_ckpts", "sa_fwd", "d_out", "d_h_out"],
        output_names=["dr_out", "dw_out", "dk_out", "dv_out", "da_out", "db_out", "dh_in_out"],
        header=hdr, source=_src(P, w_raw), atomic_outputs=False)
    _cache[key] = kern
    return kern


def make(B, T, H, D=64, w_raw=False, docs=False, P=4):
    """Копия make_wkv7_checkpoint_with_state (docs=False) с ядром v3 в vjp."""
    assert not docs
    N = T // CK.CHUNK

    def run_fwd(r, w, k, v, a, b, h_in):
        fp = FWD_P if FWD_P >= 0 else (2 if B * H <= 32 else 0)
        if fp:
            return _run_fwd_v3(fp, B, T, H, D, w_raw, r, w, k, v, a, b, h_in)
        res = CK._get_ckpt_fwd(H, T, w_raw, False)(
            inputs=CK._ins([r, w, k, v, a, b], CK.NATIVE_INPUTS) + [h_in.astype(mx.float32)],
            grid=(B * H, D, 1), threadgroup=(1, D, 1),
            output_shapes=[(B, T, H, D), (B, H, D, D), (B, T, H, D), (B, H, N, D, D)],
            output_dtypes=[mx.float32] * 4)
        return res[0], res[1], res[2], res[3]

    @mx.custom_function
    def _fwd(r, w, k, v, a, b, h_in):
        return run_fwd(r, w, k, v, a, b, h_in)

    @_fwd.vjp
    def _vjp(primals, cotangents, outputs):
        r, w, k, v, a, b, h_in = primals[:7]
        d_out, d_h_out, _, _ = cotangents
        _, _, sa_fwd, h_ckpts = outputs
        res = get(H, T, P, w_raw)(
            inputs=(CK._ins([r, w, k, v, a, b], CK.NATIVE_INPUTS)
                    + [x.astype(mx.float32) for x in [h_ckpts, sa_fwd, d_out, d_h_out]]),
            grid=(B * H * D * P, 1, 1), threadgroup=(D * P, 1, 1),
            output_shapes=[(B, T, H, D)] * 6 + [(B, H, D, D)],
            output_dtypes=[mx.float32] * 7)
        return [g.astype(p.dtype) for g, p in zip(res, primals[:7])]

    def f(r, w, k, v, a, b, h_in):
        out, h_out, _, _ = _fwd(r, w, k, v, a, b, h_in)
        return out, h_out
    return f


def install(P):
    """Подменить фабрику ядра с состоянием (docs=False) на v3 с данным P; P=0 -- вернуть v2."""
    if not hasattr(CK, "_orig_make_with_state"):
        CK._orig_make_with_state = CK.make_wkv7_checkpoint_with_state
    orig = CK._orig_make_with_state
    W = importlib.import_module("rwkv_metal.kernel.wkv7")
    W._ckpt_cache.clear(); W._ckpt_state_cache.clear()
    if P == 0:
        CK.make_wkv7_checkpoint_with_state = orig
        W.make_wkv7_checkpoint_with_state = orig
        return
    def factory(B, T, H, D=64, w_raw=False, docs=False):
        if docs:
            return orig(B, T, H, D, w_raw, docs)
        return make(B, T, H, D, w_raw, False, P)
    CK.make_wkv7_checkpoint_with_state = factory
    W.make_wkv7_checkpoint_with_state = factory


# ── прямое ядро v3: строку состояния dv делят P соседних потоков ─────────────
_fcache = {}

def _fsrc(P, w_raw):
    red = lambda x: "".join(f"\n            {x} += simd_shuffle_xor({x}, {o});" for o in
                            [P >> s for s in range(1, P.bit_length())])
    wl = "w_sh[dv]=wkv_decay((float)w[base+dv]);" if w_raw else "w_sh[dv]=w[base+dv];"
    return r"""
    uint tid = thread_position_in_threadgroup.x;
    uint dv  = tid / P_C, q = tid % P_C;
    uint j0  = q * JN_C;
    uint bhi = threadgroup_position_in_grid.x;
    uint bi  = bhi / H_C, hi = bhi % H_C;
    threadgroup float a_sh[HEAD_SIZE_C], w_sh[HEAD_SIZE_C], k_sh[HEAD_SIZE_C];
    threadgroup float b_sh[HEAD_SIZE_C], r_sh[HEAD_SIZE_C];
    float h_row[JN_C];
    uint hb = (bi*H_C+hi)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C + j0;
    for (uint jj=0; jj<JN_C; jj++) h_row[jj] = h_in[hb+jj];
    for (uint c=0; c<N_CHUNKS_C; c++) {
        for (uint t=0; t<CHUNK_C; t++) {
            uint base = ((bi*T_C + c*CHUNK_C + t)*H_C + hi)*HEAD_SIZE_C;
            if (q == 0) { a_sh[dv]=a[base+dv]; __WL__ k_sh[dv]=k[base+dv]; b_sh[dv]=b[base+dv]; r_sh[dv]=r[base+dv]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s0=0.0f, s1=0.0f;
            for (uint jj=0; jj<JN_C; jj+=2) { s0 += h_row[jj]*a_sh[j0+jj]; s1 += h_row[jj+1]*a_sh[j0+jj+1]; }
            float sa = s0 + s1;__REDSA__
            float vv = v[base+dv];
            for (uint jj=0; jj<JN_C; jj++)
                h_row[jj] = w_sh[j0+jj]*h_row[jj] + vv*k_sh[j0+jj] + sa*b_sh[j0+jj];
            float y0=0.0f, y1=0.0f;
            for (uint jj=0; jj<JN_C; jj+=2) { y0 += h_row[jj]*r_sh[j0+jj]; y1 += h_row[jj+1]*r_sh[j0+jj+1]; }
            float y = y0 + y1;__REDY__
            if (q == 0) { sa_out[base+dv] = sa; out[base+dv] = y; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint ckb = ((bi*H_C+hi)*N_CHUNKS_C + c)*HEAD_SIZE_C*HEAD_SIZE_C + dv*HEAD_SIZE_C + j0;
        for (uint jj=0; jj<JN_C; jj++) h_checkpoints[ckb+jj] = h_row[jj];
    }
    for (uint jj=0; jj<JN_C; jj++) h_out[hb+jj] = h_row[jj];
""".replace("__WL__", wl).replace("__REDSA__", red("sa")).replace("__REDY__", red("y"))


def get_fwd(H, T, P, w_raw):
    key = (H, T, P, w_raw)
    if key in _fcache:
        return _fcache[key]
    hdr = f"""
constant uint HEAD_SIZE_C = {HEAD};
constant uint T_C = {T};
constant uint CHUNK_C = {CK.CHUNK};
constant uint N_CHUNKS_C = {T // CK.CHUNK};
constant uint H_C = {H};
constant uint P_C = {P};
constant uint JN_C = {HEAD // P};
""" + (CK._W_HELPERS if w_raw else "")
    kern = mx.fast.metal_kernel(
        name=f"wkv7_ckpt_fwd3_H{H}_T{T}_P{P}" + ("_wraw" if w_raw else ""),
        input_names=["r", "w", "k", "v", "a", "b", "h_in"],
        output_names=["out", "h_out", "sa_out", "h_checkpoints"],
        header=hdr, source=_fsrc(P, w_raw))
    _fcache[key] = kern
    return kern

FWD_P = 0   # 0 -- прежнее прямое ядро; -1 -- авто: 2 при B*H <= 32, иначе прежнее

def _run_fwd_v3(fp, B, T, H, D, w_raw, r, w, k, v, a, b, h_in):
    N = T // CK.CHUNK
    res = get_fwd(H, T, fp, w_raw)(
        inputs=CK._ins([r, w, k, v, a, b], CK.NATIVE_INPUTS) + [h_in.astype(mx.float32)],
        grid=(B * H * D * fp, 1, 1), threadgroup=(D * fp, 1, 1),
        output_shapes=[(B, T, H, D), (B, H, D, D), (B, T, H, D), (B, H, N, D, D)],
        output_dtypes=[mx.float32] * 4)
    return res[0], res[1], res[2], res[3]
