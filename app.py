"""Kalman Trend-Persistence Lab · Streamlit · datos reales de Bitstamp (sin sintéticos)."""
import json, numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import calibrate as C

st.set_page_config(page_title="Kalman Trend-Persistence Lab", page_icon="₿", layout="wide")
st.markdown("""<style>.stApp{background:#0b0e14;color:#e8ecf4}section[data-testid="stSidebar"]{background:#151a24;border-right:1px solid #242c3d}
div[data-testid="stMetric"]{background:#151a24;border:1px solid #242c3d;border-radius:12px;padding:10px 14px}
div[data-testid="stMetricValue"]{font-family:'IBM Plex Mono',monospace;color:#ffb454}
.stButton>button{background:linear-gradient(120deg,#f7931a,#e879f9,#38bdf8);color:#0b0e14;font-weight:700;border:none;border-radius:10px}
::-webkit-scrollbar{width:10px}::-webkit-scrollbar-thumb{background:#1b2130;border-radius:6px}</style>""", unsafe_allow_html=True)
st.title("₿ Kalman Trend-Persistence Lab")
st.caption("BTC/USD · Bitstamp · velas diarias cerradas reales · Kalman [nivel, pendiente] en log-precio · calibración MLE")

@st.cache_data(ttl=3600, show_spinner="Descargando velas cerradas reales de Bitstamp…")
def load_real(): return C.fetch_bitstamp()

with st.sidebar:
    st.header("Datos reales")
    if st.button("⟳ Recargar Bitstamp"): load_real.clear()
    try:
        df = load_real()
        st.success(f"LIVE Bitstamp · {len(df)} velas cerradas · última {df.index[-1].date()}")
    except Exception as e:
        st.error(f"No se pudieron obtener datos reales de Bitstamp: {e}. No se usan datos sintéticos. Reintenta con conexión.")
        st.stop()
    st.caption("Solo velas diarias cerradas (exclude_current_candle=true). La vela en curso no se usa.")
    st.divider(); st.header("Filtro")
    if "fp" not in st.session_state: st.session_state.fp = dict(ql=.006, qs=.0006, r=1.)
    if st.button("⚙ Calibrar filtro (MLE)"):
        z = np.log(df.c.values); rel = C.rel_atr(df)
        st.session_state.fp = C.mle_calibrate(z, rel)
    fp = st.session_state.fp
    ql = st.slider("q nivel", .0005, .03, float(fp["ql"]), .0005, format="%.4f")
    qs = st.slider("q pendiente", .00005, .004, float(fp["qs"]), .00005, format="%.5f")
    rm = st.slider("r", .2, 5., float(fp["r"]), .1)
    st.header("Señal fuerte + confianza")
    thr = st.slider("Umbral pendiente (%/día)", .02, .6, .15, .02) / 100
    tstat = st.slider("t-stat mínima (pend/σ)", 0., 4., 1.5, .1)
    conf = st.slider("Confirmación (barras)", 1, 40, 10)
    regime = st.checkbox("Régimen: SMA200 creciente", True)
    adx_on = st.checkbox("Filtro ADX", False); adx_thr = st.slider("ADX mínimo", 10, 40, 25)
    st.header("Salida")
    exit_mode = st.selectbox("Modo", ["slope", "trail", "kalman"], format_func=lambda s: {"slope": "Pendiente<0 (N)", "trail": "Trailing ATR", "kalman": "Close<nivel"}[s])
    exb = st.slider("Barras pendiente<0", 1, 10, 3); trail = st.slider("Trailing × ATR", 1., 6., 3., .5)
    early = st.slider("Ventana fallo temprano (días)", 20, 120, 60, 5)

def indicators(df):
    atr = C.wilder_atr(df); sma = df.c.rolling(200).mean(); rise = sma > sma.shift(20)
    up = df.h.diff(); dn = -df.l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.), index=df.index).ewm(alpha=1/14, adjust=False).mean()
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.), index=df.index).ewm(alpha=1/14, adjust=False).mean()
    pdi = 100 * pdm / atr; mdi = 100 * mdm / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan); adx = dx.ewm(alpha=1/14, adjust=False).mean()
    return atr, sma, rise, adx

def signals(df, ind, k, cfg):
    atr, sma, rise, adx = ind; c = df.c.values; n = len(df); tr = []; inPos = False; eI = 0; peak = 0; run = 0; neg = 0; tl = np.nan
    for i in range(1, n):
        ts = k["slp"][i] / k["slpsd"][i]
        reg_ok = (not cfg["regime"]) or (np.isfinite(sma.iloc[i]) and rise.iloc[i] and c[i] > sma.iloc[i])
        adx_ok = (not cfg["adx_on"]) or (np.isfinite(adx.iloc[i]) and adx.iloc[i] >= cfg["adx_thr"])
        if not inPos:
            run = run + 1 if (k["slp"][i] > cfg["thr"] and ts >= cfg["tstat"] and reg_ok and adx_ok) else 0
            if run >= cfg["conf"]: inPos = True; eI = i; peak = c[i]; neg = 0; tl = c[i] - cfg["trail"] * atr.iloc[i]
        else:
            peak = max(peak, c[i])
            if np.isfinite(atr.iloc[i]): tl = max(tl, peak - cfg["trail"] * atr.iloc[i])
            neg = neg + 1 if k["slp"][i] < 0 else 0
            ex = (neg >= cfg["exb"]) if cfg["exit"] == "slope" else (np.isfinite(tl) and c[i] < tl) if cfg["exit"] == "trail" else (c[i] < np.exp(k["lvl"][i]))
            if ex: tr.append(mk(df, eI, i, peak, False, cfg)); inPos = False; run = 0
    if inPos: tr.append(mk(df, eI, n - 1, peak, True, cfg))
    return tr

def mk(df, eI, xI, peak, open_, cfg):
    ep, xp = df.c.iloc[eI], df.c.iloc[xI]; dur = (df.index[xI] - df.index[eI]).days
    return dict(entry=df.index[eI], exit=None if open_ else df.index[xI], ep=ep, xp=xp, pnl=(xp/ep-1)*100, dur=dur,
                gb=(peak-xp)/peak*100 if peak else 0, open=open_, early=(dur <= cfg["early"] and (xp/ep-1) < 0))

def stats(tr):
    cl = [t for t in tr if not t["open"]]; wr = 100*sum(t["pnl"] > 0 for t in cl)/len(cl) if cl else 0
    er = 100*sum(t["early"] for t in cl)/len(cl) if cl else 0; durs = sorted(t["dur"] for t in cl); med = durs[len(durs)//2] if durs else 0
    s30 = [t for t in cl if t["dur"] >= 30]; pers = 100*sum(t["dur"] >= 180 for t in s30)/len(s30) if s30 else 0
    gb = np.mean([t["gb"] for t in cl]) if cl else 0; ret = (np.prod([1+t["pnl"]/100 for t in tr])-1)*100
    haz = [(sum(b*30 <= t["dur"] < (b+1)*30 for t in cl)/sum(t["dur"] >= b*30 for t in cl)) if sum(t["dur"] >= b*30 for t in cl) else 0 for b in range(12)]
    return dict(n=len(tr), wr=wr, er=er, med=med, pers=pers, gb=gb, ret=ret, haz=haz)

cfg = dict(ql=ql, qs=qs, r=rm, thr=thr, tstat=tstat, conf=conf, regime=regime, adx_on=adx_on, adx_thr=adx_thr, exit=exit_mode, exb=exb, trail=trail, early=early)
z = np.log(df.c.values); rel = C.rel_atr(df); k = C.kalman_innov(z, rel, ql, qs, rm)
ind = indicators(df); tr = signals(df, ind, k, cfg); S = stats(tr); D = C.diagnostics(k)

m = st.columns(7)
for col, (kk, v, s) in zip(m, [("Señales", S["n"], ""), ("Win rate", f'{S["wr"]:.1f}%', ""), ("Fallo temprano", f'{S["er"]:.1f}%', f'≤{early}d'), ("Mediana vida", f'{S["med"]}d', ""), ("P(≥180d|≥30d)", f'{S["pers"]:.0f}%', "persistencia"), ("Give-back", f'{S["gb"]:.1f}%', "desde máx"), ("Retorno", f'{S["ret"]:.0f}%', "sin fricción")]):
    col.metric(kk, v, s or None)

st.subheader("Diagnósticos del filtro (innovaciones, no PnL)")
d = st.columns(5)
for col, (kk, v, ok) in zip(d, [("NIS (≈1)", f'{D["nis"]:.2f}', abs(D["nis"]-1) < .25), ("Cobertura ±2σ", f'{D["coverage"]:.1f}%', abs(D["coverage"]-95) < 4), ("Ljung-Box p", f'{D["lbP"]:.3f}', D["lbP"] > .05), ("ACF(1)", f'{D["acf1"]:.2f}', abs(D["acf1"]) < .1), ("log-L", f'{k["logL"]:.0f}', True)]):
    col.metric(kk, v, "OK" if ok else "revisar")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.7, .3], vertical_spacing=.04)
fig.add_trace(go.Candlestick(x=df.index, open=df.o, high=df.h, low=df.l, close=df.c, name="BTC/USD", increasing_line_color="#22c55e", decreasing_line_color="#ef4444"), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=np.exp(k["lvl"]), name="Nivel Kalman", line=dict(color="#f7931a", width=2)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=np.exp(k["lvl"]+k["band"]), line=dict(width=0), showlegend=False), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=np.exp(k["lvl"]-k["band"]), name="Banda ±2σ", fill="tonexty", fillcolor="rgba(247,147,26,.14)", line=dict(width=0)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=ind[1], name="SMA200", line=dict(color="#38bdf8", width=1.4)), row=1, col=1)
fig.add_trace(go.Scatter(x=[t["entry"] for t in tr], y=[t["ep"] for t in tr], mode="markers", name="Entrada", marker=dict(symbol="triangle-up", size=11, color="#22c55e")), row=1, col=1)
ex = [t for t in tr if not t["open"]]
fig.add_trace(go.Scatter(x=[t["exit"] for t in ex], y=[t["xp"] for t in ex], mode="markers", name="Salida", marker=dict(symbol="triangle-down", size=11, color="#ef4444")), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=k["slp"]*100, name="Pendiente %/día", line=dict(color="#e879f9", width=1.6)), row=2, col=1)
fig.add_hline(y=thr*100, line_dash="dash", line_color="rgba(232,121,249,.5)", row=2, col=1); fig.add_hline(y=0, line_color="#5b6478", row=2, col=1)
fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0e14", plot_bgcolor="#10141d", height=640, margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False, legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)

c1, c2 = st.columns([1, 1.4])
with c1:
    st.subheader("Hazard por mes"); st.bar_chart(pd.DataFrame({"hazard %": [h*100 for h in S["haz"]]}, index=[f"m{i+1}" for i in range(12)]), color="#f7931a")
    if st.button("◫ Validar walk-forward (70/30)"):
        split = int(len(df)*.7); fp2 = C.mle_calibrate(z[:split], rel[:split]); kk = C.kalman_innov(z, rel, fp2["ql"], fp2["qs"], fp2["r"])
        trf = signals(df, ind, kk, cfg); hold = [t for t in trf if t["entry"] >= df.index[split]]; st.session_state.oos = (fp2, stats(hold), stats(trf))
    if "oos" in st.session_state:
        fp2, hs, fs = st.session_state.oos; st.caption(f'MLE train: q={fp2["ql"]:.4f}/{fp2["qs"]:.5f}/r={fp2["r"]:.2f}')
        o = st.columns(3); o[0].metric("OOS fallo temprano", f'{hs["er"]:.1f}%', f'IS {fs["er"]:.1f}%'); o[1].metric("OOS P(≥180d|≥30d)", f'{hs["pers"]:.0f}%', f'IS {fs["pers"]:.0f}%'); o[2].metric("OOS give-back", f'{hs["gb"]:.1f}%', f'IS {fs["gb"]:.1f}%')
with c2:
    st.subheader(f'Operaciones · {len(tr)} señales')
    tdf = pd.DataFrame([dict(Entrada=t["entry"].date(), Salida=t["exit"].date() if t["exit"] is not None else "—", **{"PnL %": round(t["pnl"], 1), "Días": t["dur"], "Give-back %": round(t["gb"], 1), "Estado": "abierta" if t["open"] else ("fallo temprano" if t["early"] else "persistió")}) for t in tr])
    st.dataframe(tdf, use_container_width=True, height=300)
    st.download_button("⬇ Trades CSV", tdf.to_csv(index=False), "kalman_trades.csv", "text/csv")
    st.download_button("⬇ Config JSON", json.dumps(cfg, indent=2), "kalman_config.json", "application/json")
st.caption("Datos 100% reales (Bitstamp, velas cerradas). Filtro calibrado por MLE sobre innovaciones; decisión por persistencia condicional con holdout. La app no opera en mercado. Muestra ~4 ciclos → exploración, no garantía. Retorno sin fricción, ilustrativo.")