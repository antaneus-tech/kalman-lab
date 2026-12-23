"""Kalman Trend-Persistence Lab — dos filtros, escala calibrada por NIS, salida estructural lenta."""
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import engine as E

st.set_page_config(page_title="Kalman Trend-Persistence Lab", page_icon="₿",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root{--bg:#0b0e14;--surf:#151a24;--surf2:#1b2130;--line:#242c3d;--ink:#e8ecf4;--mut:#8b94a7;
--btc:#f7931a;--btc2:#ffb454;--blue:#38bdf8;--acid:#a3e635;--mag:#e879f9;--red:#ef4444;--teal:#2dd4bf;--amber:#fbbf24}
.stApp{background:var(--bg);color:var(--ink)}
section[data-testid="stSidebar"]{background:var(--surf);border-right:1px solid var(--line)}
section[data-testid="stSidebar"] *{color:var(--ink)}
h1{font-size:clamp(1.2rem,2.3vw,1.85rem)!important;letter-spacing:-.4px}
h2,h3{font-size:clamp(.98rem,1.5vw,1.18rem)!important}
.block-container{padding-top:1.3rem;padding-bottom:2rem;max-width:100%}
.kgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(156px,1fr));gap:10px;margin:6px 0 14px}
.kcard{background:var(--surf);border:1px solid var(--line);border-radius:13px;padding:11px 13px;position:relative;overflow:hidden}
.kcard:before{content:"";position:absolute;inset:0 0 auto 0;height:2px;
background:linear-gradient(120deg,var(--btc),var(--mag) 45%,var(--blue))}
.kcard .k{font-size:.62rem;text-transform:uppercase;letter-spacing:.7px;color:var(--mut);line-height:1.25;word-break:break-word}
.kcard .v{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-weight:600;
font-size:clamp(.92rem,1.45vw,1.24rem);margin-top:5px;line-height:1.15;word-break:break-word}
.kcard .s{font-size:.62rem;color:#5b6478;margin-top:3px;line-height:1.3}
.good{color:var(--acid)}.bad{color:var(--red)}.btc{color:var(--btc2)}.blue{color:var(--blue)}
.mag{color:var(--mag)}.teal{color:var(--teal)}.amber{color:var(--amber)}
.badge{display:inline-flex;align-items:center;gap:7px;font-family:ui-monospace,monospace;font-size:.7rem;
padding:5px 11px;border-radius:999px;border:1px solid rgba(163,230,53,.4);background:var(--surf);color:var(--acid)}
.badge i{width:7px;height:7px;border-radius:50%;background:var(--acid);box-shadow:0 0 8px var(--acid)}
.note{font-size:.72rem;color:#5b6478;line-height:1.55;margin:2px 0 10px}
.warn{font-size:.74rem;color:var(--amber);background:rgba(251,191,36,.08);border:1px solid rgba(251,191,36,.3);
border-radius:10px;padding:9px 12px;margin:6px 0 12px;line-height:1.5}
.stButton>button{background:linear-gradient(120deg,var(--btc),var(--mag),var(--blue));color:#0b0e14;font-weight:700;border:none;border-radius:10px;width:100%}
.stDownloadButton>button{background:var(--surf2);color:var(--ink);border:1px solid var(--line);border-radius:10px;width:100%}
div[data-baseweb="select"]>div{background:var(--surf2);border-color:var(--line)}
.stDataFrame{border:1px solid var(--line);border-radius:12px}
::-webkit-scrollbar{width:11px;height:11px}
::-webkit-scrollbar-track{background:#10141d}
::-webkit-scrollbar-thumb{background:var(--surf2);border-radius:7px;border:2px solid #10141d}
::-webkit-scrollbar-thumb:hover{background:var(--btc)}
*{scrollbar-width:thin;scrollbar-color:var(--surf2) #10141d}
</style>""", unsafe_allow_html=True)


def cards(items):
    st.markdown('<div class="kgrid">' + "".join(
        f'<div class="kcard"><div class="k">{k}</div><div class="v {c}">{v}</div><div class="s">{s}</div></div>'
        for k, v, c, s in items) + "</div>", unsafe_allow_html=True)


def fmt(v, spec=".2f", dash="—"):
    return format(v, spec) if v is not None and np.isfinite(v) else dash


st.title("₿ Kalman Trend-Persistence Lab")


@st.cache_data(ttl=3600, show_spinner="Descargando velas diarias cerradas reales de Bitstamp…")
def load_real():
    return E.fetch_bitstamp()


@st.cache_data(show_spinner="Calibrando escala de los filtros…", max_entries=32)
def cached_filters(_df: pd.DataFrame, fkey: str):
    return E.filter_stack(_df, json.loads(fkey))


@st.cache_data(show_spinner="Ejecutando sistema…", max_entries=48)
def cached_decision(_df: pd.DataFrame, _F: dict, dkey: str):
    cfg = json.loads(dkey)
    L = E.layers(_df, _F, cfg)
    S = E.run_system(_df, L, cfg)
    km = E.km_hazard(S["trades"])
    M = E.signal_metrics(S["trades"], S["episodes"], km, L, S["start"])
    return L, S, km, M


with st.sidebar:
    st.header("Datos reales")
    if st.button("⟳ Recargar Bitstamp"):
        load_real.clear()
    try:
        df = load_real()
    except Exception as exc:
        st.error(f"Sin datos reales de Bitstamp: {exc}. No se usan datos sintéticos.")
        st.stop()
    st.markdown(f'<span class="badge"><i></i>LIVE · {len(df)} velas cerradas</span>', unsafe_allow_html=True)
    st.caption(f"Última vela cerrada: {df.index[-1].date()} · la vela en curso se excluye.")

    d = E.DEFAULTS
    st.divider(); st.header("1 · Filtro rápido (timing)")
    q_mu_f = st.slider("q nivel rápido", *E.BOUNDS["q_mu"], d["q_mu_f"], 0.001, format="%.4f")
    q_beta_f = st.slider("q pendiente rápida", *E.BOUNDS["q_beta"], d["q_beta_f"], 0.0001, format="%.5f")
    auto_f = st.checkbox("Calibrar escala r por NIS=1", True)
    r_f = st.slider("r rápido (manual)", *E.BOUNDS["r"], d["r_f"], 0.1, disabled=auto_f)

    st.header("2 · Filtro lento (régimen)")
    q_mu_s = st.slider("q nivel lento", *E.BOUNDS["q_mu"], d["q_mu_s"], 0.0005, format="%.4f")
    q_beta_s = st.slider("q pendiente lenta", *E.BOUNDS["q_beta"], d["q_beta_s"], 0.00002, format="%.6f")
    auto_s = st.checkbox("Calibrar escala r por NIS=1 ", True)
    r_s = st.slider("r lento (manual)", *E.BOUNDS["r"], d["r_s"], 0.1, disabled=auto_s)

    st.header("3 · Ruido y robustez")
    vol_mode = st.selectbox("Volatilidad para R", ["yang_zhang", "ewma", "atr_rel"],
                            format_func=lambda s: {"yang_zhang": "Yang–Zhang (OHLC)", "ewma": "EWMA λ",
                                                   "atr_rel": "ATR relativo"}[s])
    vol_window = st.slider("Ventana volatilidad", 5, 60, d["vol_window"])
    ewma_lambda = st.slider("λ EWMA", 0.85, 0.99, d["ewma_lambda"], 0.01)
    robust_dof = st.slider("Robustez (ν Student-t, 0=gaussiano)", 0.0, 30.0, d["robust_dof"], 0.5)

    st.header("4 · Permiso y entrada")
    perm_window = st.slider("Ventana persistencia permiso", 180, 540, d["perm_window"], 20)
    regime_pers = st.slider("Persistencia mínima permiso", 0.45, 0.90, d["regime_pers"], 0.01)
    pb_lookback = st.slider("Ventana del máximo previo", 10, 120, d["pb_lookback"], 5)
    pb_min = st.slider("Retroceso mínimo (%)", 0.0, 10.0, 3.0, 0.5) / 100
    pb_max = st.slider("Retroceso máximo (%)", 4.0, 30.0, 14.0, 0.5) / 100
    slope_thr = st.slider("Pendiente rápida mínima (%/día)", 0.0, 0.40, 0.05, 0.01) / 100
    confirm = st.slider("Confirmación (barras)", 1, 10, d["confirm"])
    cooldown = st.slider("Cooldown reentrada (barras)", 0, 120, d["cooldown"], 5)
    regime_on = st.checkbox("Régimen SMA200 creciente", True)
    adx_on = st.checkbox("Filtro ADX", False)
    adx_min = st.slider("ADX mínimo", 10, 40, d["adx_min"])

    st.header("5 · Salida estructural")
    exit_window = st.slider("Ventana persistencia salida", 60, 360, d["exit_window"], 20)
    exit_pers = st.slider("Persistencia mínima salida", 0.20, 0.70, d["exit_pers"], 0.01)
    exit_bars = st.slider("Barras de debilitamiento", 1, 40, d["exit_bars"])
    min_hold = st.slider("Mínimo de barras en posición", 0, 120, d["min_hold"], 5)
    regime_exit = st.checkbox("Régimen roto también debilita", True)

    st.header("6 · Redes de riesgo")
    stop_on = st.checkbox("Stop inicial fijo", True)
    stop_pct = st.slider("Stop inicial (%)", 3, 20, 10) / 100
    stop_intrabar = st.checkbox("Disparo intrabar (gap-aware)", True)
    dd_on = st.checkbox("Drawdown máximo", True)
    dd_pct = st.slider("DD máximo (%)", 20, 45, 35) / 100
    trail_on = st.checkbox("Trailing ATR", False)
    trail_mult = st.slider("Trailing × ATR", 1.0, 10.0, d["trail_mult"], 0.5)

    st.header("Fricción y vista")
    commission = st.slider("Comisión por lado (%)", 0.0, 0.5, 0.10, 0.01) / 100
    slippage = st.slider("Slippage por lado (%)", 0.0, 0.5, 0.05, 0.01) / 100
    view = st.selectbox("Vista", ["Velas + señales", "Solo señales (limpia)", "Semanal + señales"])
    preset = st.selectbox("Rango", ["3 años", "1 año", "5 años", "Todo", "Personalizado"], index=0)
    if preset == "Personalizado":
        a, b = st.columns(2)
        rng0 = a.date_input("Desde", df.index[max(0, len(df) - 1095)].date())
        rng1 = b.date_input("Hasta", df.index[-1].date())
    if st.button("↺ Reset parámetros"):
        st.query_params.clear()
        for kk in list(st.session_state.keys()):
            del st.session_state[kk]
        st.rerun()

cfg = dict(E.DEFAULTS)
cfg.update(q_mu_f=q_mu_f, q_beta_f=q_beta_f, r_f=r_f, auto_f=auto_f,
           q_mu_s=q_mu_s, q_beta_s=q_beta_s, r_s=r_s, auto_s=auto_s,
           vol_mode=vol_mode, vol_window=vol_window, ewma_lambda=ewma_lambda, robust_dof=robust_dof,
           perm_window=perm_window, regime_pers=regime_pers, pb_lookback=pb_lookback,
           pb_min=pb_min, pb_max=pb_max, slope_thr=slope_thr, confirm=confirm, cooldown=cooldown,
           exit_window=exit_window, exit_pers=exit_pers, exit_bars=exit_bars, min_hold=min_hold,
           regime_exit=regime_exit, stop_on=stop_on, stop_pct=stop_pct, stop_intrabar=stop_intrabar,
           dd_on=dd_on, dd_pct=dd_pct, trail_on=trail_on, trail_mult=trail_mult,
           regime_on=regime_on, adx_on=adx_on, adx_min=adx_min,
           commission=commission, slippage=slippage)

fkey = json.dumps({k: cfg[k] for k in E.FILTER_KEYS}, sort_keys=True)
F = cached_filters(df, fkey)
L, S, km, M = cached_decision(df, F, json.dumps(cfg, sort_keys=True))
df_f, ds_s = F["diag_f"], F["diag_s"]
cost = commission + slippage
eq = E.equity_from_pos(S["pos"], df.c.values, cost)
perf = E.perf_stats(eq[S["start"]:], df.index[S["start"]:], S["pos"][S["start"]:])
bench = E.benchmarks(df, S["start"], cost)

st.markdown(f'<span class="badge"><i></i>LIVE Bitstamp · {len(df)} velas diarias cerradas · última {df.index[-1].date()}</span>',
            unsafe_allow_html=True)
st.markdown('<div class="note">Filtro rápido para timing, filtro lento para permiso y salida. La banda (q) la fija la '
            'intención estratégica; la escala (r) se calibra por NIS=1, no por verosimilitud a un paso.</div>',
            unsafe_allow_html=True)

bad_scale = [n for n, dg in (("rápido", df_f), ("lento", ds_s))
             if np.isfinite(dg["nis"]) and abs(dg["nis"] - 1) > 0.3]
if bad_scale:
    st.markdown(f'<div class="warn">Escala fuera de objetivo en el filtro {" y ".join(bad_scale)}: '
                f'NIS rápido {fmt(df_f["nis"])}, lento {fmt(ds_s["nis"])}. Activa la calibración por NIS para '
                f'que la banda ±2σ vuelva a cubrir ≈95%.</div>', unsafe_allow_html=True)

flat_days = int((df.index[-1] - S["flat_since"]).days) if S["flat_since"] is not None else 0
cards([
    ("Episodios de régimen", M["episodes"], "btc", "unidad estratégica"),
    ("Intentos / episodio", f'{M["attempts_per_episode"]:.2f}', "blue", f'{M["attempts"]} intentos'),
    ("Acierto por episodio", f'{M["ep_win"]:.1f}%', "good" if M["ep_win"] >= 60 else "bad", "neto de fricción"),
    ("Acierto por intento", f'{M["win_rate"]:.1f}%', "amber", f'pérdida media {M["avg_loss"]:.1f}%'),
    ("Fallo temprano", f'{M["early_rate"]:.1f}%', "good" if M["early_rate"] <= 25 else "bad", f'≤{cfg["early_window"]}d'),
    ("P(≥180d | ≥30d)", f'{100*M["p180_given30"]:.0f}%' if np.isfinite(M["p180_given30"]) else "—",
     "mag", f'KM · {M["censored"]} censuradas'),
    ("Vida mediana episodio", f'{M["ep_median_dur"]}d', "teal", f'por intento {M["median_dur"]}d'),
    ("Give-back episodio", f'{M["ep_giveback"]:.1f}%', "bad" if M["ep_giveback"] > 35 else "good", "desde máximo"),
    ("Captura (mediana)", f'{M["ep_capture"]:.0f}%' if np.isfinite(M["ep_capture"]) else "—", "blue", "run-up≥5%"),
    ("Retorno neto", f'{perf["total"]:.0f}%', "btc", f'CAGR {perf["cagr"]:.1f}%'),
    ("Max DD estrategia", f'{perf["maxdd"]:.1f}%', "bad" if perf["maxdd"] < -40 else "good", f'exposición {perf["exposure"]:.0f}%'),
    ("Permiso activo", f'{M["permission_pct"]:.0f}%', "teal", "ahora: " + ("SÍ" if S["permission_now"] else "NO")),
    ("Estado actual", "EN MERCADO" if S["pos"][-1] else "PLANO", "good" if S["pos"][-1] else "amber",
     f'desde {S["flat_since"].date()} · {flat_days}d' if S["flat_since"] is not None and not S["pos"][-1] else "posición abierta"),
    ("Salidas por motivo", " · ".join(f"{k}:{v}" for k, v in sorted(M["reasons"].items())) or "—", "blue", "estructural / dd / stop"),
])

if preset == "1 año":
    x0 = df.index[-1] - pd.Timedelta(days=365)
elif preset == "5 años":
    x0 = df.index[-1] - pd.Timedelta(days=1825)
elif preset == "Todo":
    x0 = df.index[0]
elif preset == "Personalizado":
    x0, x1 = pd.Timestamp(rng0), pd.Timestamp(rng1)
else:
    x0 = df.index[-1] - pd.Timedelta(days=1095)
if preset != "Personalizado":
    x1 = df.index[-1]
x0, x1 = max(x0, df.index[0]), min(x1, df.index[-1])
if x1 <= x0:
    x0, x1 = df.index[0], df.index[-1]
mask = (df.index >= x0) & (df.index <= x1)
dv, Lv = df.loc[mask], L.loc[mask]
price_src = (dv.resample("W").agg({"o": "first", "h": "max", "l": "min", "c": "last"}).dropna()
             if view == "Semanal + señales" else dv)
if price_src.empty:
    price_src = dv

lvl_s = np.exp(Lv.lvl_s.values)
lvl_f = np.exp(Lv.lvl_f.values)
bhi = np.exp(Lv.lvl_s.values + Lv.band_s.values)
blo = np.exp(Lv.lvl_s.values - Lv.band_s.values)
pool = [price_src.h.values, price_src.l.values, lvl_s, bhi, blo]
if regime_on:
    pool.append(Lv.sma200.dropna().values)
y = np.concatenate([np.asarray(a, float) for a in pool if len(a)])
y = y[np.isfinite(y) & (y > 0)]
if y.size == 0:
    y = np.array([1.0, 2.0])
pad = (y.max() - y.min()) * 0.06
ylo, yhi = max(y.min() - pad, 1e-6), y.max() + pad
use_log = yhi / ylo > 25
yrange = [np.log10(ylo), np.log10(yhi)] if use_log else [ylo, yhi]

fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035,
                    row_heights=[0.56, 0.19, 0.25],
                    subplot_titles=("Precio · nivel lento · banda ±2σ · permiso · entradas/salidas",
                                    "Pendiente rápida (timing) y lenta (régimen) · %/día",
                                    "Persistencia del filtro lento: permiso y salida"))


def spans(flags, idx):
    if len(idx) == 0:
        return []
    v = np.asarray(flags, dtype=int)
    e = np.diff(np.concatenate([[0], v, [0]]))
    return [(idx[a], idx[min(b, len(idx) - 1)])
            for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0] - 1)]


for a, b in spans(Lv.permission.values, Lv.index):
    fig.add_vrect(x0=a, x1=b, fillcolor="rgba(163,230,53,0.07)", line_width=0, layer="below", row=1, col=1)
pv = pd.Series(S["pos"], index=df.index).loc[mask].values
for a, b in spans(pv, Lv.index):
    fig.add_vrect(x0=a, x1=b, fillcolor="rgba(56,189,248,0.12)", line_width=0, layer="below", row=1, col=1)

if view == "Solo señales (limpia)":
    fig.add_trace(go.Scatter(x=dv.index, y=dv.c, name="Close", mode="lines",
                             line=dict(color="#5b6478", width=1.2)), row=1, col=1)
else:
    fig.add_trace(go.Candlestick(x=price_src.index, open=price_src.o, high=price_src.h,
                                 low=price_src.l, close=price_src.c, name="BTC/USD",
                                 increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                                 increasing_fillcolor="rgba(34,197,94,.5)",
                                 decreasing_fillcolor="rgba(239,68,68,.5)"), row=1, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=bhi, line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=blo, name="Banda ±2σ (lento)", fill="tonexty",
                         fillcolor="rgba(247,147,26,.16)", line=dict(width=0), hoverinfo="skip"), row=1, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=lvl_f, name="Nivel rápido",
                         line=dict(color="#e879f9", width=1.1), opacity=.75), row=1, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=lvl_s, name="Nivel lento",
                         line=dict(color="#f7931a", width=2.8)), row=1, col=1)
if regime_on:
    fig.add_trace(go.Scatter(x=Lv.index, y=Lv.sma200, name="SMA200",
                             line=dict(color="#38bdf8", width=1.5, dash="dot")), row=1, col=1)

trv = [t for t in S["trades"] if x0 <= t["entry"] <= x1]
if trv and (stop_on or dd_on):
    sx, sy, dx, dy = [], [], [], []
    for t in trv:
        end = t["exit"] if t["exit"] is not None else df.index[-1]
        if stop_on:
            sx += [t["entry"], end, None]; sy += [t["ep"] * (1 - stop_pct)] * 2 + [None]
        if dd_on:
            sub = df.loc[t["entry"]:end, "c"]
            dx += list(sub.index) + [None]
            dy += list((sub.cummax() * (1 - dd_pct)).values) + [None]
    if sx:
        fig.add_trace(go.Scatter(x=sx, y=sy, name=f"Stop inicial {stop_pct*100:.0f}%", mode="lines",
                                 line=dict(color="#ef4444", width=1.3, dash="dash"), opacity=.85), row=1, col=1)
    if dx:
        fig.add_trace(go.Scatter(x=dx, y=dy, name=f"DD máx {dd_pct*100:.0f}%", mode="lines",
                                 line=dict(color="#fbbf24", width=1.2, dash="dot"), opacity=.85), row=1, col=1)

exi = [t for t in S["trades"] if not t["open"] and t["exit"] is not None and x0 <= t["exit"] <= x1]
msz = 17 if view == "Solo señales (limpia)" else 13
fig.add_trace(go.Scatter(x=[t["entry"] for t in trv], y=[t["ep"] for t in trv], mode="markers+text",
                         name="ENTRADA", text=[f"E{i+1}" for i in range(len(trv))],
                         textposition="bottom center", textfont=dict(color="#a3e635", size=11),
                         marker=dict(symbol="triangle-up", size=msz, color="#a3e635",
                                     line=dict(color="#0b0e14", width=1.5)),
                         hovertemplate="ENTRADA %{x|%Y-%m-%d}<br>$%{y:,.0f}<extra></extra>"), row=1, col=1)
fig.add_trace(go.Scatter(x=[t["exit"] for t in exi], y=[t["xp"] for t in exi], mode="markers+text",
                         name="SALIDA", text=[t["reason"].replace("_", " ") for t in exi],
                         textposition="top center", textfont=dict(color="#ef4444", size=10),
                         marker=dict(symbol="triangle-down", size=msz, color="#ef4444",
                                     line=dict(color="#0b0e14", width=1.5)),
                         hovertemplate="SALIDA %{x|%Y-%m-%d}<br>$%{y:,.0f}<br>%{text}<extra></extra>"), row=1, col=1)

fig.add_trace(go.Scatter(x=Lv.index, y=Lv.slp_f * 100, name="Pendiente rápida",
                         line=dict(color="#e879f9", width=1.4)), row=2, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=Lv.slp_s * 100, name="Pendiente lenta",
                         line=dict(color="#2dd4bf", width=2.6)), row=2, col=1)
fig.add_hline(y=slope_thr * 100, line_dash="dash", line_color="rgba(232,121,249,.5)", row=2, col=1)
fig.add_hline(y=0, line_color="#5b6478", line_width=1, row=2, col=1)

fig.add_trace(go.Scatter(x=Lv.index, y=Lv.pers_perm, name="Persistencia permiso",
                         line=dict(color="#a3e635", width=2.4)), row=3, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=Lv.pers_exit, name="Persistencia salida",
                         line=dict(color="#fbbf24", width=1.8)), row=3, col=1)
fig.add_hline(y=regime_pers, line_dash="dash", line_color="#a3e635",
              annotation_text="permiso", annotation_position="right", row=3, col=1)
fig.add_hline(y=exit_pers, line_dash="dash", line_color="#ef4444",
              annotation_text="salida", annotation_position="right", row=3, col=1)
fig.update_yaxes(range=[0, 1], row=3, col=1)

if S["flat_since"] is not None and not S["pos"][-1] and x0 <= S["flat_since"] <= x1:
    fig.add_vline(x=S["flat_since"], line_color="#fbbf24", line_dash="dot", row=1, col=1)
    fig.add_annotation(x=S["flat_since"], y=0.98, yref="y domain", row=1, col=1,
                       text=f"plano desde {S['flat_since'].date()} · {flat_days}d",
                       showarrow=False, font=dict(color="#fbbf24", size=11),
                       bgcolor="rgba(21,26,36,.85)", borderpad=4, xanchor="left")

fig.update_xaxes(range=[x0, x1], rangeslider_visible=False, showgrid=True, gridcolor="#1b2130")
fig.update_yaxes(range=yrange, type="log" if use_log else "linear",
                 showgrid=True, gridcolor="#1b2130", row=1, col=1)
fig.update_yaxes(showgrid=True, gridcolor="#1b2130", row=2, col=1)
fig.update_yaxes(showgrid=True, gridcolor="#1b2130", row=3, col=1)
fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0e14", plot_bgcolor="#10141d",
                  height=790, margin=dict(l=8, r=8, t=42, b=8), dragmode="pan",
                  legend=dict(orientation="h", y=1.045, x=0, font=dict(size=10)),
                  hovermode="x unified", uirevision=f"{preset}|{x0}|{x1}|{view}")
for ann in fig.layout.annotations:
    if ann.font.size is None:
        ann.font.size = 11
    ann.font.color = "#8b94a7"
st.plotly_chart(fig, use_container_width=True,
                config={"scrollZoom": True, "displaylogo": False, "responsive": True,
                        "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
st.markdown('<div class="note">Rueda = zoom · arrastrar = desplazar · doble clic = reencuadrar · el selector de rango '
            'reencuadra y autoescala Y. Verde tenue = permiso activo; azul = en mercado; '
            'ámbar punteado = DD máximo; rojo discontinuo = stop inicial.</div>', unsafe_allow_html=True)

st.subheader("Diagnósticos por filtro")
f1, f2 = st.columns(2)
with f1:
    st.caption(f"Filtro RÁPIDO · q nivel {q_mu_f:.4f} · q pendiente {q_beta_f:.5f} · "
               f"r efectiva {F['r_f']:.2f}" + (" (calibrada por NIS)" if auto_f else " (manual)"))
    cards([
        ("NIS (≈1)", fmt(df_f["nis"]), "good" if abs(df_f["nis"] - 1) < .25 else "bad", "escala"),
        ("Cobertura ±2σ", fmt(df_f["coverage"], ".1f") + "%", "good" if abs(df_f["coverage"] - 95) < 5 else "bad", "media"),
        ("ACF(1)", fmt(df_f["acf1"]), "good" if abs(df_f["acf1"]) < .15 else "bad", "blancura"),
        ("Ljung–Box p", fmt(df_f["lbP"], ".3f"), "good" if df_f["lbP"] > .05 else "bad", "Q(10)"),
        ("Cobertura vol alta", fmt(df_f["cov_high"], ".1f") + "%", "amber", "tercil superior"),
        ("Obs. atenuadas", fmt(df_f["downweighted"], ".1f") + "%", "teal", "peso <0.9"),
    ])
with f2:
    st.caption(f"Filtro LENTO · q nivel {q_mu_s:.4f} · q pendiente {q_beta_s:.6f} · "
               f"r efectiva {F['r_s']:.2f}" + (" (calibrada por NIS)" if auto_s else " (manual)"))
    cards([
        ("NIS (≈1)", fmt(ds_s["nis"]), "good" if abs(ds_s["nis"] - 1) < .25 else "bad", "escala"),
        ("Cobertura ±2σ", fmt(ds_s["coverage"], ".1f") + "%", "good" if abs(ds_s["coverage"] - 95) < 5 else "bad", "media"),
        ("ACF(1)", fmt(ds_s["acf1"]), "good" if abs(ds_s["acf1"]) < .15 else "bad", "blancura"),
        ("Ljung–Box p", fmt(ds_s["lbP"], ".3f"), "good" if ds_s["lbP"] > .05 else "bad", "Q(10)"),
        ("Cobertura vol alta", fmt(ds_s["cov_high"], ".1f") + "%", "amber", "tercil superior"),
        ("Obs. atenuadas", fmt(ds_s["downweighted"], ".1f") + "%", "teal", "peso <0.9"),
    ])

c1, c2 = st.columns([1, 1.35])
with c1:
    st.subheader("Supervivencia y hazard")
    st.line_chart(pd.DataFrame({"Supervivencia KM": km["survival"], "Hazard mensual": km["hazard"]},
                               index=[f"m{m}" for m in km["months"]]),
                  height=230, color=["#2dd4bf", "#ef4444"])
    st.caption(f"Kaplan–Meier con censura a la derecha · {km['n']} intentos · {km['censored']} censurados.")
with c2:
    st.subheader(f"Episodios de régimen · {len(S['episodes'])}")
    edf = pd.DataFrame()
    if S["episodes"]:
        edf = pd.DataFrame([dict(Inicio=e["start"].date(), Fin=e["end"].date() if e["end"] is not None else "—",
                                 Intentos=e["attempts"], Días=e["dur"],
                                 **{"Neto %": round(e["net"], 1), "Give-back %": round(e["giveback"], 1),
                                    "Captura %": round(e["capture"], 1) if np.isfinite(e["capture"]) else None,
                                    "Estado": "abierto" if e["open"] else "cerrado"}) for e in S["episodes"]])
        st.dataframe(edf, use_container_width=True, height=210, hide_index=True)
    st.subheader(f"Intentos · {len(S['trades'])}")
    tdf = pd.DataFrame()
    if S["trades"]:
        tdf = pd.DataFrame([dict(Entrada=t["entry"].date(), Salida=t["exit"].date() if t["exit"] is not None else "—",
                                 **{"Bruto %": round(t["gross"], 1), "Neto %": round(t["net"], 1),
                                    "Días": t["dur"], "Give-back %": round(t["giveback"], 1),
                                    "Motivo": t["reason"], "Estado": "abierta" if t["open"] else "cerrada"})
                            for t in S["trades"]])
        st.dataframe(tdf, use_container_width=True, height=260, hide_index=True)
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Intentos CSV", tdf.to_csv(index=False), "intentos.csv", "text/csv")
    d2.download_button("⬇ Episodios CSV", edf.to_csv(index=False), "episodios.csv", "text/csv")
    d3.download_button("⬇ Config JSON",
                       json.dumps({**cfg, "r_f_efectiva": F["r_f"], "r_s_efectiva": F["r_s"]},
                                  indent=2, default=str), "config.json", "application/json")

st.subheader("Benchmarks (misma ventana y fricción)")
bdf = bench.copy()
bdf.loc[len(bdf)] = dict(name="Sistema (dos escalas)", **perf)
bdf = bdf.rename(columns={"name": "Estrategia", "total": "Retorno %", "cagr": "CAGR %",
                          "maxdd": "Max DD %", "exposure": "Exposición %"}).round(2)
st.dataframe(bdf, use_container_width=True, hide_index=True)
st.caption("Datos 100% reales (Bitstamp, velas cerradas). Banda fijada por intención estratégica; escala calibrada "
           "por NIS=1. Stop intrabar gap-aware. Captura acotada con run-up≥5%. ~4 ciclos: exploración, "
           "no garantía estadística. La app no opera en mercado.")
