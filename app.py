"""Kalman Trend-Persistence Lab — permiso lento, entrada en retroceso, salida estructural corta."""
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


st.title("₿ Kalman Trend-Persistence Lab")


@st.cache_data(ttl=3600, show_spinner="Descargando velas diarias cerradas reales de Bitstamp…")
def load_real():
    return E.fetch_bitstamp()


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
    st.divider(); st.header("1 · Estimador")
    q_mu = st.slider("q nivel", *E.BOUNDS["q_mu"], d["q_mu"], 0.0005, format="%.4f")
    q_beta = st.slider("q pendiente", *E.BOUNDS["q_beta"], d["q_beta"], 0.00005, format="%.5f")
    r_sc = st.slider("r · escala ruido", *E.BOUNDS["r"], d["r"], 0.1)
    vol_mode = st.selectbox("Volatilidad para R", ["yang_zhang", "ewma", "atr_rel"],
                            format_func=lambda s: {"yang_zhang": "Yang–Zhang (OHLC)", "ewma": "EWMA λ",
                                                   "atr_rel": "ATR relativo"}[s])
    vol_window = st.slider("Ventana volatilidad", 5, 60, d["vol_window"])
    ewma_lambda = st.slider("λ EWMA", 0.85, 0.99, d["ewma_lambda"], 0.01)
    robust_dof = st.slider("Robustez (ν Student-t, 0=gaussiano)", 0.0, 20.0, d["robust_dof"], 0.5)

    st.header("2 · Permiso (escala lenta)")
    perm_window = st.slider("Ventana persistencia permiso", 180, 540, d["perm_window"], 20)
    regime_pers = st.slider("Persistencia mínima permiso", 0.45, 0.90, d["regime_pers"], 0.01)
    regime_on = st.checkbox("Régimen SMA200 creciente", True)
    adx_on = st.checkbox("Filtro ADX", False)
    adx_min = st.slider("ADX mínimo", 10, 40, d["adx_min"])

    st.header("3 · Entrada en retroceso")
    pb_lookback = st.slider("Ventana del máximo previo", 10, 120, d["pb_lookback"], 5)
    pb_min = st.slider("Retroceso mínimo (%)", 0.0, 10.0, 3.0, 0.5) / 100
    pb_max = st.slider("Retroceso máximo (%)", 4.0, 30.0, 14.0, 0.5) / 100
    slope_thr = st.slider("Pendiente diaria mínima (%/día)", 0.0, 0.40, 0.05, 0.01) / 100
    confirm = st.slider("Confirmación (barras)", 1, 10, d["confirm"])
    cooldown = st.slider("Cooldown reentrada (barras)", 0, 120, d["cooldown"], 5)

    st.header("4 · Salida estructural")
    exit_window = st.slider("Ventana estructural de salida", 30, 240, d["exit_window"], 10)
    exit_pers = st.slider("Persistencia mínima de salida", 0.25, 0.70, d["exit_pers"], 0.01)
    exit_bars = st.slider("Barras de debilitamiento", 1, 30, d["exit_bars"])
    regime_exit = st.checkbox("Régimen roto también debilita", True)

    st.header("5 · Redes de riesgo")
    stop_on = st.checkbox("Stop inicial fijo", True)
    stop_pct = st.slider("Stop inicial (%)", 3, 20, 10) / 100
    stop_intrabar = st.checkbox("Disparo intrabar (relleno realista)", True)
    dd_on = st.checkbox("Drawdown máximo", True)
    dd_pct = st.slider("DD máximo (%)", 15, 40, 25) / 100
    trail_on = st.checkbox("Trailing ATR", False)
    trail_mult = st.slider("Trailing × ATR", 1.0, 8.0, d["trail_mult"], 0.5)

    st.header("Fricción y vista")
    commission = st.slider("Comisión por lado (%)", 0.0, 0.5, 0.10, 0.01) / 100
    slippage = st.slider("Slippage por lado (%)", 0.0, 0.5, 0.05, 0.01) / 100
    view = st.selectbox("Vista", ["Velas + señales", "Solo señales (limpia)", "Semanal + señales"])
    preset = st.selectbox("Rango", ["3 años", "1 año", "5 años", "Todo", "Personalizado"], index=0)
    if preset == "Personalizado":
        a, b = st.columns(2)
        rng0 = a.date_input("Desde", df.index[max(0, len(df) - 1095)].date())
        rng1 = b.date_input("Hasta", df.index[-1].date())
    if st.button("⚙ MLE (referencia de escala)"):
        st.session_state.mle = E.mle_reference(df, E.volatility(df, {**d, "vol_mode": vol_mode,
                                                                    "vol_window": vol_window,
                                                                    "ewma_lambda": ewma_lambda}), {**d})
    if st.button("↺ Reset parámetros"):
        for kk in list(st.session_state.keys()):
            if kk != "mle":
                del st.session_state[kk]
        st.rerun()

cfg = dict(E.DEFAULTS)
cfg.update(q_mu=q_mu, q_beta=q_beta, r=r_sc, vol_mode=vol_mode, vol_window=vol_window,
           ewma_lambda=ewma_lambda, robust_dof=robust_dof, perm_window=perm_window,
           regime_pers=regime_pers, exit_window=exit_window, exit_pers=exit_pers,
           pb_lookback=pb_lookback, pb_min=pb_min, pb_max=pb_max, slope_thr=slope_thr,
           confirm=confirm, cooldown=cooldown, exit_bars=exit_bars, regime_exit=regime_exit,
           stop_on=stop_on, stop_pct=stop_pct, stop_intrabar=stop_intrabar,
           dd_on=dd_on, dd_pct=dd_pct, trail_on=trail_on, trail_mult=trail_mult,
           regime_on=regime_on, adx_on=adx_on, adx_min=adx_min,
           commission=commission, slippage=slippage)

sigma = E.volatility(df, cfg)
k = E.robust_kalman(df, sigma, cfg)
diag = E.diagnostics(k, sigma)
L = E.layers(df, k, cfg)
S = E.run_system(df, L, cfg)
km = E.km_hazard(S["trades"])
M = E.signal_metrics(S["trades"], S["episodes"], km, L, S["start"])
cost = commission + slippage
eq = E.equity_from_pos(S["pos"], df.c.values, cost)
perf = E.perf_stats(eq[S["start"]:], df.index[S["start"]:], S["pos"][S["start"]:])
bench = E.benchmarks(df, S["start"], cost)

st.markdown(f'<span class="badge"><i></i>LIVE Bitstamp · {len(df)} velas diarias cerradas · última {df.index[-1].date()}</span>',
            unsafe_allow_html=True)
st.markdown('<div class="note">Permiso lento (persistencia + régimen) → entrada en retroceso con reanudación → '
            'salida por debilitamiento estructural en ventana corta. Stop inicial intrabar y drawdown máximo como redes. '
            'Sin gate de t-stat.</div>', unsafe_allow_html=True)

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
    ("Captura (mediana)", f'{M["ep_capture"]:.0f}%' if np.isfinite(M["ep_capture"]) else "—", "blue", "acotada, run-up≥5%"),
    ("Retorno neto", f'{perf["total"]:.0f}%', "btc", f'CAGR {perf["cagr"]:.1f}%'),
    ("Max DD estrategia", f'{perf["maxdd"]:.1f}%', "bad" if perf["maxdd"] < -40 else "good", f'exposición {perf["exposure"]:.0f}%'),
    ("Permiso activo", f'{M["permission_pct"]:.0f}%', "teal", "ahora: " + ("SÍ" if S["permission_now"] else "NO")),
    ("Estado actual", "EN MERCADO" if S["pos"][-1] else "PLANO", "good" if S["pos"][-1] else "amber",
     f'desde {S["flat_since"].date()} · {flat_days}d' if S["flat_since"] is not None and not S["pos"][-1] else "posición abierta"),
    ("ACF(1) innovaciones", f'{diag["acf1"]:.2f}', "bad" if abs(diag["acf1"]) > .15 else "good", f'inflación teórica ×{diag["inflation"]:.2f}'),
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

lvl_px = np.exp(Lv.lvl.values)
bhi = np.exp(Lv.lvl.values + Lv.band.values)
blo = np.exp(Lv.lvl.values - Lv.band.values)
pool = [price_src.h.values, price_src.l.values, lvl_px, bhi, blo]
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
                    subplot_titles=("Precio · nivel Kalman · banda ±2σ · permiso · entradas/salidas",
                                    "Pendiente diaria y pendiente estructural (%/día)",
                                    "Persistencia: permiso (lenta) y salida (corta)"))


def spans(flags, idx):
    v = np.asarray(flags, dtype=int)
    e = np.diff(np.concatenate([[0], v, [0]]))
    return [(idx[a], idx[min(b, len(idx) - 1)])
            for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0] - 1)]


for a, b in spans(Lv.permission.values, Lv.index):
    fig.add_vrect(x0=a, x1=b, fillcolor="rgba(163,230,53,0.07)", line_width=0, layer="below", row=1, col=1)
pv = pd.Series(S["pos"], index=df.index).loc[mask].values
for a, b in spans(pv, Lv.index):
    fig.add_vrect(x0=a, x1=b, fillcolor="rgba(56,189,248,0.10)", line_width=0, layer="below", row=1, col=1)

if view == "Solo señales (limpia)":
    fig.add_trace(go.Scatter(x=dv.index, y=dv.c, name="Close", mode="lines",
                             line=dict(color="#5b6478", width=1.2)), row=1, col=1)
else:
    fig.add_trace(go.Candlestick(x=price_src.index, open=price_src.o, high=price_src.h,
                                 low=price_src.l, close=price_src.c, name="BTC/USD",
                                 increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                                 increasing_fillcolor="rgba(34,197,94,.55)",
                                 decreasing_fillcolor="rgba(239,68,68,.55)"), row=1, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=bhi, line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=blo, name="Banda ±2σ", fill="tonexty",
                         fillcolor="rgba(247,147,26,.16)", line=dict(width=0), hoverinfo="skip"), row=1, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=lvl_px, name="Nivel Kalman",
                         line=dict(color="#f7931a", width=2.6)), row=1, col=1)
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
            run = sub.cummax() * (1 - dd_pct)
            dx += list(sub.index) + [None]; dy += list(run.values) + [None]
    if sx:
        fig.add_trace(go.Scatter(x=sx, y=sy, name=f"Stop inicial {stop_pct*100:.0f}%", mode="lines",
                                 line=dict(color="#ef4444", width=1.3, dash="dash"), opacity=.8), row=1, col=1)
    if dx:
        fig.add_trace(go.Scatter(x=dx, y=dy, name=f"DD máx {dd_pct*100:.0f}%", mode="lines",
                                 line=dict(color="#fbbf24", width=1.2, dash="dot"), opacity=.8), row=1, col=1)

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

fig.add_trace(go.Scatter(x=Lv.index, y=Lv.slp * 100, name="Pendiente diaria",
                         line=dict(color="#e879f9", width=1.5)), row=2, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=Lv.slow_slope * 100, name="Pendiente estructural",
                         line=dict(color="#2dd4bf", width=2.2)), row=2, col=1)
fig.add_hline(y=slope_thr * 100, line_dash="dash", line_color="rgba(232,121,249,.5)", row=2, col=1)
fig.add_hline(y=0, line_color="#5b6478", line_width=1, row=2, col=1)

fig.add_trace(go.Scatter(x=Lv.index, y=Lv.pers_slow, name="Persistencia permiso",
                         line=dict(color="#a3e635", width=2.2)), row=3, col=1)
fig.add_trace(go.Scatter(x=Lv.index, y=Lv.pers_exit, name="Persistencia salida",
                         line=dict(color="#fbbf24", width=1.8)), row=3, col=1)
fig.add_hline(y=regime_pers, line_dash="dash", line_color="#a3e635",
              annotation_text="permiso", annotation_position="right", row=3, col=1)
fig.add_hline(y=exit_pers, line_dash="dash", line_color="#ef4444",
              annotation_text="salida", annotation_position="right", row=3, col=1)
fig.update_yaxes(range=[0, 1], row=3, col=1)

if S["flat_since"] is not None and not S["pos"][-1] and x0 <= S["flat_since"] <= x1:
    fig.add_vline(x=S["flat_since"], line_color="#fbbf24", line_dash="dot", row=1, col=1)
    fig.add_annotation(x=S["flat_since"], y=yhi, yref="y", row=1, col=1,
                       text=f"plano desde {S['flat_since'].date()} · {flat_days}d",
                       showarrow=False, font=dict(color="#fbbf24", size=11),
                       bgcolor="rgba(21,26,36,.85)", borderpad=4, xanchor="left")

fig.update_xaxes(range=[x0, x1], rangeslider_visible=False, showgrid=True, gridcolor="#1b2130")
fig.update_yaxes(range=yrange, type="log" if use_log else "linear",
                 showgrid=True, gridcolor="#1b2130", row=1, col=1)
fig.update_yaxes(showgrid=True, gridcolor="#1b2130", row=2, col=1)
fig.update_yaxes(showgrid=True, gridcolor="#1b2130", row=3, col=1)
fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0e14", plot_bgcolor="#10141d",
                  height=780, margin=dict(l=8, r=8, t=42, b=8), dragmode="pan",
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
            'reencuadra y autoescala Y. Verde tenue = permiso activo; azul tenue = en mercado; '
            'línea ámbar punteada = DD máximo; roja discontinua = stop inicial.</div>', unsafe_allow_html=True)

c1, c2 = st.columns([1, 1.35])
with c1:
    st.subheader("Supervivencia y hazard")
    st.line_chart(pd.DataFrame({"Supervivencia KM": km["survival"], "Hazard mensual": km["hazard"]},
                               index=[f"m{m}" for m in km["months"]]),
                  height=230, color=["#2dd4bf", "#ef4444"])
    st.caption(f"Kaplan–Meier con censura a la derecha · {km['n']} intentos · {km['censored']} censurados.")
    st.subheader("Diagnósticos del filtro")
    cards([
        ("NIS (≈1)", f'{diag["nis"]:.2f}', "good" if abs(diag["nis"] - 1) < .25 else "bad", "escala"),
        ("Cobertura ±2σ", f'{diag["coverage"]:.1f}%', "good" if abs(diag["coverage"] - 95) < 4 else "bad", "media"),
        ("Cobertura vol baja", f'{diag["cov_low"]:.1f}%', "blue", "tercil inferior"),
        ("Cobertura vol alta", f'{diag["cov_high"]:.1f}%', "amber", "tercil superior"),
        ("Ljung–Box p", f'{diag["lbP"]:.3f}', "good" if diag["lbP"] > .05 else "bad", "blancura"),
        ("Obs. atenuadas", f'{diag["downweighted"]:.1f}%', "teal", "peso robusto <0.9"),
    ])
    if "mle" in st.session_state:
        m = st.session_state.mle
        st.caption(f'MLE referencia (no operativa): {m["q_mu"]:.4f} / {m["q_beta"]:.5f} / {m["r"]:.2f} · '
                   f'logL {m["logL"]:.0f}. Aplicado: {q_mu:.4f} / {q_beta:.5f} / {r_sc:.2f}.')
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
    d3.download_button("⬇ Config JSON", json.dumps(cfg, indent=2, default=str), "config.json", "application/json")

st.subheader("Benchmarks (misma ventana y fricción)")
bdf = bench.copy()
bdf.loc[len(bdf)] = dict(name="Sistema (permiso + retroceso)", **perf)
bdf = bdf.rename(columns={"name": "Estrategia", "total": "Retorno %", "cagr": "CAGR %",
                          "maxdd": "Max DD %", "exposure": "Exposición %"}).round(2)
st.dataframe(bdf, use_container_width=True, hide_index=True)
st.caption("Datos 100% reales (Bitstamp, velas cerradas). Stop inicial con disparo intrabar y relleno gap-aware. "
           "Captura acotada y calculada solo con run-up ≥5%. ~4 ciclos: exploración, no garantía estadística. "
           "La app no opera en mercado.")
