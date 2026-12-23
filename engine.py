"""
Motor cuantitativo — Kalman Trend-Persistence Lab
Capa 1 (estimador): Kalman robusto [nivel, pendiente] en log-precio, R_t con volatilidad Yang-Zhang/EWMA.
Capa 2 (régimen):   persistencia de ventana larga (fracción de días con pendiente>0) + régimen SMA200/ADX.
Capa 3 (decisión):  entrada con histéresis exigente; salida ESTRUCTURAL por debilitamiento de persistencia.
                    Redes opcionales: stop inicial fijo, trailing ATR, DD máximo.
MLE es referencia de escala de ruido, nunca configuración operativa.
Datos: exclusivamente velas diarias cerradas reales de Bitstamp. Sin datos sintéticos.
"""
from __future__ import annotations
import datetime as dt
import numpy as np
import pandas as pd
import requests

WARMUP = 60
BOUNDS = {"q_mu": (1e-4, 0.05), "q_beta": (1e-5, 0.01), "r": (0.2, 5.0)}
DEFAULTS = dict(
    q_mu=0.005, q_beta=0.0003, r=1.0,
    vol_mode="yang_zhang", vol_window=20, ewma_lambda=0.94, robust_dof=4.0,
    pers_window=360, entry_pers=0.65, perm_pers=0.60,
    slope_thr=0.0015, tstat_min=1.5, confirm=10,
    exit_bars=5, cooldown=20, regime_exit=True,
    stop_on=True, stop_pct=0.10,
    trail_on=False, trail_mult=5.0,
    dd_on=False, dd_pct=0.25,
    regime_on=True, adx_on=False, adx_min=25,
    commission=0.001, slippage=0.0005,
    episode_gap=120, early_window=60,
)


def fetch_bitstamp(pages: int = 10) -> pd.DataFrame:
    out, end = [], int(dt.datetime.now(dt.timezone.utc).timestamp())
    for _ in range(pages):
        resp = requests.get(
            "https://www.bitstamp.net/api/v2/ohlc/btcusd/",
            params=dict(step=86400, limit=1000, exclude_current_candle="true", end=end),
            headers={"User-Agent": "kalman-lab/2.0"}, timeout=25,
        )
        resp.raise_for_status()
        rows = resp.json()["data"]["ohlc"]
        if not rows:
            break
        out += [dict(t=int(x["timestamp"]), o=float(x["open"]), h=float(x["high"]),
                     l=float(x["low"]), c=float(x["close"])) for x in rows]
        end = int(rows[0]["timestamp"]) - 1
        if len(rows) < 1000:
            break
    if len(out) < 400:
        raise RuntimeError("Bitstamp no devolvió suficientes velas diarias cerradas reales")
    df = pd.DataFrame(out).drop_duplicates("t").sort_values("t")
    df["date"] = pd.to_datetime(df.t, unit="s", utc=True).dt.tz_localize(None)
    return df.set_index("date")[["o", "h", "l", "c"]]


def atr_wilder(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df.c.shift(1)
    tr = pd.concat([df.h - df.l, (df.h - pc).abs(), (df.l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def vol_yang_zhang(df: pd.DataFrame, n: int = 20) -> pd.Series:
    pc = df.c.shift(1)
    ro = np.log(df.o / pc)
    rc = np.log(df.c / pc)
    rs = (np.log(df.h / df.c) * np.log(df.h / df.o)
          + np.log(df.l / df.c) * np.log(df.l / df.o))
    vo = ro.rolling(n).var(ddof=1)
    vc = rc.rolling(n).var(ddof=1)
    vrs = rs.rolling(n).mean()
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    var = vo + k * vc + (1 - k) * vrs
    return np.sqrt(var.clip(lower=1e-12))


def vol_ewma(df: pd.DataFrame, lam: float = 0.94) -> pd.Series:
    r = np.log(df.c / df.c.shift(1))
    var = (r * r).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var.clip(lower=1e-12))


def volatility(df: pd.DataFrame, cfg: dict) -> pd.Series:
    if cfg["vol_mode"] == "ewma":
        s = vol_ewma(df, cfg["ewma_lambda"])
    elif cfg["vol_mode"] == "atr_rel":
        s = atr_wilder(df) / df.c
    else:
        s = vol_yang_zhang(df, int(cfg["vol_window"]))
    return s.bfill().ffill().fillna(0.03).clip(lower=2e-3)


def robust_kalman(df: pd.DataFrame, sigma: pd.Series, cfg: dict) -> dict:
    z = np.log(df.c.values)
    vol = np.asarray(sigma, dtype=float)
    n = len(z)
    Ql = cfg["q_mu"] ** 2
    Qs = cfg["q_beta"] ** 2
    r = cfg["r"]
    dof = float(cfg["robust_dof"])
    m0, m1 = z[0], 0.0
    p00, p01, p10, p11 = 1.0, 0.0, 0.0, 1e-4
    lvl = np.empty(n); slp = np.empty(n); band = np.empty(n); slpsd = np.empty(n)
    nu = np.empty(n); S = np.empty(n); wt = np.empty(n); logL = 0.0
    for i in range(n):
        if i > 0:
            a, b = m0 + m1, m1
            q00 = p00 + p01 + p10 + p11 + Ql
            q01 = p01 + p11
            q10 = p10 + p11
            q11 = p11 + Qs
            m0, m1, p00, p01, p10, p11 = a, b, q00, q01, q10, q11
        R = max((r * vol[i]) ** 2, 1e-10)
        Sn = p00 + R
        inn = z[i] - m0
        d2 = inn * inn / Sn
        w = (dof + 1.0) / (dof + d2) if dof > 0 else 1.0
        Se = p00 + R / max(w, 1e-6)
        K0, K1 = p00 / Se, p10 / Se
        m0 += K0 * inn
        m1 += K1 * inn
        a00 = p00 - K0 * p00
        a01 = p01 - K0 * p01
        a10 = p10 - K1 * p00
        a11 = p11 - K1 * p01
        p00, p11 = max(a00, 1e-14), max(a11, 1e-16)
        p01 = p10 = 0.5 * (a01 + a10)
        nu[i], S[i], wt[i] = inn, Sn, w
        logL += -0.5 * (np.log(2 * np.pi * Sn) + d2)
        lvl[i], slp[i] = m0, m1
        band[i] = 2 * np.sqrt(p00)
        slpsd[i] = np.sqrt(p11)
    return dict(lvl=lvl, slp=slp, band=band, slpsd=slpsd, nu=nu, S=S, w=wt, logL=float(logL))


def diagnostics(k: dict, sigma: pd.Series, burn: int = WARMUP) -> dict:
    from scipy.stats import chi2
    nu, S = k["nu"][burn:], k["S"][burn:]
    e = nu / np.sqrt(S)
    m = len(e)
    if m < 40:
        return dict(nis=np.nan, coverage=np.nan, acf1=0.0, lbP=np.nan, inflation=1.0,
                    n=m, downweighted=0.0, cov_low=np.nan, cov_high=np.nan)
    nis = float(np.mean(e ** 2))
    inside = np.abs(nu) <= 2 * np.sqrt(S)
    cov = float(inside.mean() * 100)
    ec = e - e.mean()
    vr = float(ec @ ec)
    acf1 = float((ec[1:] @ ec[:-1]) / vr) if vr > 0 else 0.0
    Q = 0.0
    for l in range(1, 11):
        rho = float((ec[l:] @ ec[:-l]) / vr) if vr > 0 else 0.0
        Q += rho * rho / (m - l)
    Q *= m * (m + 2)
    rho = float(np.clip(acf1, -0.9, 0.9))
    infl = float(np.clip(np.sqrt((1 + rho) / (1 - rho)), 1.0, 3.0))
    v = np.asarray(sigma, dtype=float)[burn:]
    q33, q66 = np.nanquantile(v, [1 / 3, 2 / 3])
    lo, hi = v <= q33, v >= q66
    return dict(nis=nis, coverage=cov, acf1=acf1, lbP=float(chi2.sf(Q, 10)), inflation=infl, n=m,
                downweighted=float(np.mean(k["w"][burn:] < 0.9) * 100),
                cov_low=float(inside[lo].mean() * 100) if lo.any() else np.nan,
                cov_high=float(inside[hi].mean() * 100) if hi.any() else np.nan)


def adx_wilder(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df.h.diff()
    dn = -df.l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr_wilder(df, n).replace(0, np.nan)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def regime_layer(df: pd.DataFrame, k: dict, diag: dict, cfg: dict) -> pd.DataFrame:
    W = int(cfg["pers_window"])
    pos_slope = pd.Series((k["slp"] > 0).astype(float), index=df.index)
    pers = pos_slope.rolling(W, min_periods=W).mean()
    slow_slope = pd.Series(k["slp"], index=df.index).rolling(W, min_periods=W).mean()
    sma200 = df.c.rolling(200).mean()
    regime = (df.c > sma200) & (sma200 > sma200.shift(20))
    t_eff = pd.Series(k["slp"] / np.maximum(k["slpsd"], 1e-12), index=df.index) / diag["inflation"]
    return pd.DataFrame(dict(pers=pers, slow_slope=slow_slope, sma200=sma200,
                             regime=regime.fillna(False), adx=adx_wilder(df), t_eff=t_eff,
                             slp=k["slp"], lvl=k["lvl"], band=k["band"]))


def run_system(df: pd.DataFrame, R: pd.DataFrame, sigma: pd.Series, cfg: dict) -> dict:
    c = df.c.values
    n = len(df)
    pers, slp, teff = R.pers.values, R.slp.values, R.t_eff.values
    reg, adx = R.regime.values, R.adx.values
    atr = (atr_wilder(df) if cfg["trail_on"] else pd.Series(np.nan, index=df.index)).values
    start = max(WARMUP, int(cfg["pers_window"]))
    cost = cfg["commission"] + cfg["slippage"]
    pos = np.zeros(n, dtype=int)
    trades = []
    in_pos = False
    eI = 0; peak = 0.0; run = 0; weak = 0; tl = np.nan; stop_px = np.nan; cool = 0

    for i in range(start, n):
        if not np.isfinite(pers[i]):
            continue
        reg_ok = (not cfg["regime_on"]) or bool(reg[i])
        adx_ok = (not cfg["adx_on"]) or (np.isfinite(adx[i]) and adx[i] >= cfg["adx_min"])
        if not in_pos:
            if cool > 0:
                cool -= 1
            gate = (pers[i] >= cfg["entry_pers"] and slp[i] > cfg["slope_thr"]
                    and teff[i] >= cfg["tstat_min"] and reg_ok and adx_ok)
            run = run + 1 if gate else 0
            if run >= cfg["confirm"] and cool == 0:
                in_pos = True; eI = i; peak = c[i]; weak = 0
                stop_px = c[i] * (1 - cfg["stop_pct"])
                tl = (c[i] - cfg["trail_mult"] * atr[i]
                      if cfg["trail_on"] and np.isfinite(atr[i]) else np.nan)
                pos[i] = 1
            continue

        pos[i] = 1
        peak = max(peak, c[i])
        if cfg["trail_on"] and np.isfinite(atr[i]):
            cand = peak - cfg["trail_mult"] * atr[i]
            tl = cand if not np.isfinite(tl) else max(tl, cand)
        wcond = pers[i] < cfg["perm_pers"]
        if cfg["regime_exit"]:
            wcond = wcond or (cfg["regime_on"] and not bool(reg[i]))
        weak = weak + 1 if wcond else 0

        reason = None
        if cfg["stop_on"] and c[i] <= stop_px:
            reason = "stop_inicial"
        elif cfg["dd_on"] and c[i] <= peak * (1 - cfg["dd_pct"]):
            reason = "dd_maximo"
        elif cfg["trail_on"] and np.isfinite(tl) and c[i] < tl:
            reason = "trailing_atr"
        elif weak >= cfg["exit_bars"]:
            reason = "estructural"
        if reason:
            trades.append(_mk(df, eI, i, peak, False, reason, cost, cfg))
            pos[i] = 0
            in_pos = False; run = 0; weak = 0; cool = int(cfg["cooldown"])

    if in_pos:
        trades.append(_mk(df, eI, n - 1, peak, True, "abierta", cost, cfg))
    return dict(trades=trades, episodes=_episodes(df, trades, cfg), pos=pos, start=start)


def _mk(df, eI, xI, peak, is_open, reason, cost, cfg):
    ep, xp = float(df.c.iloc[eI]), float(df.c.iloc[xI])
    gross = xp / ep - 1
    net = (xp * (1 - cost)) / (ep * (1 + cost)) - 1
    dur = int((df.index[xI] - df.index[eI]).days)
    return dict(entry=df.index[eI], exit=None if is_open else df.index[xI],
                eI=eI, xI=xI, ep=ep, xp=xp, peak=float(peak),
                gross=100 * gross, net=100 * net, dur=dur,
                giveback=100 * (peak - xp) / peak if peak > 0 else 0.0,
                open=is_open, reason=reason,
                early=(dur <= cfg["early_window"] and gross < 0))


def _episodes(df, trades, cfg):
    if not trades:
        return []
    gap = pd.Timedelta(days=int(cfg["episode_gap"]))
    groups, cur = [], [trades[0]]
    for t in trades[1:]:
        prev = cur[-1]
        prev_end = prev["exit"] if prev["exit"] is not None else df.index[-1]
        if t["entry"] - prev_end <= gap:
            cur.append(t)
        else:
            groups.append(cur); cur = [t]
    groups.append(cur)
    out = []
    for g in groups:
        first, last = g[0], g[-1]
        peak = max(t["peak"] for t in g)
        eq = 1.0
        for t in g:
            eq *= (1 + t["net"] / 100)
        end_ts = last["exit"] if last["exit"] is not None else df.index[-1]
        run_up = peak / first["ep"] - 1
        realized = last["xp"] / first["ep"] - 1
        capture = (np.log1p(max(realized, -0.99)) / np.log1p(run_up)) if run_up > 0.01 else np.nan
        out.append(dict(start=first["entry"], end=last["exit"], attempts=len(g),
                        dur=int((end_ts - first["entry"]).days), net=100 * (eq - 1),
                        peak=peak, end_px=last["xp"],
                        giveback=100 * (peak - last["xp"]) / peak if peak > 0 else 0.0,
                        capture=100 * capture if np.isfinite(capture) else np.nan,
                        open=last["open"]))
    return out


def km_hazard(trades: list, horizon_months: int = 12) -> dict:
    obs = sorted((t["dur"], 0 if t["open"] else 1) for t in trades)
    if not obs:
        return dict(months=list(range(1, horizon_months + 1)), survival=[1.0] * horizon_months,
                    hazard=[0.0] * horizon_months, p180_given30=np.nan, n=0, censored=0)
    times = sorted({d for d, _ in obs})
    at_risk = len(obs)
    S, surv = 1.0, {}
    for t in times:
        d = sum(1 for dd, ev in obs if dd == t and ev == 1)
        cen = sum(1 for dd, ev in obs if dd == t and ev == 0)
        if d > 0 and at_risk > 0:
            S *= (1 - d / at_risk)
        surv[t] = S
        at_risk -= (d + cen)

    def S_at(x):
        val = 1.0
        for t in times:
            if t <= x:
                val = surv[t]
            else:
                break
        return val

    months = list(range(1, horizon_months + 1))
    hazard = []
    for m in months:
        lo, hi = 30 * (m - 1), 30 * m
        risk = sum(1 for dd, _ in obs if dd >= lo)
        ev = sum(1 for dd, ev in obs if lo <= dd < hi and ev == 1)
        hazard.append(ev / risk if risk else 0.0)
    s30, s180 = S_at(30), S_at(180)
    return dict(months=months, survival=[S_at(30 * m) for m in months], hazard=hazard,
                p180_given30=(s180 / s30 if s30 > 0 else np.nan),
                n=len(obs), censored=sum(1 for _, ev in obs if ev == 0))


def signal_metrics(trades, episodes, km) -> dict:
    cl = [t for t in trades if not t["open"]]
    ep_cl = [e for e in episodes if not e["open"]]
    durs = sorted(t["dur"] for t in cl)
    return dict(
        attempts=len(trades), episodes=len(episodes),
        attempts_per_episode=(len(trades) / len(episodes)) if episodes else 0.0,
        win_rate=100 * sum(t["net"] > 0 for t in cl) / len(cl) if cl else 0.0,
        early_rate=100 * sum(t["early"] for t in cl) / len(cl) if cl else 0.0,
        median_dur=durs[len(durs) // 2] if durs else 0,
        giveback=float(np.mean([t["giveback"] for t in cl])) if cl else 0.0,
        ep_win=100 * sum(e["net"] > 0 for e in ep_cl) / len(ep_cl) if ep_cl else 0.0,
        ep_median_dur=int(np.median([e["dur"] for e in ep_cl])) if ep_cl else 0,
        ep_giveback=float(np.mean([e["giveback"] for e in ep_cl])) if ep_cl else 0.0,
        ep_capture=float(np.nanmean([e["capture"] for e in ep_cl])) if ep_cl else np.nan,
        p180_given30=km["p180_given30"], censored=km["censored"],
    )


def equity_from_pos(pos: np.ndarray, close: np.ndarray, cost: float) -> np.ndarray:
    ret = np.zeros(len(close))
    ret[1:] = close[1:] / close[:-1] - 1
    p = pd.Series(pos).shift(1).fillna(0).values
    turn = np.abs(np.diff(np.concatenate([[0], pos])))
    return np.cumprod(1 + p * ret - turn * cost)


def perf_stats(eq: np.ndarray, dates, pos: np.ndarray) -> dict:
    if len(eq) < 2:
        return dict(total=0.0, cagr=0.0, maxdd=0.0, exposure=0.0)
    yrs = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    peak = np.maximum.accumulate(eq)
    return dict(total=100 * (eq[-1] - 1), cagr=100 * (eq[-1] ** (1 / yrs) - 1),
                maxdd=100 * float((eq / peak - 1).min()), exposure=100 * float(np.mean(pos)))


def benchmarks(df: pd.DataFrame, start: int, cost: float) -> pd.DataFrame:
    sma200 = df.c.rolling(200).mean()
    sma210 = df.c.rolling(210).mean()
    mom = df.c / df.c.shift(252) - 1
    d = df.iloc[start:]
    c = d.c.values
    specs = [
        ("Buy & Hold", np.ones(len(d), dtype=int)),
        ("Timing SMA200", (d.c > sma200.iloc[start:]).fillna(False).astype(int).values),
        ("Timing SMA 10M", (d.c > sma210.iloc[start:]).fillna(False).astype(int).values),
        ("TSMOM 12M", (mom.iloc[start:] > 0).fillna(False).astype(int).values),
    ]
    rows = []
    for name, p in specs:
        eq = equity_from_pos(p, c, cost)
        rows.append(dict(name=name, **perf_stats(eq, d.index, p)))
    return pd.DataFrame(rows)


def mle_reference(df: pd.DataFrame, sigma: pd.Series, cfg: dict, n_starts: int = 4) -> dict:
    from scipy.optimize import minimize
    sub = df.iloc[WARMUP:]
    sv = pd.Series(np.asarray(sigma, dtype=float)[WARMUP:], index=sub.index)
    base = dict(cfg)
    base["robust_dof"] = 0.0

    def negll(lp):
        qm, qb, rr = np.exp(lp)
        if not (BOUNDS["q_mu"][0] < qm < BOUNDS["q_mu"][1]
                and BOUNDS["q_beta"][0] < qb < BOUNDS["q_beta"][1]
                and BOUNDS["r"][0] < rr < BOUNDS["r"][1]):
            return 1e12
        c = dict(base); c.update(q_mu=qm, q_beta=qb, r=rr)
        return -robust_kalman(sub, sv, c)["logL"]

    starts = [(0.006, 0.0006, 1.0), (0.015, 0.0015, 0.6),
              (0.025, 0.0023, 0.4), (0.003, 0.0002, 1.6)][:n_starts]
    best = None
    for s in starts:
        res = minimize(negll, np.log(s), method="Nelder-Mead",
                       options=dict(maxiter=500, xatol=1e-5, fatol=1e-6))
        if best is None or res.fun < best.fun:
            best = res
    qm, qb, rr = np.exp(best.x)
    return dict(q_mu=float(qm), q_beta=float(qb), r=float(rr), logL=float(-best.fun))