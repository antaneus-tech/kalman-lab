"""
Motor cuantitativo — Kalman Trend-Persistence Lab
Filtro RÁPIDO -> timing (retroceso + reanudación). Filtro LENTO -> permiso y salida estructural.
Banda (q) fijada por intención estratégica; escala (r) calibrada por NIS=1.
Protección de beneficio: tolerancia de drawdown que se estrecha al acumular ganancia (profit-lock),
con disparo intrabar y relleno gap-aware. Stop inicial fijo intrabar.
Datos: solo velas diarias cerradas reales de Bitstamp. Sin datos sintéticos.
"""
from __future__ import annotations
import datetime as dt
import numpy as np
import pandas as pd
import requests

WARMUP = 60
BOUNDS = {"q_mu": (1e-4, 0.06), "q_beta": (1e-6, 0.01), "r": (0.05, 30.0)}
DEFAULTS = dict(
    q_mu_f=0.020, q_beta_f=0.0020, r_f=1.0, auto_f=True,
    q_mu_s=0.003, q_beta_s=0.00008, r_s=2.0, auto_s=True,
    vol_mode="yang_zhang", vol_window=20, ewma_lambda=0.94, robust_dof=6.0,
    perm_window=360, regime_pers=0.60,
    pb_lookback=40, pb_min=0.03, pb_max=0.14,
    slope_thr=0.0005, confirm=1, cooldown=15,
    exit_window=180, exit_pers=0.45, exit_bars=8, min_hold=25, regime_exit=True,
    stop_on=True, stop_pct=0.10, stop_intrabar=True,
    dd_on=True, dd_base=0.35, dd_floor=0.18, lock_start=0.50, lock_full=3.00, dd_intrabar=True,
    trail_on=False, trail_mult=6.0,
    regime_on=True, adx_on=False, adx_min=25,
    commission=0.001, slippage=0.0005,
    episode_gap=150, early_window=60,
)
FILTER_KEYS = ("q_mu_f", "q_beta_f", "r_f", "auto_f", "q_mu_s", "q_beta_s", "r_s", "auto_s",
               "vol_mode", "vol_window", "ewma_lambda", "robust_dof")


def fetch_bitstamp(pages: int = 10) -> pd.DataFrame:
    out, end = [], int(dt.datetime.now(dt.timezone.utc).timestamp())
    for _ in range(pages):
        resp = requests.get(
            "https://www.bitstamp.net/api/v2/ohlc/btcusd/",
            params=dict(step=86400, limit=1000, exclude_current_candle="true", end=end),
            headers={"User-Agent": "kalman-lab/5.0"}, timeout=25,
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
    ro, rc = np.log(df.o / pc), np.log(df.c / pc)
    rs = (np.log(df.h / df.c) * np.log(df.h / df.o)
          + np.log(df.l / df.c) * np.log(df.l / df.o))
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    var = ro.rolling(n).var(ddof=1) + k * rc.rolling(n).var(ddof=1) \
        + (1 - k) * rs.rolling(n).mean()
    return np.sqrt(var.clip(lower=1e-12))


def vol_ewma(df: pd.DataFrame, lam: float = 0.94) -> pd.Series:
    r = np.log(df.c / df.c.shift(1))
    return np.sqrt((r * r).ewm(alpha=1 - lam, adjust=False).mean().clip(lower=1e-12))


def volatility(df: pd.DataFrame, cfg: dict) -> pd.Series:
    if cfg["vol_mode"] == "ewma":
        s = vol_ewma(df, cfg["ewma_lambda"])
    elif cfg["vol_mode"] == "atr_rel":
        s = atr_wilder(df) / df.c
    else:
        s = vol_yang_zhang(df, int(cfg["vol_window"]))
    return s.bfill().ffill().fillna(0.03).clip(lower=2e-3)


def kalman(z: np.ndarray, vol: np.ndarray, q_mu: float, q_beta: float,
           r: float, dof: float) -> dict:
    n = len(z)
    Ql, Qs = q_mu * q_mu, q_beta * q_beta
    m0, m1 = z[0], 0.0
    p00, p01, p10, p11 = 1.0, 0.0, 0.0, 1e-4
    lvl = np.empty(n); slp = np.empty(n); band = np.empty(n)
    nu = np.empty(n); S = np.empty(n); wt = np.empty(n)
    logL = 0.0
    for i in range(n):
        if i > 0:
            a, b = m0 + m1, m1
            q00 = p00 + p01 + p10 + p11 + Ql
            q01, q10, q11 = p01 + p11, p10 + p11, p11 + Qs
            m0, m1, p00, p01, p10, p11 = a, b, q00, q01, q10, q11
        R = (r * vol[i]) ** 2
        if R < 1e-12:
            R = 1e-12
        Sn = p00 + R
        inn = z[i] - m0
        d2 = inn * inn / Sn
        w = (dof + 1.0) / (dof + d2) if dof > 0 else 1.0
        Se = p00 + R / (w if w > 1e-6 else 1e-6)
        K0, K1 = p00 / Se, p10 / Se
        m0 += K0 * inn
        m1 += K1 * inn
        a00, a01 = p00 - K0 * p00, p01 - K0 * p01
        a10, a11 = p10 - K1 * p00, p11 - K1 * p01
        p00 = a00 if a00 > 1e-14 else 1e-14
        p11 = a11 if a11 > 1e-16 else 1e-16
        p01 = p10 = 0.5 * (a01 + a10)
        nu[i], S[i], wt[i] = inn, Sn, w
        logL += -0.5 * (np.log(2 * np.pi * Sn) + d2)
        lvl[i], slp[i], band[i] = m0, m1, 2 * np.sqrt(p00)
    return dict(lvl=lvl, slp=slp, band=band, nu=nu, S=S, w=wt, logL=float(logL))


def fit_scale(z, vol, q_mu, q_beta, dof, target=1.0, iters=20) -> dict:
    lo, hi = BOUNDS["r"]

    def nis(rr):
        kk = kalman(z, vol, q_mu, q_beta, rr, dof)
        return float(np.mean((kk["nu"][WARMUP:] ** 2) / kk["S"][WARMUP:]))

    n_lo, n_hi = nis(lo), nis(hi)
    if n_lo <= target:
        return dict(r=lo, nis=n_lo, clamped="min")
    if n_hi >= target:
        return dict(r=hi, nis=n_hi, clamped="max")
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        if nis(mid) > target:
            lo = mid
        else:
            hi = mid
    rr = float(np.sqrt(lo * hi))
    return dict(r=rr, nis=nis(rr), clamped=None)


def diagnostics(k: dict, vol: np.ndarray, burn: int = WARMUP) -> dict:
    from scipy.stats import chi2
    nu, S = k["nu"][burn:], k["S"][burn:]
    e = nu / np.sqrt(S)
    m = len(e)
    if m < 40:
        nan = float("nan")
        return dict(nis=nan, coverage=nan, acf1=0.0, lbP=nan, inflation=1.0, n=m,
                    downweighted=0.0, cov_low=nan, cov_high=nan, runs_z=nan)
    inside = np.abs(nu) <= 2 * np.sqrt(S)
    ec = e - e.mean()
    vr = float(ec @ ec)
    acf1 = float((ec[1:] @ ec[:-1]) / vr) if vr > 0 else 0.0
    Q = 0.0
    for lag in range(1, 11):
        rho = float((ec[lag:] @ ec[:-lag]) / vr) if vr > 0 else 0.0
        Q += rho * rho / (m - lag)
    Q *= m * (m + 2)
    rho = float(np.clip(acf1, -0.95, 0.95))
    sg = np.sign(e)
    runs = 1 + int(np.sum(sg[1:] != sg[:-1]))
    npos = int(np.sum(sg > 0)); nneg = m - npos
    if npos > 0 and nneg > 0:
        mu_r = 1 + 2 * npos * nneg / m
        var_r = (2 * npos * nneg * (2 * npos * nneg - m)) / (m * m * (m - 1))
        runs_z = (runs - mu_r) / np.sqrt(var_r) if var_r > 0 else 0.0
    else:
        runs_z = 0.0
    v = vol[burn:]
    q33, q66 = np.nanquantile(v, [1 / 3, 2 / 3])
    lo, hi = v <= q33, v >= q66
    return dict(nis=float(np.mean(e ** 2)), coverage=float(inside.mean() * 100),
                acf1=acf1, lbP=float(chi2.sf(Q, 10)),
                inflation=float(np.sqrt((1 + rho) / (1 - rho))), n=m,
                downweighted=float(np.mean(k["w"][burn:] < 0.9) * 100),
                cov_low=float(inside[lo].mean() * 100) if lo.any() else float("nan"),
                cov_high=float(inside[hi].mean() * 100) if hi.any() else float("nan"),
                runs_z=float(runs_z))


def adx_wilder(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up, dn = df.h.diff(), -df.l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr_wilder(df, n).replace(0, np.nan)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def filter_stack(df: pd.DataFrame, cfg: dict) -> dict:
    z = np.log(df.c.values)
    sigma = volatility(df, cfg)
    vol = sigma.values
    dof = float(cfg["robust_dof"])
    fit_f = fit_scale(z, vol, cfg["q_mu_f"], cfg["q_beta_f"], dof) if cfg["auto_f"] else None
    fit_s = fit_scale(z, vol, cfg["q_mu_s"], cfg["q_beta_s"], dof) if cfg["auto_s"] else None
    r_f = fit_f["r"] if fit_f else float(cfg["r_f"])
    r_s = fit_s["r"] if fit_s else float(cfg["r_s"])
    kf = kalman(z, vol, cfg["q_mu_f"], cfg["q_beta_f"], r_f, dof)
    ks = kalman(z, vol, cfg["q_mu_s"], cfg["q_beta_s"], r_s, dof)
    return dict(kf=kf, ks=ks, diag_f=diagnostics(kf, vol), diag_s=diagnostics(ks, vol),
                r_f=r_f, r_s=r_s, fit_f=fit_f, fit_s=fit_s, sigma=sigma)


def layers(df: pd.DataFrame, F: dict, cfg: dict) -> pd.DataFrame:
    idx = df.index
    kf, ks = F["kf"], F["ks"]
    up_s = pd.Series((ks["slp"] > 0).astype(float), index=idx)
    Wp, We = int(cfg["perm_window"]), int(cfg["exit_window"])
    pers_perm = up_s.rolling(Wp, min_periods=Wp).mean()
    pers_exit = up_s.rolling(We, min_periods=We).mean()
    sma200 = df.c.rolling(200).mean()
    regime = ((df.c > sma200) & (sma200 > sma200.shift(20))).fillna(False)
    adx = adx_wilder(df)
    perm = pers_perm >= cfg["regime_pers"]
    if cfg["regime_on"]:
        perm = perm & regime
    if cfg["adx_on"]:
        perm = perm & (adx >= cfg["adx_min"])
    pb_lo, pb_hi = min(cfg["pb_min"], cfg["pb_max"]), max(cfg["pb_min"], cfg["pb_max"])
    peak_pb = df.c.rolling(int(cfg["pb_lookback"]), min_periods=2).max()
    dd_pb = df.c / peak_pb - 1.0
    in_band = ((dd_pb <= -pb_lo) & (dd_pb >= -pb_hi)).fillna(False)
    resuming = (df.c > df.c.shift(1)).fillna(False)
    return pd.DataFrame(dict(pers_perm=pers_perm, pers_exit=pers_exit, sma200=sma200,
                             regime=regime, adx=adx, permission=perm.fillna(False),
                             dd_pb=dd_pb, in_band=in_band, resuming=resuming,
                             slp_f=kf["slp"], lvl_f=kf["lvl"], band_f=kf["band"],
                             slp_s=ks["slp"], lvl_s=ks["lvl"], band_s=ks["band"]))


def dd_tolerance(gain: float, cfg: dict) -> float:
    base, floor = float(cfg["dd_base"]), float(cfg["dd_floor"])
    lo, hi = float(cfg["lock_start"]), float(cfg["lock_full"])
    if hi <= lo:
        return floor if gain >= hi else base
    f = (gain - lo) / (hi - lo)
    f = 0.0 if f < 0 else (1.0 if f > 1 else f)
    return base - (base - floor) * f


def run_system(df: pd.DataFrame, L: pd.DataFrame, cfg: dict) -> dict:
    o, l, c = df.o.values, df.l.values, df.c.values
    n = len(df)
    perm, in_band, resuming = L.permission.values, L.in_band.values, L.resuming.values
    slp_f, slp_s = L.slp_f.values, L.slp_s.values
    pers_exit, regime = L.pers_exit.values, L.regime.values
    atr = (atr_wilder(df) if cfg["trail_on"] else pd.Series(np.nan, index=df.index)).values
    start = min(max(WARMUP, int(cfg["perm_window"]), int(cfg["exit_window"])), n - 2)
    cost = cfg["commission"] + cfg["slippage"]
    pos = np.zeros(n, dtype=int)
    lock_line = np.full(n, np.nan)
    trades = []
    in_pos = False
    eI = 0; entry_px = 0.0; peak = 0.0; run = 0; weak = 0; held = 0
    tl = np.nan; stop_px = np.nan; cool = 0

    for i in range(start, n):
        if not in_pos:
            if cool > 0:
                cool -= 1
            gate = (bool(perm[i]) and bool(in_band[i]) and bool(resuming[i])
                    and slp_f[i] > cfg["slope_thr"] and slp_s[i] > 0)
            run = run + 1 if gate else 0
            if run >= int(cfg["confirm"]) and cool == 0:
                in_pos = True; eI = i; entry_px = c[i]; peak = c[i]; weak = 0; held = 0
                stop_px = c[i] * (1 - cfg["stop_pct"])
                tl = (c[i] - cfg["trail_mult"] * atr[i]
                      if cfg["trail_on"] and np.isfinite(atr[i]) else np.nan)
                pos[i] = 1
                lock_line[i] = peak * (1 - dd_tolerance(0.0, cfg))
            continue

        pos[i] = 1
        held += 1
        peak = max(peak, c[i])
        tol = dd_tolerance(peak / entry_px - 1.0, cfg)
        dd_px = peak * (1 - tol)
        lock_line[i] = dd_px
        if cfg["trail_on"] and np.isfinite(atr[i]):
            cand = peak - cfg["trail_mult"] * atr[i]
            tl = cand if not np.isfinite(tl) else max(tl, cand)
        wcond = (slp_s[i] < 0) or (pers_exit[i] < cfg["exit_pers"])
        if cfg["regime_exit"] and cfg["regime_on"]:
            wcond = wcond or (not bool(regime[i]))
        weak = weak + 1 if wcond else 0

        reason, xp = None, c[i]
        if cfg["stop_on"]:
            trig = (l[i] <= stop_px) if cfg["stop_intrabar"] else (c[i] <= stop_px)
            if trig:
                reason = "stop_inicial"
                xp = min(stop_px, o[i]) if cfg["stop_intrabar"] else c[i]
        if reason is None and cfg["dd_on"]:
            trig = (l[i] <= dd_px) if cfg["dd_intrabar"] else (c[i] <= dd_px)
            if trig:
                reason = "profit_lock" if tol < cfg["dd_base"] - 1e-9 else "dd_maximo"
                xp = (min(dd_px, o[i]) if cfg["dd_intrabar"] else c[i])
        if reason is None and cfg["trail_on"] and np.isfinite(tl) and c[i] < tl:
            reason, xp = "trailing_atr", c[i]
        if reason is None and held >= int(cfg["min_hold"]) and weak >= int(cfg["exit_bars"]):
            reason, xp = "estructural", c[i]
        if reason:
            trades.append(_mk(df, eI, i, peak, False, reason, cost, cfg, xp, tol))
            pos[i] = 0
            in_pos = False; run = 0; weak = 0; held = 0; cool = int(cfg["cooldown"])

    if in_pos:
        trades.append(_mk(df, eI, n - 1, peak, True, "abierta", cost, cfg,
                          c[n - 1], dd_tolerance(peak / entry_px - 1.0, cfg)))
    flat_since = trades[-1]["exit"] if trades and not trades[-1]["open"] else None
    return dict(trades=trades, episodes=_episodes(df, trades, cfg), pos=pos, start=start,
                flat_since=flat_since, permission_now=bool(perm[-1]), lock_line=lock_line)


def _mk(df, eI, xI, peak, is_open, reason, cost, cfg, xp, tol):
    ep, xp = float(df.c.iloc[eI]), float(xp)
    gross = xp / ep - 1
    net = (xp * (1 - cost)) / (ep * (1 + cost)) - 1
    dur = int((df.index[xI] - df.index[eI]).days)
    return dict(entry=df.index[eI], exit=None if is_open else df.index[xI],
                eI=eI, xI=xI, ep=ep, xp=xp, peak=float(peak),
                gross=100 * gross, net=100 * net, dur=dur,
                giveback=100 * (peak - xp) / peak if peak > 0 else 0.0,
                max_gain=100 * (peak / ep - 1), tol=100 * tol,
                open=is_open, reason=reason,
                early=(dur <= cfg["early_window"] and gross < 0))


def _capture(entry_px, peak, end_px):
    run_up = peak / entry_px - 1
    if run_up < 0.05:
        return float("nan")
    return float(np.clip(100 * (end_px / entry_px - 1) / run_up, -300.0, 100.0))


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
        bh = df.c.loc[end_ts] / first["ep"] - 1
        out.append(dict(start=first["entry"], end=last["exit"], attempts=len(g),
                        dur=int((end_ts - first["entry"]).days), net=100 * (eq - 1),
                        peak=peak, end_px=last["xp"], bh=100 * bh,
                        giveback=100 * (peak - last["xp"]) / peak if peak > 0 else 0.0,
                        capture=_capture(first["ep"], peak, last["xp"]), open=last["open"]))
    return out


def km_hazard(trades: list, horizon_months: int = 12) -> dict:
    obs = sorted((t["dur"], 0 if t["open"] else 1) for t in trades)
    if not obs:
        return dict(months=list(range(1, horizon_months + 1)), survival=[1.0] * horizon_months,
                    hazard=[0.0] * horizon_months, p180_given30=float("nan"), n=0, censored=0)
    times = sorted({d for d, _ in obs})
    at_risk, Sv, surv = len(obs), 1.0, {}
    for t in times:
        d = sum(1 for dd, ev in obs if dd == t and ev == 1)
        cen = sum(1 for dd, ev in obs if dd == t and ev == 0)
        if d > 0 and at_risk > 0:
            Sv *= (1 - d / at_risk)
        surv[t] = Sv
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
                p180_given30=(s180 / s30 if s30 > 0 else float("nan")),
                n=len(obs), censored=sum(1 for _, ev in obs if ev == 0))


def signal_metrics(trades, episodes, km, L, start) -> dict:
    cl = [t for t in trades if not t["open"]]
    ep_cl = [e for e in episodes if not e["open"]]
    durs = sorted(t["dur"] for t in cl)
    caps = [e["capture"] for e in ep_cl if np.isfinite(e["capture"])]
    losses = [t["net"] for t in cl if t["net"] <= 0]
    reasons = {}
    for t in trades:
        reasons[t["reason"]] = reasons.get(t["reason"], 0) + 1
    return dict(
        attempts=len(trades), episodes=len(episodes),
        attempts_per_episode=(len(trades) / len(episodes)) if episodes else 0.0,
        win_rate=100 * sum(t["net"] > 0 for t in cl) / len(cl) if cl else 0.0,
        early_rate=100 * sum(t["early"] for t in cl) / len(cl) if cl else 0.0,
        median_dur=durs[len(durs) // 2] if durs else 0,
        avg_loss=float(np.mean(losses)) if losses else 0.0,
        giveback=float(np.mean([t["giveback"] for t in cl])) if cl else 0.0,
        ep_win=100 * sum(e["net"] > 0 for e in ep_cl) / len(ep_cl) if ep_cl else 0.0,
        ep_median_dur=int(np.median([e["dur"] for e in ep_cl])) if ep_cl else 0,
        ep_giveback=float(np.mean([e["giveback"] for e in ep_cl])) if ep_cl else 0.0,
        ep_capture=float(np.median(caps)) if caps else float("nan"),
        ep_vs_bh=float(np.median([e["net"] - e["bh"] for e in ep_cl])) if ep_cl else float("nan"),
        p180_given30=km["p180_given30"], censored=km["censored"],
        permission_pct=100 * float(L.permission.values[start:].mean()), reasons=reasons,
    )


def equity_from_pos(pos: np.ndarray, close: np.ndarray, cost: float) -> np.ndarray:
    ret = np.zeros(len(close))
    ret[1:] = close[1:] / close[:-1] - 1
    p = pd.Series(pos).shift(1).fillna(0).values
    turn = np.abs(np.diff(np.concatenate([[0], pos])))
    return np.cumprod(1 + p * ret - turn * cost)


def perf_stats(eq: np.ndarray, dates, pos: np.ndarray) -> dict:
    if len(eq) < 2:
        return dict(total=0.0, cagr=0.0, maxdd=0.0, exposure=0.0, sharpe=0.0)
    yrs = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    peak = np.maximum.accumulate(eq)
    r = np.diff(eq) / eq[:-1]
    sharpe = float(np.mean(r) / np.std(r) * np.sqrt(365)) if np.std(r) > 0 else 0.0
    return dict(total=100 * (eq[-1] - 1), cagr=100 * (eq[-1] ** (1 / yrs) - 1),
                maxdd=100 * float((eq / peak - 1).min()), exposure=100 * float(np.mean(pos)),
                sharpe=sharpe)


def benchmarks(df: pd.DataFrame, start: int, cost: float) -> pd.DataFrame:
    sma200, sma210 = df.c.rolling(200).mean(), df.c.rolling(210).mean()
    mom = df.c / df.c.shift(252) - 1
    d = df.iloc[start:]
    c = d.c.values
    specs = [
        ("Buy & Hold", np.ones(len(d), dtype=int)),
        ("Timing SMA200", (d.c > sma200.iloc[start:]).fillna(False).astype(int).values),
        ("Timing SMA 10M", (d.c > sma210.iloc[start:]).fillna(False).astype(int).values),
        ("TSMOM 12M", (mom.iloc[start:] > 0).fillna(False).astype(int).values),
    ]
    return pd.DataFrame([dict(name=n, **perf_stats(equity_from_pos(p, c, cost), d.index, p))
                         for n, p in specs])
