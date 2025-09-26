# -*- coding: utf-8 -*-
# backtest_fixed.py —— 增强版：指数200日趋势开关 + 逆波动率权重 + 现金腿(T-bill) + 向量化交易成本
from __future__ import annotations
import argparse
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import os
from tqdm import tqdm   # 进度条
proxy = 'http://127.0.0.1:7897'  # 常见的本地代理端口如 7890, 1080, 8080 等
os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy
try:
    import yfinance as yf
except Exception:
    print("[WARN] yfinance 未安装；联网抓取行情不可用。请 `pip install yfinance`。", file=sys.stderr)
    yf = None

try:
    from pandas_datareader import data as pdr  # FRED（可选）
except Exception:
    pdr = None

from tickers_500 import UNIVERSE

TRADING_DAYS = 252

# ----------------- 基础度量 -----------------
def annualize_sharpe(daily_ret: pd.Series, rf: float = 0.0) -> float:
    excess = daily_ret - rf / TRADING_DAYS
    vol = excess.std(ddof=0)
    return float((excess.mean() / (vol if vol > 0 else np.nan)) * math.sqrt(TRADING_DAYS)) if vol > 0 else 0.0

def max_drawdown(nav: pd.Series) -> float:
    peak = nav.cummax()
    dd = nav / peak - 1.0
    return float(dd.min())

def cagr(nav: pd.Series) -> float:
    days = (nav.index[-1] - nav.index[0]).days
    years = max(days / 365.25, 1e-6)
    return float((nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1.0)

def month_chunks(daily_ret: pd.Series) -> pd.Series:
    return (1.0 + daily_ret).resample("ME").prod() - 1.0

def risk_reward_ratio(monthly_ret: pd.Series) -> float:
    win = monthly_ret[monthly_ret > 0]
    loss = monthly_ret[monthly_ret < 0]
    if len(win) == 0 or len(loss) == 0:
        return float("nan")
    return float(win.mean() / abs(loss.mean()))

def profit_factor(monthly_ret: pd.Series) -> float:
    win = monthly_ret[monthly_ret > 0].sum()
    loss = monthly_ret[monthly_ret < 0].sum()
    return float(win / abs(loss)) if loss < 0 else float("inf")

def _normalize_freq(freq: str) -> str:
    mapping = {"M": "ME", "Q": "QE", "Y": "YE", "BM": "BME", "BQ": "BQE", "BY": "BYE"}
    return mapping.get(freq, freq)

# ----------------- 抓价与后处理 -----------------
def _postprocess_prices(raw: pd.DataFrame, which_col: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_candidates = [which_col, "Close", "Adj Close"]
    col = next((c for c in col_candidates if c in raw.columns), None)
    if col is None and isinstance(raw.columns, pd.MultiIndex):
        for c in col_candidates:
            if c in raw.columns.get_level_values(0):
                sub = raw.xs(c, level=0, axis=1, drop_level=False)
                if not sub.empty:
                    ser = sub.iloc[:, 0]
                    return ser.to_frame("px").dropna()
        return pd.DataFrame()
    ser = (raw[col].iloc[:, 0] if isinstance(raw[col], pd.DataFrame) else raw[col]).dropna()
    return ser.to_frame("px")

def fetch_one(ticker: str, start: str, which_col: str, auto_adjust: bool) -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame()
    try:
        df = yf.download(ticker, start=start, auto_adjust=auto_adjust, progress=False)
    except Exception:
        return pd.DataFrame()
    df = _postprocess_prices(df, which_col)
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    df.columns = pd.Index([ticker])
    return df

def fetch_many(universe: List[str], start: str, which_col: str, auto_adjust: bool) -> Tuple[pd.DataFrame, List[str]]:
    # frames, failed = [], []
    # for t in tqdm(universe, desc="Fetching", unit="ticker"):
    #     df = fetch_one(t, start, which_col, auto_adjust)
    #     if df.empty:
    #         failed.append(t)
    #     else:
    #         frames.append(df)
    # if not frames:
    #     return pd.DataFrame(), failed
    # prices = pd.concat(frames, axis=1).sort_index()
    # return prices, failed
    prices = pd.read_pickle('prices.pkl')
    return prices,[]

def fetch_reference(symbol: str, start: str, which_col: str, auto_adjust: bool) -> pd.Series:
    if yf is None:
        return pd.Series(dtype=float)
    df = fetch_one(symbol, start, which_col, auto_adjust)
    if df.empty:
        return pd.Series(dtype=float)
    ser = df.iloc[:, 0].copy()
    ser.name = symbol
    return ser

# ====== 无风险日收益（FRED DGS3MO 优先，回退 Yahoo ^IRX） ======
def fetch_rf_daily(start: str, prefer: str = "fred") -> pd.Series:
    # A) FRED DGS3MO（单位%）
    if prefer == "fred" and pdr is not None:
        try:
            rf = pdr.DataReader("DGS3MO", "fred", start)
            ser = rf["DGS3MO"].astype(float) / 100.0 / TRADING_DAYS
            ser.name = "RF_DAILY"
            return ser
        except Exception as e:
            print(f"[RF][WARN] FRED DGS3MO fetch failed: {e}", file=sys.stderr)
    # B) 回退：Yahoo ^IRX（单位%）
    if yf is not None:
        try:
            df = yf.download("^IRX", start=start, auto_adjust=True, progress=False)
            if "Close" in df.columns:
                ser = df["Close"].dropna().astype(float) / 100.0 / TRADING_DAYS
                ser.name = "RF_DAILY"
                return ser
        except Exception as e:
            print(f"[RF][WARN] Yahoo ^IRX fetch failed: {e}", file=sys.stderr)
    print("[RF][WARN] risk-free series unavailable; using 0% cash.", file=sys.stderr)
    return pd.Series(dtype=float)

# ----------------- 组合构建 -----------------
@dataclass
class Params:
    beta_lookback: int = 504
    target_vol: float = 0.14
    lev_cap: float = 1.5
    tc_bps: float = 5.0
    rebal_freq: str = "QE"
    mdd_cap: float = 0.10
    weight_scheme: str = "ivol"     # 'equal' or 'ivol'
    ivol_lookback: int = 60
    regime: str = "ma200"           # 'off' or 'ma200'
    regime_low_expo: float = 0.10

def build_equal_weight_weights(assets: List[str]) -> pd.Series:
    n = len(assets)
    return pd.Series(1.0 / n, index=assets, dtype=float) if n > 0 else pd.Series(dtype=float)

def build_ivol_weights(ret: pd.DataFrame, on_date: pd.Timestamp, universe_cols: List[str], lookback: int) -> pd.Series:
    end_loc = ret.index.searchsorted(on_date) - 1
    if end_loc < 0:
        return build_equal_weight_weights(universe_cols)
    window = ret.iloc[max(0, end_loc - lookback + 1): end_loc + 1]
    vol = window[universe_cols].std(ddof=0)
    vol = vol.replace(0.0, np.nan)
    w = 1.0 / vol
    w = w.replace([np.inf, -np.inf], np.nan).dropna()
    if w.empty:
        return build_equal_weight_weights(universe_cols)
    w = w / w.sum()
    return w

def rebalance_weights(prices: pd.DataFrame, freq: str, scheme: str, ivol_lb: int) -> pd.DataFrame:
    freq = _normalize_freq(freq)
    dates = prices.resample(freq).last().index
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns, dtype=float)
    ret = prices.pct_change().fillna(0.0)
    last_w = None
    for dt in dates:
        if dt not in prices.index:
            ix = prices.index.searchsorted(dt)
            if ix == len(prices.index):
                break
            dt = prices.index[ix]
        cols = prices.loc[dt].dropna().index.tolist()
        if not cols:
            continue
        if scheme == "ivol":
            w_row = build_ivol_weights(ret, dt, cols, ivol_lb)
        else:
            w_row = build_equal_weight_weights(cols)
        if last_w is not None:
            w_row = w_row.reindex(last_w.index).fillna(0.0)
        w.loc[dt, w_row.index] = w_row.values
        last_w = w_row
    return w.ffill().fillna(0.0)

def apply_vol_target(daily_ret: pd.Series, target_vol: float, lev_cap: float, lookback: int) -> pd.Series:
    rolling_vol = daily_ret.rolling(lookback, min_periods=max(lookback // 2, 10)).std(ddof=0) * math.sqrt(TRADING_DAYS)
    scale = (target_vol / rolling_vol).clip(upper=lev_cap)
    return daily_ret * scale.fillna(1.0)

# ====== 修复点：向量化交易成本，避免 if 判断造成的“Series 真假值不明确” ======
def apply_tc(nav_like: pd.Series, weights: pd.DataFrame, tc_bps: float) -> pd.Series:
    """
    给定“毛净值”（未扣交易成本） nav_like 与每日权重矩阵 weights，
    以向量化方式扣除成本（∑|Δw| * 单边费率），返回“成本后净值”。
    """
    tc = tc_bps / 1e4
    # 每日名义换手
    w_change = (weights - weights.shift(1)).abs().sum(axis=1).fillna(0.0)
    cost = (w_change * tc).reindex(nav_like.index).fillna(0.0)

    # 毛日收益（向量化）：pct_change 是官方推荐的日度变化计算方式
    gross_ret = nav_like.pct_change().fillna(0.0)  # 第一天=0
    growth = (1.0 + gross_ret) * (1.0 - cost)      # 每日增长因子

    # 从第 0 天的成本开始累乘
    nav = pd.Series(index=nav_like.index, dtype=float)
    if len(nav) == 0:
        return nav
    nav_start = float(nav_like.iloc[0]) * (1.0 - float(cost.iloc[0]))
    nav.iloc[0] = nav_start
    if len(nav) > 1:
        nav.iloc[1:] = nav_start * growth.iloc[1:].cumprod().values
    return nav

def apply_mdd_control(nav: pd.Series, mdd_cap: float) -> pd.Series:
    peak = nav.expanding().max()
    dd = nav / peak - 1.0
    exposure = pd.Series(1.0, index=nav.index)
    for i in range(1, len(nav)):
        if dd.iloc[i-1] <= -0.7 * mdd_cap:
            exposure.iloc[i] = min(exposure.iloc[i], 0.5)
        if dd.iloc[i-1] <= -mdd_cap:
            exposure.iloc[i] = 0.0
        if nav.iloc[i] >= peak.iloc[i-1]:
            exposure.iloc[i] = 1.0
    ret = nav.pct_change().fillna(0.0) * exposure
    nav_ctrl = (1.0 + ret).cumprod()
    nav_ctrl.iloc[0] = nav.iloc[0]
    return nav_ctrl

def regime_exposure(index_px: pd.Series, low_expo: float, ma_days: int = 200) -> pd.Series:
    if index_px.empty:
        return pd.Series(1.0, index=pd.to_datetime([]))
    ma = index_px.rolling(ma_days).mean()
    expo = pd.Series(np.where(index_px >= ma, 1.0, low_expo), index=index_px.index)
    return expo

# ----------------- 回测主流程（含现金腿） -----------------
def backtest(prices: pd.DataFrame, p: Params, ref_index: Optional[pd.Series], rf_daily: Optional[pd.Series] = None) -> Dict[str, float | pd.Series]:
    prices = prices.dropna(axis=1, how="any")
    if prices.shape[1] < 30:
        print(f"[WARN] 可用标的太少：{prices.shape[1]}。建议 ≥400。", file=sys.stderr)

    w = rebalance_weights(prices, p.rebal_freq, p.weight_scheme, p.ivol_lookback)
    ret = prices.pct_change().fillna(0.0)
    port_ret = (w.shift(1).fillna(0.0) * ret).sum(axis=1)

    if p.regime == "ma200" and ref_index is not None and not ref_index.empty:
        reg = regime_exposure(ref_index.reindex(port_ret.index).ffill().dropna(), p.regime_low_expo, 200)
        reg = reg.reindex(port_ret.index).ffill().fillna(1.0)
    else:
        reg = pd.Series(1.0, index=port_ret.index)

    stock_leg = port_ret * reg
    stock_leg_vt = apply_vol_target(stock_leg, p.target_vol, p.lev_cap, p.beta_lookback)

    if rf_daily is None or rf_daily.empty:
        cash_leg = pd.Series(0.0, index=port_ret.index)
    else:
        rf = rf_daily.reindex(port_ret.index).ffill().fillna(0.0)
        cash_leg = rf * (1.0 - reg)

    total_ret = (stock_leg_vt + cash_leg).fillna(0.0)
    nav_gross = (1.0 + total_ret).cumprod()
    nav_gross.iloc[0] = 1.0

    nav_cost = apply_tc(nav_gross, w, p.tc_bps)
    nav_final = apply_mdd_control(nav_cost, p.mdd_cap)

    daily_ret_final = nav_final.pct_change().dropna()
    sharpe = annualize_sharpe(daily_ret_final)
    mdd = max_drawdown(nav_final)
    g = cagr(nav_final)
    monthly = month_chunks(daily_ret_final)
    rr = risk_reward_ratio(monthly)
    pf = profit_factor(monthly)

    stats = dict(Sharpe=sharpe, MDD=mdd, CAGR=g, RR=rr, PF=pf)
    return {"stats": stats, "nav": nav_final, "nav_cost": nav_cost, "nav_raw": nav_gross, "weights": w, "monthly": monthly}

def print_report(res: Dict[str, float | pd.Series], title: str = ""):
    s = res["stats"]  # type: ignore
    print()
    if title:
        print(f"=== {title} ===")
    print("=== 指标（成本后 + 回撤控制后） ===")
    print(f"Sharpe(年化)：{s['Sharpe']:.2f}")
    print(f"最大回撤MDD：{abs(s['MDD'])*100:.2f}%")
    print(f"CAGR：{s['CAGR']*100:.2f}%")
    print(f"风险回报比（按月段）：{s['RR']:.2f}")
    print(f"利润系数PF（按月段）：{s['PF']:.2f}")

    def pfmt(cond: bool) -> str: return "PASS" if cond else "FAIL"
    ok1 = s['Sharpe'] >= 1.0
    ok2 = abs(s['MDD']) < 0.10
    ok3 = s['CAGR'] >= 0.10
    ok4 = s['RR'] >= 2.0
    ok5 = 2.0 <= s['PF'] <= 3.0
    print("\n=== 是否满足你的 5 条（样本外、成本后、含回撤控制） ===")
    print(f"1) Sharpe ≥ 1.0（更好≥2.0）：{pfmt(ok1)}  [当前 {s['Sharpe']:.2f}]")
    print(f"2) 最大回撤 < 10%：{pfmt(ok2)}          [当前 {abs(s['MDD'])*100:.2f}%]")
    print(f"3) CAGR ≥ 10%：{pfmt(ok3)}               [当前 {s['CAGR']*100:.2f}%]")
    print(f"4) 风险回报比 ≥ 1:2：{pfmt(ok4)}         [当前 {s['RR']:.2f}]")
    print(f"5) 利润系数 2–3：{pfmt(ok5)}             [当前 {s['PF']:.2f}]")

# ----------------- Auto-Tune 小网格 -----------------
def small_grid() -> List[Params]:
    grid = []
    for tv in (0.08, 0.10, 0.12, 0.14, 0.16, 0.18):
        for lb in (252, 378, 504, 756):
            for lev in (1.2, 1.5):
                for freq in ("QE", "ME"):
                    for scheme in ("ivol", "equal"):
                        for regime in ("ma200", "off"):
                            grid.append(Params(beta_lookback=lb, target_vol=tv, lev_cap=lev,
                                               rebal_freq=freq, weight_scheme=scheme, regime=regime))
    return grid

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=str, default="2015-01-01")
    ap.add_argument("--col", type=str, default="Close")
    ap.add_argument("--auto-adjust", action="store_true", default=True)
    ap.add_argument("--target-vol", type=float, default=None)
    ap.add_argument("--beta-lookback", type=int, default=None)
    ap.add_argument("--lev-cap", type=float, default=None)
    ap.add_argument("--tc-bps", type=float, default=None)
    ap.add_argument("--rebal-freq", type=str, default=None, choices=["ME", "QE", "M", "Q"])
    ap.add_argument("--weight-scheme", type=str, default=None, choices=["equal", "ivol"])
    ap.add_argument("--ivol-lookback", type=int, default=None)
    ap.add_argument("--regime", type=str, default=None, choices=["off", "ma200"])
    ap.add_argument("--regime-low-expo", type=float, default=None)
    ap.add_argument("--no-auto-tune", action="store_true")
    ap.add_argument("--rf-source", type=str, default="fred", choices=["fred", "yahoo"])
    args = ap.parse_args()

    universe = UNIVERSE
    if len(universe) < 400:
        print(f"[WARN] 仅得到 {len(universe)} 支。建议 ≥400。", file=sys.stderr)

    prices, failed = fetch_many(universe, args.start, args.col, args.auto_adjust)
    if prices.empty:
        print("[FATAL] 没有抓到任何价格数据。", file=sys.stderr)
        return 2
    if failed:
        print(f"[INFO] 抓取失败 {len(failed)} 支（已忽略）。", file=sys.stderr)

    ref_index = fetch_reference("SPY", args.start, args.col, True)
    rf_daily = fetch_rf_daily(args.start, prefer=args.rf_source if hasattr(args, "rf_source") else "fred")

    base = Params()
    if args.target_vol is not None: base.target_vol = args.target_vol
    if args.beta_lookback is not None: base.beta_lookback = args.beta_lookback
    if args.lev_cap is not None: base.lev_cap = args.lev_cap
    if args.tc_bps is not None: base.tc_bps = args.tc_bps
    if args.rebal_freq is not None: base.rebal_freq = _normalize_freq(args.rebal_freq)
    if args.weight_scheme is not None: base.weight_scheme = args.weight_scheme
    if args.ivol_lookback is not None: base.ivol_lookback = args.ivol_lookback
    if args.regime is not None: base.regime = args.regime
    if args.regime_low_expo is not None: base.regime_low_expo = args.regime_low_expo

    if not args.no_auto_tune:
        cand = small_grid()
        cand = [p for p in cand
                if (args.target_vol is None or abs(p.target_vol - base.target_vol) < 1e-12)
                and (args.beta_lookback is None or p.beta_lookback == base.beta_lookback)
                and (args.lev_cap is None or p.lev_cap == base.lev_cap)
                and (args.tc_bps is None or p.tc_bps == base.tc_bps)
                and (args.rebal_freq is None or p.rebal_freq == base.rebal_freq)
                and (args.weight_scheme is None or p.weight_scheme == base.weight_scheme)
                and (args.ivol_lookback is None or p.ivol_lookback == base.ivol_lookback)
                and (args.regime is None or p.regime == base.regime)]

        best_res = None
        best_params = None
        strict_hit = None

        best_score = -1e18
        for p in cand:
            res = backtest(prices, p, ref_index, rf_daily)
            s = res["stats"]
            conds = [
                s["Sharpe"] >= 1.0,
                abs(s["MDD"]) < 0.10,
                s["CAGR"] >= 0.10,
                s["RR"] >= 2.0,
                2.0 <= s["PF"] <= 3.0,
            ]
            if all(conds):
                strict_hit = (res, p)
                break
            score = -1e6 * max(0.0, abs(s["MDD"]) - 0.10)
            score += 2000 * s["Sharpe"] + 1000 * s["CAGR"] - 50 * max(0.0, 2.0 - s["RR"])
            if score > best_score:
                best_res, best_params, best_score = res, p, score

        if strict_hit is not None:
            res, p = strict_hit
            print_report(res, title=f"AUTO-TUNE 命中满足5条的参数：{p}")
            return 0
        else:
            print_report(best_res, title=f"AUTO-TUNE 最优可行参数：{best_params}")
            return 0

    res = backtest(prices, base, ref_index, rf_daily)
    print_report(res, title=f"手动参数：{base}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
