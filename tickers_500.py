# -*- coding: utf-8 -*-
# tickers_500.py —— 稳健提取：SPDR Excel(优先) + Slickcharts/Wikipedia(备用)
from __future__ import annotations
import re
import sys
from typing import List
import pandas as pd

# ========= 0) 离线快照 =========
# 抓到一次后把列表粘回这里，并把 ALLOW_NET=False，后续完全离线
SNAPSHOT: List[str] = [
    # 先留空；跑完本文件会输出 JSON，复制回来即可
]
ALLOW_NET = True

# ========= 1) 数据源 =========
SPY_XLSX = "https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-spy.xlsx"
MDY_XLSX = "https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-mdy.xlsx"
SLICK_SP500 = "https://www.slickcharts.com/sp500"
WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKI_SP400 = "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"

# ========= 2) 工具 =========
_TICKER_RE = re.compile(r"^[A-Z]{1,5}(?:-[A-Z]{1,2})?$")  # 允许 BRK-B、BF-B 等

def _ua_headers() -> dict:
    return {
        "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/124.0.0.0 Safari/537.36"),
        "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8",
        "Referer": "https://www.google.com/",
        "Connection": "close",
    }

def _clean_symbol(x: str | float | int) -> str | None:
    if not isinstance(x, str):
        x = str(x)
    s = x.strip().upper().replace(".", "-")
    # 去除奇怪的末尾破折号（如 "W-"）
    s = s.rstrip("-")
    return s if _TICKER_RE.match(s) else None

def _normalize_list(vals: list[str]) -> list[str]:
    out = []
    bad = 0
    for v in vals:
        sv = _clean_symbol(v)
        if sv:
            out.append(sv)
        else:
            bad += 1
    if bad:
        print(f"[UNIVERSE] filtered out {bad} non-tickers (kept only valid symbols).", file=sys.stderr)
    # 去重排序
    return sorted(set(out))

def _read_html_via_requests(url: str) -> list[pd.DataFrame]:
    import requests, certifi
    from io import StringIO
    r = requests.get(url, timeout=30, verify=certifi.where(), headers=_ua_headers())
    r.raise_for_status()
    return pd.read_html(StringIO(r.text))

def _read_excel_via_requests(url: str) -> pd.DataFrame:
    import requests, certifi
    from io import BytesIO
    r = requests.get(url, timeout=30, verify=certifi.where(), headers=_ua_headers())
    r.raise_for_status()
    # 不设 header，拿到“原始行”，下面自己定位表头
    return pd.read_excel(BytesIO(r.content), engine="openpyxl", header=None)

def _locate_header_row(df_raw: pd.DataFrame, keys=("Ticker", "Ticker Symbol", "Symbol")) -> int | None:
    # 在任意行中寻找包含 Ticker/Symbol 的表头行
    for i in range(min(len(df_raw), 30)):  # 表头一般在前 30 行内
        row_vals = [str(x).strip() for x in df_raw.iloc[i].tolist()]
        for k in keys:
            if any(v.lower() == k.lower() for v in row_vals):
                return i
    # 弱匹配：出现包含 'ticker' 或 'symbol' 的单元格
    for i in range(min(len(df_raw), 50)):
        row_vals = [str(x).strip().lower() for x in df_raw.iloc[i].tolist()]
        if any(("ticker" in v or "symbol" in v) for v in row_vals):
            return i
    return None

def _extract_tickers_from_spdr_xlsx(url: str) -> list[str]:
    try:
        raw = _read_excel_via_requests(url)
    except Exception as e:
        print(f"[UNIVERSE][WARN] SPDR excel fetch failed: {e}", file=sys.stderr)
        return []
    hdr_idx = _locate_header_row(raw)
    if hdr_idx is None:
        print("[UNIVERSE][WARN] SPDR excel header not found.", file=sys.stderr)
        return []
    # 以定位到的行作为列名，下一行开始是数据
    header = raw.iloc[hdr_idx].astype(str).str.strip().tolist()
    df = raw.iloc[hdr_idx + 1:].copy()
    df.columns = header
    # 优先精确列名
    for exact in ["Ticker", "Ticker Symbol", "Symbol"]:
        if exact in df.columns:
            tickers = df[exact].dropna().astype(str).tolist()
            return _normalize_list(tickers)
    # 次优：模糊匹配
    for c in df.columns:
        cl = str(c).lower()
        if "ticker" in cl or "symbol" in cl:
            tickers = df[c].dropna().astype(str).tolist()
            return _normalize_list(tickers)
    print("[UNIVERSE][WARN] SPDR excel has no ticker-like column.", file=sys.stderr)
    return []

def _extract_tickers_from_tables(tables: list[pd.DataFrame]) -> list[str]:
    out: list[str] = []
    for t in tables:
        # 统一列名到字符串
        cols = [str(c) for c in t.columns]
        hit = None
        # 先找标准 'Symbol'
        if "Symbol" in t.columns:
            hit = t["Symbol"]
        else:
            # 模糊匹配
            for c in t.columns:
                lc = str(c).lower()
                if "symbol" in lc or "ticker" in lc:
                    hit = t[c]
                    break
        if hit is not None:
            out.extend([str(x) for x in hit.dropna().tolist()])
    return _normalize_list(out)

# ========= 3) 聚合构建 =========
def _build_universe(snapshot: list[str], allow_net: bool) -> list[str]:
    base = _normalize_list(snapshot) if snapshot else []
    if len(base) >= 400 or not allow_net:
        uni = sorted(set(base))
        print(f"[UNIVERSE] using local snapshot: {len(uni)} tickers", file=sys.stderr)
        return uni

    agg: list[str] = base.copy()

    # a) SPDR 官方 Excel（优先）
    s500 = _extract_tickers_from_spdr_xlsx(SPY_XLSX)
    if s500:
        print(f"[UNIVERSE] SPY excel tickers: {len(s500)}", file=sys.stderr)
        agg.extend(s500)
    s400 = _extract_tickers_from_spdr_xlsx(MDY_XLSX)
    if s400:
        print(f"[UNIVERSE] MDY excel tickers: {len(s400)}", file=sys.stderr)
        agg.extend(s400)

    # b) Slickcharts（备用）
    if len(set(agg)) < 400:
        try:
            tables = _read_html_via_requests(SLICK_SP500)
            slick = _extract_tickers_from_tables(tables)
            print(f"[UNIVERSE] Slickcharts SP500 tickers: {len(slick)}", file=sys.stderr)
            agg.extend(slick)
        except Exception as e:
            print(f"[UNIVERSE][WARN] Slickcharts fetch failed: {e}", file=sys.stderr)

    # c) Wikipedia（最后兜底）
    if len(set(agg)) < 400:
        try:
            t500 = _read_html_via_requests(WIKI_SP500)
            w500 = _extract_tickers_from_tables(t500)
            print(f"[UNIVERSE] Wikipedia SP500 tickers: {len(w500)}", file=sys.stderr)
            agg.extend(w500)
        except Exception as e:
            print(f"[UNIVERSE][WARN] Wikipedia S&P500 fetch failed: {e}", file=sys.stderr)
        try:
            t400 = _read_html_via_requests(WIKI_SP400)
            w400 = _extract_tickers_from_tables(t400)
            print(f"[UNIVERSE] Wikipedia SP400 tickers: {len(w400)}", file=sys.stderr)
            agg.extend(w400)
        except Exception as e:
            print(f"[UNIVERSE][WARN] Wikipedia S&P400 fetch failed: {e}", file=sys.stderr)

    uni = sorted(set(agg))
    print(f"[UNIVERSE] union={len(uni)}", file=sys.stderr)
    if len(uni) >= 400:
        print("[UNIVERSE] Tip: copy these tickers back into SNAPSHOT to freeze offline.", file=sys.stderr)
    elif len(uni) < 50:
        print("[UNIVERSE][WARN] fetched too few; consider pasting your own list into SNAPSHOT and set ALLOW_NET=False.", file=sys.stderr)
    return uni

UNIVERSE: List[str] = _build_universe(SNAPSHOT, ALLOW_NET)

if __name__ == "__main__":
    import json
    print(f"Count={len(UNIVERSE)}")
    print(json.dumps(UNIVERSE, ensure_ascii=False, indent=2))
