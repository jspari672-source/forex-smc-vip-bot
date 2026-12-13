
"""
COINPULSE 360 INTRADAY PRO BOT  (15m entry | 1H + 4H trend | Liquidity Sweep)
- Signal bot + built-in BACKTEST. Ye khud trade nahi karta.
- Default: sirf LONG (spot). SHORT ke liye ALLOW_SHORT=1 (futures, deen ke hisab se aalim se poochein).
Run:  python bot.py --once            (cron: har 10 min)
      python bot.py --loop            (server par lagatar)
      python bot.py --backtest BTCUSDT 90   (pichhle 90 din ka test)
"""
import os, sys, json, time, logging, argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
TOKEN = os.getenv("TELEGRAM_TOKEN", "9205333567:AAE0eDaA-7SOXPIaI3b34vpwj6qGLhgvDfE").strip()
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "8614440597").strip()
CAPITAL = float(os.getenv("CAPITAL", "1000"))
RISK_PCT = float(os.getenv("RISK_PCT", "1.0"))
ALLOW_SHORT = os.getenv("ALLOW_SHORT", "0") == "1"

STATE_FILE = BASE_DIR / "intraday_state.json"
IST = timezone(timedelta(hours=5, minutes=30))

MIN_SCORE = int(os.getenv("MIN_SCORE", "8"))
DAILY_LIMIT = 15
SIGNALS_PER_SCAN = 3
SCAN_EVERY_SEC = 600
COOLDOWN_H = 3
SWEEP_LOOKBACK = 24
MAX_RISK_ATR = 2.5
MIN_RISK_ATR = 1.0
T_R = (1.5, 2.5, 4.0)
T_SPLIT = (0.5, 0.25, 0.25)
TIME_STOP_BARS = 48
FEE = 0.001
SLIP = 0.0005

COINS = ["BTC","ETH","SOL","BNB","XRP","DOGE","ADA","TRX","AVAX","LINK","DOT","LTC","BCH","NEAR",
         "SUI","APT","ARB","OP","INJ","AAVE","UNI","ATOM","FIL","HBAR","XLM","ETC","RENDER","FET",
         "TIA","SEI","ONDO","PEPE","WIF","TAO"]
PAIRS = [c + "USDT" for c in COINS]

E_STOP = "\U0001F6D1"
E_LOCK = "\U0001F512"
E_GREEN = "\U0001F7E2"
E_RED = "\U0001F534"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

TF = {"15m": ("15m", "15min", "15m", 900), "1h": ("1h", "1hour", "1H", 3600), "4h": ("4h", "4hour", "4H", 14400)}


def now_ist():
    return datetime.now(IST)


# ---------------- DATA ----------------
def _clean(df):
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["ts"] = df["ts"].astype("int64")
    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return df[["ts", "open", "high", "low", "close", "volume"]]


def _binance(sym, tf, limit, start=None):
    p = {"symbol": sym, "interval": TF[tf][0], "limit": limit}
    if start:
        p["startTime"] = int(start)
    r = requests.get("https://api.binance.com/api/v3/klines", params=p, timeout=8)
    r.raise_for_status()
    raw = r.json()
    if not raw:
        return None
    df = pd.DataFrame(raw).iloc[:, :6]
    df.columns = ["ts", "open", "high", "low", "close", "volume"]
    return _clean(df)


def _okx(sym, tf, limit):
    r = requests.get("https://www.okx.com/api/v5/market/candles",
                     params={"instId": sym.replace("USDT", "-USDT"), "bar": TF[tf][2], "limit": str(min(limit, 300))}, timeout=8)
    raw = r.json().get("data", [])
    if not raw:
        return None
    df = pd.DataFrame(raw).iloc[:, :6]
    df.columns = ["ts", "open", "high", "low", "close", "volume"]
    return _clean(df)


def _kucoin(sym, tf, limit):
    end = int(time.time())
    start = end - limit * TF[tf][3]
    r = requests.get("https://api.kucoin.com/api/v1/market/candles",
                     params={"type": TF[tf][1], "symbol": sym.replace("USDT", "-USDT"), "startAt": start, "endAt": end}, timeout=8)
    raw = r.json().get("data", [])
    if not raw:
        return None
    df = pd.DataFrame(raw).iloc[:, :6]
    df.columns = ["ts", "open", "close", "high", "low", "volume"]
    df["ts"] = df["ts"].astype("int64") * 1000
    return _clean(df)


def fetch(sym, tf, limit=300):
    for fn in (_binance, _okx, _kucoin):
        try:
            df = fn(sym, tf, limit)
            if df is not None and len(df) > 60:
                cutoff = (time.time() * 1000) - TF[tf][3] * 1000
                return df[df["ts"] <= cutoff].reset_index(drop=True)
        except Exception:
            continue
    return None


# ---------------- INDICATORS ----------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def add_base(df):
    c, h, l = df["close"], df["high"], df["low"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ema20"] = ema(c, 20)
    df["ema50"] = ema(c, 50)
    df["ema200"] = ema(c, 200)
    m = ema(c, 12) - ema(c, 26)
    df["hist"] = m - m.ewm(span=9, adjust=False).mean()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    ls = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + g / ls.replace(0, np.nan))
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    df["vol_ratio"] = df["volume"] / df["volume"].rolling(20).mean().replace(0, np.nan)
    day = pd.to_datetime(df["ts"], unit="ms").dt.date
    tp = (h + l + c) / 3
    df["vwap"] = (tp * df["volume"]).groupby(day).cumsum() / df["volume"].groupby(day).cumsum().replace(0, np.nan)
    return df


def htf_trend(df, dur_ms):
    df = df.copy()
    df["ema50"], df["ema200"] = ema(df["close"], 50), ema(df["close"], 200)
    up = (df["close"] > df["ema50"]) & (df["ema50"] > df["ema200"])
    dn = (df["close"] < df["ema50"]) & (df["ema50"] < df["ema200"])
    return pd.DataFrame({"avail": df["ts"] + dur_ms, "up": up.astype(int), "dn": dn.astype(int)})


def build(df15, df1h, df4h):
    df = add_base(df15.copy())
    for name, h, dur in (("h1", df1h, 3600_000), ("h4", df4h, 14400_000)):
        t = htf_trend(h, dur).rename(columns={"up": name + "_up", "dn": name + "_dn"})
        df = pd.merge_asof(df.sort_values("ts"), t.sort_values("avail"), left_on="ts", right_on="avail", direction="backward").drop(columns="avail")
    L = SWEEP_LOOKBACK
    lo_lvl = df["low"].rolling(L).min().shift(1)
    hi_lvl = df["high"].rolling(L).max().shift(1)
    sw_l = (df["low"] < lo_lvl) & (df["close"] > lo_lvl)
    sw_s = (df["high"] > hi_lvl) & (df["close"] < hi_lvl)
    df["sweep_long"] = sw_l.rolling(3, min_periods=1).max().astype(bool)
    df["sweep_short"] = sw_s.rolling(3, min_periods=1).max().astype(bool)
    df["sw_low"] = df["low"].where(sw_l).rolling(3, min_periods=1).min()
    df["sw_high"] = df["high"].where(sw_s).rolling(3, min_periods=1).max()
    body = (df["close"] - df["open"])
    df["disp_long"] = (body >= 0.4 * df["atr"])
    df["disp_short"] = (-body >= 0.4 * df["atr"])
    return df


def score_row(r, long):
    s = 2 + 2 + 2
    s += 1 if (r["hist"] > 0 if long else r["hist"] < 0) else 0
    s += 1 if ((45 <= r["rsi"] <= 68) if long else (32 <= r["rsi"] <= 55)) else 0
    s += 1 if r["adx"] >= 20 else 0
    s += 1 if r["vol_ratio"] >= 1.3 else 0
    return s


def signal_at(df, i):
    r = df.iloc[i]
    need = ["atr", "ema20", "rsi", "adx", "vwap", "vol_ratio", "h1_up", "h4_up"]
    if r[need].isna().any() or r["atr"] <= 0:
        return None
    entry, atr = float(r["close"]), float(r["atr"])
    res = None
    if r["sweep_long"] and r["disp_long"] and r["h1_up"] == 1 and r["h4_up"] == 1 and entry > r["vwap"] and entry > r["ema20"]:
        sl = float(r["sw_low"]) - 0.3 * atr
        if entry - sl < MIN_RISK_ATR * atr:
            sl = entry - MIN_RISK_ATR * atr
        risk = entry - sl
        if risk <= MAX_RISK_ATR * atr:
            res = ("LONG", entry, sl, risk, score_row(r, True))
    if res is None and ALLOW_SHORT and r["sweep_short"] and r["disp_short"] and r["h1_dn"] == 1 and r["h4_dn"] == 1 and entry < r["vwap"] and entry < r["ema20"]:
        sl = float(r["sw_high"]) + 0.3 * atr
        if sl - entry < MIN_RISK_ATR * atr:
            sl = entry + MIN_RISK_ATR * atr
        risk = sl - entry
        if risk <= MAX_RISK_ATR * atr:
            res = ("SHORT", entry, sl, risk, score_row(r, False))
    if res is None or res[4] < MIN_SCORE:
        return None
    side, entry, sl, risk, sc = res
    k = 1 if side == "LONG" else -1
    return {"side": side, "entry": entry, "sl": sl, "risk": risk, "score": sc,
            "targets": [entry + k * x * risk for x in T_R], "rsi": round(float(r["rsi"]), 1),
            "adx": round(float(r["adx"]), 1), "vol": round(float(r["vol_ratio"]), 2)}


# ---------------- BACKTEST ----------------
def simulate(df, sig, i):
    k = 1 if sig["side"] == "LONG" else -1
    e, sl, risk = sig["entry"], sig["sl"], sig["risk"]
    tg = sig["targets"]
    left, got, cur_sl, hit = 1.0, 0.0, sl, 0
    last = min(i + TIME_STOP_BARS, len(df) - 1)
    for j in range(i + 1, last + 1):
        hi, lo = df["high"].iloc[j], df["low"].iloc[j]
        stop_hit = lo <= cur_sl if k == 1 else hi >= cur_sl
        if stop_hit:
            got += left * (k * (cur_sl - e) / risk)
            left = 0
            break
        for n in range(hit, 3):
            t_hit = hi >= tg[n] if k == 1 else lo <= tg[n]
            if t_hit:
                got += T_SPLIT[n] * T_R[n]
                left -= T_SPLIT[n]
                hit = n + 1
                if n == 0:
                    cur_sl = e
            else:
                break
        if hit == 3:
            left = 0
            break
    if left > 1e-9:
        got += left * (k * (df["close"].iloc[last] - e) / risk)
    cost = 2 * (FEE + SLIP) * e / risk
    return got - cost, last


def fetch_history(sym, tf, days):
    out, start = [], int((time.time() - days * 86400) * 1000)
    while True:
        d = _binance(sym, tf, 1000, start)
        if d is None or d.empty:
            break
        out.append(d)
        nxt = int(d["ts"].iloc[-1]) + 1
        if nxt <= start or len(d) < 1000:
            break
        start = nxt
    return pd.concat(out).drop_duplicates("ts").reset_index(drop=True) if out else None


def backtest(sym, days):
    d15, d1h, d4h = (fetch_history(sym, t, days + (30 if t != "15m" else 0)) for t in ("15m", "1h", "4h"))
    if d15 is None or d1h is None or d4h is None:
        print("Data nahi mila")
        return
    df = build(d15, d1h, d4h)
    rs, i = [], 250
    while i < len(df) - 2:
        s = signal_at(df, i)
        if s:
            r, last = simulate(df, s, i)
            rs.append(r)
            i = last + 1
        else:
            i += 1
    if not rs:
        print("Koi trade nahi bana")
        return
    a = np.array(rs)
    eq = np.cumsum(a)
    dd = (np.maximum.accumulate(eq) - eq).max()
    pf = a[a > 0].sum() / abs(a[a < 0].sum()) if (a < 0).any() else float("inf")
    print(f"{sym} | {days} din | trades: {len(a)} | win%: {100*(a>0).mean():.1f} | avg R: {a.mean():.2f} | "
          f"total R: {a.sum():.1f} | profit factor: {pf:.2f} | max drawdown: {dd:.1f}R")


# ---------------- STATE / TELEGRAM ----------------
def load_state():
    today = now_ist().strftime("%Y-%m-%d")
    st = {"date": today, "count": 0, "cool": {}, "open": []}
    if STATE_FILE.exists():
        try:
            st.update(json.loads(STATE_FILE.read_text()))
        except Exception:
            pass
    if st["date"] != today:
        st["date"], st["count"] = today, 0
    return st


def save_state(st):
    STATE_FILE.write_text(json.dumps(st, indent=2))


def tg(msg):
    print(msg)
    if not TOKEN or not CHAT_ID:
        logging.warning("TELEGRAM_TOKEN / TELEGRAM_CHAT_ID set nahi hai")
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      json={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=15).raise_for_status()
    except Exception as e:
        logging.error("Telegram error: %s", e)


def fp(p):
    return f"{p:,.2f}" if p >= 1000 else f"{p:.4f}" if p >= 1 else f"{p:.8f}"


def analyze(pair):
    d15, d1h, d4h = fetch(pair, "15m", 400), fetch(pair, "1h", 400), fetch(pair, "4h", 300)
    if d15 is None or d1h is None or d4h is None:
        return None
    df = build(d15, d1h, d4h)
    s = signal_at(df, len(df) - 1)
    if s:
        s["pair"], s["ts"] = pair, int(df["ts"].iloc[-1])
    return s


def track_open(st):
    keep = []
    for t in st["open"]:
        df = fetch(t["pair"], "15m", 100)
        if df is None:
            keep.append(t)
            continue
        new = df[df["ts"] > t["last_ts"]]
        k = 1 if t["side"] == "LONG" else -1
        done = False
        for _, c in new.iterrows():
            if (k == 1 and c["low"] <= t["sl"]) or (k == -1 and c["high"] >= t["sl"]):
                tg(f"{E_STOP if t['hit']==0 else E_LOCK} {t['pair']} SL/Trail hit @ {fp(t['sl'])} (targets hit: {t['hit']}/3)")
                done = True
                break
            while t["hit"] < 3 and ((k == 1 and c["high"] >= t["targets"][t["hit"]]) or (k == -1 and c["low"] <= t["targets"][t["hit"]])):
                tg(f"\U0001F3AF {t['pair']} T{t['hit']+1} hit @ {fp(t['targets'][t['hit']])}")
                if t["hit"] == 0:
                    t["sl"] = t["entry"]
                t["hit"] += 1
            if t["hit"] == 3:
                done = True
                break
        if len(new):
            t["last_ts"] = int(new["ts"].iloc[-1])
        if (time.time() * 1000 - t["opened"]) > TIME_STOP_BARS * 900_000:
            done = True
            tg(f"\U000023F1 {t['pair']} time-stop: trade band karein (market price par)")
        if not done:
            keep.append(t)
    st["open"] = keep


def scan(st):
    track_open(st)
    if st["count"] >= DAILY_LIMIT:
        return
    todo = [p for p in PAIRS if time.time() - st["cool"].get(p, 0) > COOLDOWN_H * 3600
            and p not in [o["pair"] for o in st["open"]]]
    with ThreadPoolExecutor(max_workers=6) as ex:
        found = [s for s in ex.map(lambda p: _safe(analyze, p), todo) if s]
    logging.info("Scanned %d | signals %d", len(todo), len(found))
    if not found:
        return
    found.sort(key=lambda x: (-x["score"], -x["vol"]))
    slots = min(SIGNALS_PER_SCAN, DAILY_LIMIT - st["count"])
    for s in found[:slots]:
        send_signal(st, s)


def send_signal(st, s):
    st["count"] += 1
    st["cool"][s["pair"]] = time.time()
    qty = (CAPITAL * RISK_PCT / 100) / s["risk"]
    st["open"].append({"pair": s["pair"], "side": s["side"], "entry": s["entry"], "sl": s["sl"], "targets": s["targets"],
                       "hit": 0, "last_ts": s["ts"], "opened": int(time.time() * 1000)})
    pct = lambda x: abs(x - s["entry"]) / s["entry"] * 100
    msg = (f"{E_GREEN if s['side']=='LONG' else E_RED} <b>COINPULSE 360 INTRADAY PRO ({s['score']}/10)</b> #{st['count']}/{DAILY_LIMIT}\n\n"
           f"\U0001FA99 <b>{s['pair']}</b> | <b>{s['side']}</b> (Intraday, max 12h)\n"
           f"\U0001F4B0 Entry: <b>{fp(s['entry'])}</b>\n"
           f"\U0001F6E1 SL: <b>{fp(s['sl'])}</b> (-{pct(s['sl']):.2f}%)\n"
           f"\U0001F3AF T1 {fp(s['targets'][0])} (+{pct(s['targets'][0]):.2f}%) - 50% book, SL entry par\n"
           f"\U0001F3AF T2 {fp(s['targets'][1])} (+{pct(s['targets'][1]):.2f}%) - 25% book\n"
           f"\U0001F3AF T3 {fp(s['targets'][2])} (+{pct(s['targets'][2]):.2f}%) - 25% book\n"
           f"\U0001F4D0 Qty (risk {RISK_PCT}% of {CAPITAL:.0f}): <b>{qty:.4f}</b>\n"
           f"\U0001F4C8 ADX {s['adx']} | RSI {s['rsi']} | Vol x{s['vol']}\n"
           f"\U00002705 4H+1H trend, VWAP, 15m sweep + displacement\n"
           f"\U000026A0 Profit ki guarantee nahi. Sirf risk wali raqam lagayein.")
    tg(msg)


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:
        logging.debug("err %s", e)
        return None


def run_once():
    st = load_state()
    scan(st)
    save_state(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--backtest", nargs=2, metavar=("PAIR", "DAYS"))
    a = ap.parse_args()
    if a.test:
        tg("\U00002705 COINPULSE 360 test message: Telegram connection sahi hai.")
    elif a.backtest:
        backtest(a.backtest[0].upper(), int(a.backtest[1]))
    elif a.loop:
        while True:
            run_once()
            time.sleep(SCAN_EVERY_SEC)
    else:
        run_once()


if __name__ == "__main__":
    main()
