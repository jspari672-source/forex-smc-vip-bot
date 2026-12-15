import os
import time
import json
import logging
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ---------------- SETTINGS ----------------
VOTE_MIN = 0.70        # kam se kam 70% indicators ek disha mein (34/48)
OPP_MAX = 0.15         # ulti disha ke indicators 15% se kam
FRESH_CANDLES = True   # late entry se bachne ke liye fresh signal filter
ADX_MIN = 18.0         # 15m chart par minimum trend strength
RR = (1.5, 2.5, 3.8)   # Target 1, Target 2, Target 3 Risk:Reward ratios
COOLDOWN_MINS = 120    # ek pair par repeat alert se bachne ka gap (minutes)

# Saare Major & Cross Forex Pairs (28 Pairs)
FOREX_PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD",
    "EURGBP", "EURJPY", "EURCHF", "EURAUD", "EURCAD", "EURNZD",
    "GBPJPY", "GBPCHF", "GBPAUD", "GBPCAD", "GBPNZD",
    "AUDJPY", "AUDCHF", "AUDCAD", "AUDNZD",
    "CADJPY", "CADCHF", "CHFJPY", "NZDJPY", "NZDCHF", "NZDCAD"
]

# Telegram Credentials
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "9205333567:AAE0eDaA-7SOXPIaI3b34vpwj6qGLhgvDfE").strip()
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "8614440597").strip()

STATE_FILE = Path(__file__).resolve().parent / "forex_full_state.json"

GROUPS = {
    "Trend": ["ema9_21", "ema21_50", "sma20_50", "ema200", "supertrend", "psar", "ichimoku", "di", "linreg"],
    "Momentum": ["macd", "macd_hist", "rsi", "stoch", "cci", "willr", "roc", "ao"],
    "Bands": ["bb", "keltner", "donchian"],
    "PriceAction": ["ha", "three_candles", "structure", "pivot"],
}

STATS = {
    "data_ok": 0, "no_data": 0, "nan": 0, "rej_session": 0,
    "rej_agreement": 0, "rej_not_fresh": 0, "rej_adx": 0,
    "rej_candle": 0, "rej_candle_dir": 0, "rej_rsi_extreme": 0, "signals": 0
}


# ---------------- HELPER FUNCTIONS ----------------
def now_ist():
    return datetime.now(timezone(timedelta(hours=5, minutes=30)))


def pip_size(pair):
    return 0.01 if pair.endswith("JPY") else 0.0001


def fmt(pair, val):
    return f"{val:.3f}" if pair.endswith("JPY") else f"{val:.5f}"


def session_info():
    dt = now_ist()
    if dt.weekday() == 5 or (dt.weekday() == 6 and dt.hour < 3):
        return False, "Weekend Closed", 0
    hr = dt.hour + dt.minute / 60.0
    if 12.5 <= hr < 17.5:
        return True, "London Session", 0.2
    elif 17.5 <= hr < 22.5:
        return True, "London / NY Overlap", 0.5
    elif 22.5 <= hr or hr < 3.5:
        return True, "New York Session", 0.2
    else:
        return True, "Asian / Tokyo Session", 0.0


def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {"last_sent": {}}


def save_state(state):
    try:
        STATE_FILE.write_text(json.dumps(state, indent=2))
    except Exception as e:
        logging.warning("State save error: %s", e)


def send_telegram(text):
    if not TG_TOKEN or not TG_CHAT_ID:
        logging.warning("TELEGRAM_BOT_TOKEN ya TELEGRAM_CHAT_ID missing hai!")
        return False
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": TG_CHAT_ID, "text": text, "parse_mode": "HTML"}, timeout=15)
        if r.status_code == 200:
            return True
        logging.error("Telegram API error %s: %s", r.status_code, r.text)
    except Exception as e:
        logging.error("Telegram send failed: %s", e)
    return False


# ---------------- DATA & BASE INDICATORS ----------------
def fetch_5m(pair):
    ticker = f"{pair}=X"
    try:
        df = yf.download(ticker, period="7d", interval="5m", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0].lower() for c in df.columns]
        else:
            df.columns = [str(c).lower() for c in df.columns]
        df = df[["open", "high", "low", "close"]].dropna()
        return df
    except Exception as e:
        logging.warning("Fetch failed for %s: %s", pair, e)
        return None


def resample15(df5):
    return df5.resample("15min").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last"
    }).dropna()


def add_ind(df):
    df = df.copy()
    h, l, c = df["high"], df["low"], df["close"]
    df["ema9"] = c.ewm(span=9, adjust=False).mean()
    df["ema21"] = c.ewm(span=21, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()

    d = c.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    rs = up.ewm(alpha=1/14, adjust=False).mean() / dn.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    df["rsi"] = 100 - 100 / (1 + rs)

    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()

    up_m, dn_m = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=df.index)
    pdi = 100 * pdm.ewm(alpha=1/14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    mdi = 100 * mdm.ewm(alpha=1/14, adjust=False).mean() / df["atr"].replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()

    hl2 = (h + l) / 2
    atr10 = tr.ewm(alpha=1/10, adjust=False).mean()
    ub = (hl2 + 3.0 * atr10).values
    lb = (hl2 - 3.0 * atr10).values
    cv = c.values
    st_dir = np.ones(len(df), dtype=int)
    fub, flb = ub.copy(), lb.copy()
    for i in range(1, len(df)):
        fub[i] = ub[i] if (ub[i] < fub[i-1] or cv[i-1] > fub[i-1]) else fub[i-1]
        flb[i] = lb[i] if (lb[i] > flb[i-1] or cv[i-1] < flb[i-1]) else flb[i-1]
        if st_dir[i-1] == 1:
            st_dir[i] = -1 if cv[i] < flb[i] else 1
        else:
            st_dir[i] = 1 if cv[i] > fub[i] else -1
    df["st_dir"] = st_dir
    return df


# ---------------- 48-INDICATOR FULL CONFLUENCE LOGIC ----------------
def psar(high, low, af0=0.02, afmax=0.2):
    n = len(high)
    ps = np.zeros(n); ps[0] = low[0]
    bull, af, ep = True, af0, high[0]
    for i in range(1, n):
        ps[i] = ps[i-1] + af * (ep - ps[i-1])
        if bull:
            ps[i] = min(ps[i], low[i-1], low[i-2] if i >= 2 else low[i-1])
            if low[i] < ps[i]:
                bull, ps[i], ep, af = False, ep, low[i], af0
            elif high[i] > ep:
                ep, af = high[i], min(af + af0, afmax)
        else:
            ps[i] = max(ps[i], high[i-1], high[i-2] if i >= 2 else high[i-1])
            if high[i] > ps[i]:
                bull, ps[i], ep, af = True, ep, high[i], af0
            elif low[i] < ep:
                ep, af = low[i], min(af + af0, afmax)
    return ps


def extra(df):
    df = df.copy()
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    df["sma20"], df["sma50"] = c.rolling(20).mean(), c.rolling(50).mean()
    df["psar"] = psar(h.values, l.values)
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    df["spanA"] = ((tenkan + kijun) / 2).shift(26)
    df["spanB"] = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    up, dn = h.diff(), -l.diff()
    atr = df["atr"].replace(0, np.nan)
    df["pdi"] = 100 * pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr
    df["mdi"] = 100 * pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr
    x = np.arange(20) - 9.5
    df["linreg"] = c.rolling(20).apply(lambda y: (x * y).sum() / (x ** 2).sum(), raw=True)
    ll14, hh14 = l.rolling(14).min(), h.rolling(14).max()
    rngs = (hh14 - ll14).replace(0, np.nan)
    df["stk"] = 100 * (c - ll14) / rngs
    df["std"] = df["stk"].rolling(3).mean()
    tp = (h + l + c) / 3
    mad = tp.rolling(20).apply(lambda y: np.abs(y - y.mean()).mean(), raw=True).replace(0, np.nan)
    df["cci"] = (tp - tp.rolling(20).mean()) / (0.015 * mad)
    df["willr"] = -100 * (hh14 - c) / rngs
    df["roc"] = c.pct_change(10)
    hl2 = (h + l) / 2
    df["ao"] = hl2.rolling(5).mean() - hl2.rolling(34).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std().replace(0, np.nan)
    df["pctb"] = (c - (mid - 2 * sd)) / (4 * sd)
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["don_mid"] = (h.rolling(20).max() + l.rolling(20).min()) / 2
    hac = ((o + h + l + c) / 4).values
    hao = np.zeros(len(df)); hao[0] = (o.iloc[0] + c.iloc[0]) / 2
    for i in range(1, len(df)):
        hao[i] = (hao[i-1] + hac[i-1]) / 2
    df["ha_c"], df["ha_o"] = hac, hao
    df["hh10"], df["ll10"] = h.rolling(10).max(), l.rolling(10).min()
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    piv = ((daily["high"] + daily["low"] + daily["close"]) / 3).shift(1)
    df["pivot"] = piv.reindex(df.index, method="ffill")
    return df


def sg(up, dn):
    return pd.Series(np.where(up, 1, np.where(dn, -1, 0)), index=up.index)


def votes(d):
    c = d["close"]
    hist = d["macd"] - d["macd_sig"]
    v = pd.DataFrame(index=d.index)
    v["ema9_21"] = sg(d["ema9"] > d["ema21"], d["ema9"] < d["ema21"])
    v["ema21_50"] = sg(d["ema21"] > d["ema50"], d["ema21"] < d["ema50"])
    v["sma20_50"] = sg(d["sma20"] > d["sma50"], d["sma20"] < d["sma50"])
    v["ema200"] = sg(c > d["ema200"], c < d["ema200"])
    v["supertrend"] = sg(d["st_dir"] == 1, d["st_dir"] == -1)
    v["psar"] = sg(c > d["psar"], c < d["psar"])
    top, bot = d[["spanA", "spanB"]].max(axis=1), d[["spanA", "spanB"]].min(axis=1)
    v["ichimoku"] = sg((c > top) & top.notna(), (c < bot) & bot.notna())
    v["di"] = sg(d["pdi"] > d["mdi"], d["pdi"] < d["mdi"])
    v["linreg"] = sg(d["linreg"] > 0, d["linreg"] < 0)
    v["macd"] = sg(d["macd"] > d["macd_sig"], d["macd"] < d["macd_sig"])
    v["macd_hist"] = sg((hist > 0) & (hist > hist.shift(1)), (hist < 0) & (hist < hist.shift(1)))
    v["rsi"] = sg((d["rsi"] > 55) & (d["rsi"] < 75), (d["rsi"] < 45) & (d["rsi"] > 25))
    v["stoch"] = sg((d["stk"] > d["std"]) & (d["stk"] < 85), (d["stk"] < d["std"]) & (d["stk"] > 15))
    v["cci"] = sg(d["cci"] > 0, d["cci"] < 0)
    v["willr"] = sg(d["willr"] > -50, d["willr"] < -50)
    v["roc"] = sg(d["roc"] > 0, d["roc"] < 0)
    v["ao"] = sg((d["ao"] > 0) & (d["ao"] > d["ao"].shift(1)), (d["ao"] < 0) & (d["ao"] < d["ao"].shift(1)))
    v["bb"] = sg((d["pctb"] > 0.5) & (d["pctb"] < 1.0), (d["pctb"] < 0.5) & (d["pctb"] > 0))
    v["keltner"] = sg(c > d["ema20"], c < d["ema20"])
    v["donchian"] = sg(c > d["don_mid"], c < d["don_mid"])
    v["ha"] = sg(d["ha_c"] > d["ha_o"], d["ha_c"] < d["ha_o"])
    v["three_candles"] = sg((c > c.shift(1)) & (c.shift(1) > c.shift(2)), (c < c.shift(1)) & (c.shift(1) < c.shift(2)))
    v["structure"] = sg((d["hh10"] > d["hh10"].shift(10)) & (d["ll10"] > d["ll10"].shift(10)),
                        (d["hh10"] < d["hh10"].shift(10)) & (d["ll10"] < d["ll10"].shift(10)))
    v["pivot"] = sg(c > d["pivot"], c < d["pivot"])
    return v


def analyze_full(pair, df5_raw):
    ok, sess_name, sess_bonus = session_info()
    if not ok:
        STATS["rej_session"] += 1
        return None
    if df5_raw is None or len(df5_raw) < 300:
        STATS["no_data"] += 1
        return None
    d5 = extra(add_ind(df5_raw.iloc[:-1]))
    d15 = extra(add_ind(resample15(df5_raw).iloc[:-1]))
    if len(d15) < 80:
        STATS["no_data"] += 1
        return None
    v5 = votes(d5)
    v15 = votes(d15).shift(1).reindex(d5.index, method="ffill").add_prefix("h_")
    vall = pd.concat([v5, v15], axis=1).fillna(0)
    total = vall.shape[1]
    buy = (vall == 1).sum(axis=1) / total
    sell = (vall == -1).sum(axis=1) / total
    c, h = d5.iloc[-1], d15.iloc[-1]
    if any(pd.isna(c[k]) for k in ["atr", "rsi", "adx"]) or pd.isna(h["adx"]):
        STATS["nan"] += 1
        return None
    STATS["data_ok"] += 1
    b, s = float(buy.iloc[-1]), float(sell.iloc[-1])
    logging.info("AGREE %-7s buy=%3.0f%% sell=%3.0f%%", pair, b * 100, s * 100)

    if b >= VOTE_MIN and s <= OPP_MAX:
        long = True
    elif s >= VOTE_MIN and b <= OPP_MAX:
        long = False
    else:
        STATS["rej_agreement"] += 1
        return None

    ser = buy if long else sell
    if FRESH_CANDLES and not (ser.iloc[-4:-1] < VOTE_MIN).any():
        STATS["rej_not_fresh"] += 1
        return None
    if h["adx"] < ADX_MIN:
        STATS["rej_adx"] += 1
        return None

    rng, body = c["high"] - c["low"], abs(c["close"] - c["open"])
    if rng <= 0 or body / rng < 0.30 or rng > 3.0 * c["atr"]:
        STATS["rej_candle"] += 1
        return None
    if (long and c["close"] <= c["open"]) or ((not long) and c["close"] >= c["open"]):
        STATS["rej_candle_dir"] += 1
        return None
    if (long and c["rsi"] > 76) or ((not long) and c["rsi"] < 24):
        STATS["rej_rsi_extreme"] += 1
        return None

    agree = b if long else s
    last = vall.iloc[-1]
    want = 1 if long else -1
    gtxt = []
    for g, names in GROUPS.items():
        cols = [n for n in names] + ["h_" + n for n in names]
        gtxt.append(f"{g} {int((last[cols] == want).sum())}/{len(cols)}")
    n_agree = int((last == want).sum())

    entry, atr = float(c["close"]), float(c["atr"])
    swing = float(d5.iloc[-7:-1]["low"].min()) if long else float(d5.iloc[-7:-1]["high"].max())
    raw = (entry - (swing - 0.2 * atr)) if long else ((swing + 0.2 * atr) - entry)
    risk = min(max(raw, 1.2 * atr), 2.5 * atr)
    sgn = 1 if long else -1
    sl = entry - sgn * risk
    t1, t2, t3 = (entry + sgn * risk * r for r in RR)
    bucket = "90%+" if agree >= 0.9 else ("80-89%" if agree >= 0.8 else "70-79%")
    STATS["signals"] += 1

    return {
        "pair": pair,
        "side": "BUY" if long else "SELL",
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t2": t2,
        "t3": t3,
        "risk_pips": risk / pip_size(pair),
        "score": min(round(7 + agree * 3 + sess_bonus, 1), 9.8),
        "setup": f"Agreement {bucket}",
        "session": sess_name,
        "agree_txt": f"{n_agree}/{total} indicators ({agree*100:.0f}%)",
        "groups": " | ".join(gtxt)
    }


def msg_full(s):
    e = "🟢" if s["side"] == "BUY" else "🔴"
    pp, f = pip_size(s["pair"]), (lambda v: fmt(s["pair"], v))
    return (
        f"{e} <b>FULL-CONFLUENCE SIGNAL — {s['pair']}</b>\n\n"
        f"📈 Action: <b>{s['side']}</b>\n"
        f"🗳️ Agreement: <b>{s['agree_txt']}</b>\n"
        f"⭐ Score: <b>{s['score']}/10</b>\n"
        f"🎯 Entry: <b>{f(s['entry'])}</b>\n\n"
        f"✅ Target 1: <b>{f(s['t1'])}</b> (+{abs(s['t1']-s['entry'])/pp:.1f} pips)\n"
        f"✅ Target 2: <b>{f(s['t2'])}</b> (+{abs(s['t2']-s['entry'])/pp:.1f} pips)\n"
        f"✅ Target 3: <b>{f(s['t3'])}</b> (+{abs(s['t3']-s['entry'])/pp:.1f} pips)\n"
        f"🛡️ Stop-Loss: <b>{f(s['sl'])}</b> (-{s['risk_pips']:.1f} pips)\n\n"
        f"📐 {s['groups']}\n"
        f"🕒 Session: <i>{s['session']}</i>\n"
        f"⏰ {now_ist().strftime('%I:%M %p IST')}\n\n"
        f"💡 <i>T1 par aadhi position book karke SL entry par laayein. 1% risk. Ye guarantee nahi hai.</i>"
    )


def run_scanner():
    ok, sess_name, _ = session_info()
    if not ok:
        logging.info("Forex market band hai (%s). Scan skip.", sess_name)
        return

    state = load_state()
    last_sent = state.get("last_sent", {})
    now_ts = time.time()

    for pair in FOREX_PAIRS:
        prev_ts = last_sent.get(pair, 0)
        if now_ts - prev_ts < COOLDOWN_MINS * 60:
            continue

        df5 = fetch_5m(pair)
        sig = analyze_full(pair, df5)
        if sig:
            sent = send_telegram(msg_full(sig))
            if sent:
                last_sent[pair] = now_ts
                state["last_sent"] = last_sent
                save_state(state)
                logging.info("SIGNAL SENT: %s %s", pair, sig["side"])
        time.sleep(0.5)

    logging.info("SCAN DONE | Stats: %s", STATS)


def run_forever():
    while True:
        run_scanner()
        time.sleep(300)


if __name__ == "__main__":
    if os.getenv("GITHUB_ACTIONS") == "true":
        run_scanner()
    else:
        run_forever()
