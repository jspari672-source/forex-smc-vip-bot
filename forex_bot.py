import os
import json
import time
import math
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import pytz

# ==========================================
# 1. TELEGRAM & A-TO-Z PRO CONFIGURATION
# ==========================================
BOT_TOKEN = os.getenv("FOREX_BOT_TOKEN", "9205333567:AAE0eDaA-7SOXPIaI3b34vpwj6qGLhgvDfE").strip()
CHAT_ID = os.getenv("FOREX_CHAT_ID", "8614440597").strip()

FOREX_PAIRS = {
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "USDJPY=X": "USD/JPY",
    "GBPJPY=X": "GBP/JPY",
    "EURJPY=X": "EUR/JPY",
    "USDCAD=X": "USD/CAD",
    "AUDUSD=X": "AUD/USD",
    "USDCHF=X": "USD/CHF",
    "NZDUSD=X": "NZD/USD",
    "EURGBP=X": "EUR/GBP",
    "GC=F": "XAU/USD (GOLD)"
}

IST = pytz.timezone("Asia/Kolkata")
MAX_SESSION_SEC = 1980        # 33 minutes continuous loop per GitHub run
SCAN_INTERVAL_SEC = 12        # Har 12 second mein fast live candle scan
GLOBAL_COOLDOWN_SEC = 600     # Exact 10 minute (600s) mein sirf 1 confirm signal
PAIR_COOLDOWN_SEC = 1800      # Ek hi pair par 30 minute tak repeat signal nahi
STATE_FILE = "forex_sniper_state.json"


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"last_global_ts": 0.0, "pair_last_ts": {}, "used_candles": {}}


def save_state(state):
    try:
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2)
    except Exception as e:
        print(f"State Save Error: {e}")


def send_telegram(message):
    print(message)
    if not BOT_TOKEN or not CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }
    try:
        requests.post(url, data=payload, timeout=10)
    except Exception as e:
        print(f"Telegram Error: {e}")


def is_forex_market_open():
    """Real Forex Market Hours (Mon 3:30 AM IST se Sat 3:00 AM IST tak 24x5)"""
    now_ist = datetime.now(IST)
    wd = now_ist.weekday()  # 0=Mon ... 4=Fri, 5=Sat, 6=Sun
    mins = now_ist.hour * 60 + now_ist.minute

    if wd == 6:
        return False
    if wd == 5 and mins >= (3 * 60):
        return False
    if wd == 0 and mins < (3 * 60 + 30):
        return False
    return True


def calculate_pro_indicators(df):
    close = df["Close"].squeeze().astype(float)
    high = df["High"].squeeze().astype(float)
    low = df["Low"].squeeze().astype(float)
    open_p = df["Open"].squeeze().astype(float)

    # 1. EMA 9, 21, 50 Ribbon
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    # 2. RSI (14) - Wilder Smoothing
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # 3. Stochastic Oscillator (14, 3)
    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    stoch_k = 100 * (close - low14) / (high14 - low14).replace(0, np.nan)
    stoch_d = stoch_k.rolling(3).mean()

    # 4. Bollinger Bands (20, 2)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + (2.0 * bb_std)
    bb_lower = bb_mid - (2.0 * bb_std)

    # 5. MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    # 6. ATR (14) & True Supertrend (10, 3.0)
    prev_c = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_c).abs(),
        (low - prev_c).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()

    hl2 = (high + low) / 2.0
    upper_basic = hl2 + (3.0 * atr)
    lower_basic = hl2 - (3.0 * atr)
    upper_band = upper_basic.copy()
    lower_band = lower_basic.copy()
    st_dir = pd.Series(1, index=df.index)

    for i in range(1, len(df)):
        if upper_basic.iloc[i] < upper_band.iloc[i - 1] or close.iloc[i - 1] > upper_band.iloc[i - 1]:
            upper_band.iloc[i] = upper_basic.iloc[i]
        else:
            upper_band.iloc[i] = upper_band.iloc[i - 1]

        if lower_basic.iloc[i] > lower_band.iloc[i - 1] or close.iloc[i - 1] < lower_band.iloc[i - 1]:
            lower_band.iloc[i] = lower_basic.iloc[i]
        else:
            lower_band.iloc[i] = lower_band.iloc[i - 1]

        if st_dir.iloc[i - 1] == 1:
            st_dir.iloc[i] = -1 if close.iloc[i] < lower_band.iloc[i] else 1
        else:
            st_dir.iloc[i] = 1 if close.iloc[i] > upper_band.iloc[i] else -1

    # 7. ADX (14)
    up = high.diff()
    dn = -low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr.replace(0, np.nan)
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / 14, adjust=False).mean()

    return pd.DataFrame({
        "Open": open_p,
        "High": high,
        "Low": low,
        "Close": close,
        "EMA9": ema9,
        "EMA21": ema21,
        "EMA50": ema50,
        "RSI": rsi,
        "STOCH_K": stoch_k,
        "STOCH_D": stoch_d,
        "BB_MID": bb_mid,
        "BB_UPPER": bb_upper,
        "BB_LOWER": bb_lower,
        "MACD_HIST": macd_hist,
        "ATR": atr,
        "ST_DIR": st_dir,
        "ADX": adx
    }).dropna()


def get_htf_bias(symbol):
    """15m + 1H Dual Higher Timeframe Trend Confirmation"""
    try:
        df_15m = yf.download(tickers=symbol, period="2d", interval="15m", progress=False)
        df_1h = yf.download(tickers=symbol, period="5d", interval="1h", progress=False)
        if df_15m is None or len(df_15m) < 55 or df_1h is None or len(df_1h) < 55:
            return 0

        d15 = calculate_pro_indicators(df_15m)
        d1h = calculate_pro_indicators(df_1h)
        if len(d15) < 5 or len(d1h) < 5:
            return 0

        c15 = d15.iloc[-2]
        c1h = d1h.iloc[-2]

        bull_15m = c15["Close"] > c15["EMA50"] and c15["EMA21"] > c15["EMA50"] and c15["ST_DIR"] == 1
        bull_1h = c1h["Close"] > c1h["EMA21"] and c1h["ST_DIR"] == 1

        bear_15m = c15["Close"] < c15["EMA50"] and c15["EMA21"] < c15["EMA50"] and c15["ST_DIR"] == -1
        bear_1h = c1h["Close"] < c1h["EMA21"] and c1h["ST_DIR"] == -1

        if bull_15m and bull_1h:
            return 1
        elif bear_15m and bear_1h:
            return -1
        return 0
    except Exception:
        return 0


def analyze_pro_setup(symbol, pair_name, htf_trend, last_used_candle):
    """A-to-Z Pro Confirm Engine (5m + 15m + 1H + SMC + Anti-Trap)"""
    try:
        df = yf.download(tickers=symbol, period="1d", interval="5m", progress=False)
        if df is None or len(df) < 60:
            return None

        data = calculate_pro_indicators(df)
        if len(data) < 35:
            return None

        # Closed Confirmed Candles Only
        c0 = data.iloc[-2]  # Last closed confirm candle
        c1 = data.iloc[-3]  # Previous candle
        c2 = data.iloc[-4]  # 2 candles ago
        candle_id = str(c0.name)

        # 1. Duplicate Candle & Stale Feed Guard
        if last_used_candle == candle_id:
            return None

        now_utc = pd.Timestamp.now(tz="UTC")
        c0_ts = c0.name if c0.name.tzinfo is not None else c0.name.tz_localize("UTC")
        if (now_utc - c0_ts).total_seconds() > 720:  # 12 min se purani candle skip
            return None

        atr = float(c0["ATR"])
        body_size = abs(c0["Close"] - c0["Open"])
        candle_range = c0["High"] - c0["Low"]
        adx_val = float(c0["ADX"])

        # 2. Strict Sideways / Weak Candle Reject (ADX >= 22.0)
        if atr <= 0 or candle_range <= 0:
            return None
        if body_size < (atr * 0.35) or (body_size / candle_range) < 0.45:
            return None
        if adx_val < 22.0:
            return None

        # Dynamic Support & Resistance (Last 30 closed candles)
        recent = data.iloc[-32:-2]
        resistance = float(recent["High"].max())
        support = float(recent["Low"].min())
        if (resistance - support) <= 0:
            return None

        is_jpy = "JPY" in pair_name
        is_gold = "GOLD" in pair_name
        decimals = 2 if is_gold else (3 if is_jpy else 5)
        pip_mult = 10 if is_gold else (100 if is_jpy else 10000)
        entry = float(c0["Close"])

        # SMC & Price Action Detectors
        bull_ob = (c1["Close"] < c1["Open"]) and (c0["Close"] > c0["Open"]) and (c0["Close"] > c1["High"])
        bear_ob = (c1["Close"] > c1["Open"]) and (c0["Close"] < c0["Open"]) and (c0["Close"] < c1["Low"])

        bull_fvg = c0["Low"] > c2["High"]
        bear_fvg = c0["High"] < c2["Low"]

        bull_sweep = (c0["Low"] < support and c0["Close"] > support) or (c1["Low"] < support and c1["Close"] > support)
        bear_sweep = (c0["High"] > resistance and c0["Close"] < resistance) or (c1["High"] > resistance and c1["Close"] < resistance)

        ema_bounce_buy = (c0["Low"] <= c0["EMA21"]) and (c0["Close"] > c0["EMA9"]) and (c0["Close"] > c0["Open"])
        ema_bounce_sell = (c0["High"] >= c0["EMA21"]) and (c0["Close"] < c0["EMA9"]) and (c0["Close"] < c0["Open"])

        sr_break_up = (c0["Close"] > resistance) and (c1["Close"] <= resistance)
        sr_break_dn = (c0["Close"] < support) and (c1["Close"] >= support)

        bb_bull = (c0["Close"] > c0["BB_MID"]) and (c0["Close"] < c0["BB_UPPER"])
        bb_bear = (c0["Close"] < c0["BB_MID"]) and (c0["Close"] > c0["BB_LOWER"])

        stoch_bull = (c0["STOCH_K"] > c0["STOCH_D"]) and (c0["STOCH_K"] < 75)
        stoch_bear = (c0["STOCH_K"] < c0["STOCH_D"]) and (c0["STOCH_K"] > 25)

        # Smart Expiry Selection
        if adx_val >= 25.0 or sr_break_up or sr_break_dn or bull_sweep or bear_sweep:
            trade_time = "5 MINUTES (Timer: 00:05)"
            short_time = "5 MIN PRO"
        else:
            trade_time = "10 MINUTES (Timer: 00:10)"
            short_time = "10 MIN PRO"

        # ==========================================
        # BUY / UP CONFIRM ENGINE
        # ==========================================
        if (
            htf_trend == 1
            and c0["Close"] > c0["Open"]
            and c0["EMA9"] > c0["EMA21"] > c0["EMA50"]
            and c0["Close"] > c0["EMA9"]
            and c0["ST_DIR"] == 1
            and c0["MACD_HIST"] > 0
            and c0["MACD_HIST"] >= c1["MACD_HIST"]
            and 52 <= c0["RSI"] <= 67          # Strict Overbought Protection
            and stoch_bull
            and bb_bull
        ):
            # Resistance Trap Check
            if not sr_break_up and (resistance - entry) < (atr * 1.6):
                return None

            # Kam se kam 1 SMC ya Price Action Trigger hona zaroori hai
            if not (bull_sweep or bull_ob or bull_fvg or ema_bounce_buy or sr_break_up):
                return None

            score = 8.9
            reasons = ["1H+15m Trend", "EMA 9/21/50", "Supertrend", "MACD+BB"]

            if bull_sweep:
                score += 0.4
                reasons.append("Liquidity Sweep")
            if bull_ob:
                score += 0.3
                reasons.append("SMC Order Block")
            if bull_fvg:
                score += 0.3
                reasons.append("SMC FVG")
            if ema_bounce_buy:
                score += 0.3
                reasons.append("EMA21 Bounce")
            if sr_break_up:
                score += 0.4
                reasons.append("Clean Breakout")
            if adx_val >= 25:
                score += 0.2

            score = min(round(score, 1), 10.0)
            tp1 = round(entry + (atr * 1.3), decimals)
            tp2 = round(entry + (atr * 2.2), decimals)
            sl = round(min(entry - (atr * 1.3), support - (atr * 0.25)), decimals)

            return {
                "score_val": score,
                "candle_id": candle_id,
                "short_time": short_time,
                "trade_time": trade_time,
                "pair": pair_name,
                "action": "BUY / UP (CALL) 🟢",
                "accuracy": f"{score}/10",
                "entry": round(entry, decimals),
                "support": round(support, decimals),
                "resistance": round(resistance, decimals),
                "tp1": tp1,
                "tp2": tp2,
                "sl": sl,
                "tp1_pips": round(abs(tp1 - entry) * pip_mult, 1),
                "tp2_pips": round(abs(tp2 - entry) * pip_mult, 1),
                "sl_pips": round(abs(entry - sl) * pip_mult, 1),
                "adx": round(adx_val, 1),
                "rsi": round(float(c0["RSI"]), 1),
                "setup": " + ".join(reasons[:6])
            }

        # ==========================================
        # SELL / DOWN CONFIRM ENGINE
        # ==========================================
        if (
            htf_trend == -1
            and c0["Close"] < c0["Open"]
            and c0["EMA9"] < c0["EMA21"] < c0["EMA50"]
            and c0["Close"] < c0["EMA9"]
            and c0["ST_DIR"] == -1
            and c0["MACD_HIST"] < 0
            and c0["MACD_HIST"] <= c1["MACD_HIST"]
            and 33 <= c0["RSI"] <= 48          # Strict Oversold Protection
            and stoch_bear
            and bb_bear
        ):
            # Support Trap Check
            if not sr_break_dn and (entry - support) < (atr * 1.6):
                return None

            # Kam se kam 1 SMC ya Price Action Trigger hona zaroori hai
            if not (bear_sweep or bear_ob or bear_fvg or ema_bounce_sell or sr_break_dn):
                return None

            score = 8.9
            reasons = ["1H+15m Trend", "EMA 9/21/50", "Supertrend", "MACD+BB"]

            if bear_sweep:
                score += 0.4
                reasons.append("Liquidity Sweep")
            if bear_ob:
                score += 0.3
                reasons.append("SMC Order Block")
            if bear_fvg:
                score += 0.3
                reasons.append("SMC FVG")
            if ema_bounce_sell:
                score += 0.3
                reasons.append("EMA21 Rejection")
            if sr_break_dn:
                score += 0.4
                reasons.append("Clean Breakdown")
            if adx_val >= 25:
                score += 0.2

            score = min(round(score, 1), 10.0)
            tp1 = round(entry - (atr * 1.3), decimals)
            tp2 = round(entry - (atr * 2.2), decimals)
            sl = round(max(entry + (atr * 1.3), resistance + (atr * 0.25)), decimals)

            return {
                "score_val": score,
                "candle_id": candle_id,
                "short_time": short_time,
                "trade_time": trade_time,
                "pair": pair_name,
                "action": "SELL / DOWN (PUT) 🔴",
                "accuracy": f"{score}/10",
                "entry": round(entry, decimals),
                "support": round(support, decimals),
                "resistance": round(resistance, decimals),
                "tp1": tp1,
                "tp2": tp2,
                "sl": sl,
                "tp1_pips": round(abs(entry - tp1) * pip_mult, 1),
                "tp2_pips": round(abs(entry - tp2) * pip_mult, 1),
                "sl_pips": round(abs(sl - entry) * pip_mult, 1),
                "adx": round(adx_val, 1),
                "rsi": round(float(c0["RSI"]), 1),
                "setup": " + ".join(reasons[:6])
            }

    except Exception as e:
        print(f"Error scanning {pair_name}: {e}")

    return None


def format_signal_msg(sig, now_ist):
    time_str = now_ist.strftime("%I:%M:%S %p IST")
    next_time_str = (now_ist + timedelta(seconds=GLOBAL_COOLDOWN_SEC)).strftime("%I:%M:%S %p IST")
    return (
        f"🎯 <b>JS AI PRO CONFIRM ({sig['short_time']})</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💱 <b>Pair:</b> {sig['pair']} (Live Market)\n"
        f"📈 <b>Action:</b> {sig['action']}\n"
        f"⏱ <b>Ye Trade Time:</b> <b>{sig['trade_time']}</b>\n"
        f"⭐ <b>AI Accuracy:</b> {sig['accuracy']}\n\n"
        f"📍 <b>Entry Price:</b> {sig['entry']}\n"
        f"🧱 <b>Support:</b> {sig['support']} | <b>Resistance:</b> {sig['resistance']}\n\n"
        f"⚡ <b>CONFIRM TARGET 1:</b> {sig['tp1']} (<b>+{sig['tp1_pips']} Pips</b>)\n"
        f"✅ <b>Target 2:</b> {sig['tp2']} (<b>+{sig['tp2_pips']} Pips</b>)\n"
        f"🛡️ <b>Stop-Loss:</b> {sig['sl']} (<b>-{sig['sl_pips']} Pips</b>)\n\n"
        f"📐 <b>A-to-Z Setup:</b> {sig['setup']}\n"
        f"📊 <b>Strength:</b> ADX {sig['adx']} | RSI {sig['rsi']}\n"
        f"⏰ <b>Time:</b> {time_str}\n"
        f"⏳ <i>Agla Confirm Signal exact 10 minute baad ({next_time_str}) aayega — <b>{sig['trade_time']}</b> par entry lein!</i>"
    )


def run_continuous_scanner():
    if not is_forex_market_open():
        print("Weekend / OTC Closed. Skipping scan.")
        return

    state = load_state()
    start_ts = time.time()
    htf_cache = {}
    last_htf_update = 0.0

    send_telegram("🟢 <b>JS Forex AI Pro Sniper Online!</b>\nHar 10 minute mein sirf 1 best A-to-Z Confirm Signal (<b>5 MIN</b> ya <b>10 MIN</b>) aayega...")

    while (time.time() - start_ts) < MAX_SESSION_SEC:
        now_ist = datetime.now(IST)
        now_epoch = time.time()

        if not is_forex_market_open():
            break

        # 1. Exact 10-Minute Persistent Global Cooldown Check
        elapsed = now_epoch - float(state.get("last_global_ts", 0.0))
        if elapsed < GLOBAL_COOLDOWN_SEC:
            remaining = math.ceil(GLOBAL_COOLDOWN_SEC - elapsed)
            print(f"⏳ 10-Min Cooldown Active... Agla confirm signal {remaining}s baad check hoga.")
            time.sleep(max(1, min(SCAN_INTERVAL_SEC, remaining)))
            continue

        # 2. Refresh 15m + 1H Dual Bias every 5 minutes
        if (now_epoch - last_htf_update) >= 300:
            for symbol in FOREX_PAIRS:
                htf_cache[symbol] = get_htf_bias(symbol)
            last_htf_update = now_epoch

        # 3. Saare 11 pairs scan karke SIRF #1 Highest Accuracy wala Confirm Signal chunein
        candidates = []
        for symbol, pair_name in FOREX_PAIRS.items():
            htf_trend = htf_cache.get(symbol, 0)
            if htf_trend == 0:
                continue

            # Same pair 30-min cooldown check
            pair_last = float(state.get("pair_last_ts", {}).get(pair_name, 0.0))
            if (now_epoch - pair_last) < PAIR_COOLDOWN_SEC:
                continue

            last_candle = state.get("used_candles", {}).get(pair_name, "")
            sig = analyze_pro_setup(symbol, pair_name, htf_trend, last_candle)
            if sig:
                candidates.append(sig)

        if candidates:
            best_signal = max(candidates, key=lambda x: x["score_val"])
            send_telegram(format_signal_msg(best_signal, now_ist))

            # Save exact timestamps so next signal comes strictly after 10 minutes
            state["last_global_ts"] = time.time()
            state.setdefault("pair_last_ts", {})[best_signal["pair"]] = state["last_global_ts"]
            state.setdefault("used_candles", {})[best_signal["pair"]] = best_signal["candle_id"]
            save_state(state)

        time.sleep(SCAN_INTERVAL_SEC)

    print("✅ 33-Minute Continuous Scan Cycle Completed Cleanly.")


if __name__ == "__main__":
    run_continuous_scanner()
