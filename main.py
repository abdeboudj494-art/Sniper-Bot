#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NTD.exe — Sniper Flash (Python) — Warfare Build
Single-file, production-shaped bot skeleton:
- Multi-market / multi-TF
- LIVE-SAFE structure (no lookahead): provisional -> confirm next bar
- Regime detection: Hurst + KAMA + fallback ADX/CHOP + crisis proxy
- Pattern layer (simple + extensible): S/R rejection + double top/bottom + engulfing
- Scoring / alerts: PREALERT + TRADE with Entry/SL/TP1/TP2/TP3
- Risk: portfolio cap, correlation risk shrink, kill-switch (symbol & global), cooldown after SL
- Coach/Online learning: Thompson sampling for TF selection + daily parameter nudges with guardrails
- Discord webhook alerts
- Railway-ready health endpoint (FastAPI optional)

IMPORTANT:
- This file is strategy/engine. You still need a real market data adapter and (optional) execution adapter.
- Default uses DEMO feeds so you can run it immediately and validate logic + alerts.

Run:
  DISCORD_WEBHOOK_URL="..." python sniper_warfare.py

"""

from __future__ import annotations

import os
import json
import math
import time
import hashlib
import random
import asyncio
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Dict, List, Optional, Tuple, Deque, Iterable
from collections import deque
from datetime import datetime, timezone

try:
    from fastapi import FastAPI
    import uvicorn
    HAS_FASTAPI = True
except Exception:
    HAS_FASTAPI = False


# ============================================================
# CONFIG
# ============================================================

@dataclass
class Config:
    # Universe
    symbols: Tuple[str, ...] = (
        "XAUUSD", "USOIL",
        "EURUSD", "GBPUSD", "USDJPY",
        "NAS100", "SPX500",
        "BTCUSD", "ETHUSD",
    )
    timeframes: Tuple[str, ...] = ("M1", "M3", "M5", "M15", "M30", "H1", "H2", "H4")
    max_active_tfs_per_symbol: int = 2
    min_samples_for_tf_activation: int = 80

    # HTF mapping for bias
    htf_map: Dict[str, str] = None # set in __post_init__

    # Indicators (fallback)
    ema_fast: int = 20
    ema_slow: int = 50
    atr_period: int = 14
    adx_period: int = 14
    chop_period: int = 14

    # Modern regime
    kama_period: int = 20
    kama_fast: int = 2
    kama_slow: int = 30

    hurst_window_min: int = 24
    hurst_window_max: int = 60

    # Filters / thresholds
    min_atr_pct: float = 0.12
    max_chop: float = 62.0
    min_adx_trend: float = 18.0

    # Signal thresholds
    min_trade_score: float = 0.74
    min_prealert_score: float = 0.60

    # Risk / management
    equity: float = 1000.0
    risk_per_trade_pct: float = 1.0
    max_open_positions: int = 3
    max_total_risk_pct: float = 2.5

    # TP management
    tp_fracs: Tuple[float, float, float] = (0.25, 0.50, 0.25)
    sl_atr_mult_trend: float = 1.20
    sl_atr_mult_retrace: float = 1.60
    be_buffer_atr: float = 0.15
    cooldown_bars_after_sl: int = 10

    # Kill switch
    kill_sl_streak: int = 3
    kill_symbol_minutes: int = 24 * 60
    kill_global_dd_pct: float = 8.0
    kill_global_minutes: int = 48 * 60

    # Correlation sizing
    corr_window_bars: int = 60
    corr_threshold: float = 0.70
    corr_risk_divisor: float = 3.0

    # Crisis proxy
    enable_crisis_proxy: bool = True
    atr_spike_mult: float = 1.8
    spread_spike_mult: float = 2.2

    # TF selection / online learning (Thompson sampling)
    thompson_prior_a: float = 2.0
    thompson_prior_b: float = 2.0
    thompson_min_trades: int = 20

    # Coach (daily)
    coach_enabled: bool = True
    coach_run_hour_utc: int = 23
    coach_run_minute_utc: int = 10
    coach_step_score: float = 0.03 # nudges min_trade_score
    coach_step_atr: float = 0.10 # nudges SL ATR mult
    coach_freeze_on_crisis: bool = True
    coach_min_samples: int = 150

    # Storage
    events_path: str = "./events.jsonl"
    outcomes_path: str = "./outcomes.jsonl"
    perfdb_path: str = "./perfdb.json"
    params_path: str = "./learned_params.json"
    state_path: str = "./runtime_state.json"

    # Discord / service
    discord_webhook_env: str = "DISCORD_WEBHOOK_URL"
    serve_health: bool = True
    port_env: str = "PORT"
    worker_cycle_seconds: float = 0.25

    # Safety / practical
    max_alerts_per_day: int = 60
    live_mode: bool = True # enforce live-safe confirmations & decisions

    def __post_init__(self):
        if self.htf_map is None:
            self.htf_map = {
                "M1": "M15",
                "M3": "M15",
                "M5": "H1",
                "M15": "H4",
                "M30": "H4",
                "H1": "H4",
                "H2": "H4",
                "H4": "H4",
            }


# ============================================================
# DOMAIN
# ============================================================

@dataclass(frozen=True)
class Candle:
    ts: int
    o: float
    h: float
    l: float
    c: float
    v: float = 0.0
    spread: float = 0.0


class Side(str, Enum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class Regime(str, Enum):
    TREND = "trend"
    RANGE = "range"
    UNKNOWN = "unknown"
    CRISIS = "crisis"


@dataclass(frozen=True)
class DetectionEvent:
    event_id: str
    ts: int
    symbol: str
    timeframe: str
    htf: str
    stage: str # PREALERT / TRADE
    setup: str
    side: Side
    score: float
    regime: Regime
    entry: float
    sl: float
    tp1: float
    tp2: float
    tp3: float
    context: Dict[str, float]
    reasons: List[str]


@dataclass(frozen=True)
class TradeOutcome:
    event_id: str
    ts_close: int
    symbol: str
    timeframe: str
    setup: str
    regime: str
    result: str # SL, TP1, TP2, TP3, BE
    r_multiple: float
    mae_r: float
    mfe_r: float


@dataclass
class Position:
    event_id: str = ""
    symbol: str = ""
    timeframe: str = ""
    setup: str = ""
    regime: str = ""
    side: Side = Side.FLAT

    qty: float = 0.0
    entry: float = 0.0
    sl: float = 0.0
    tp1: float = 0.0
    tp2: float = 0.0
    tp3: float = 0.0
    remaining: float = 1.0

    opened_ts: int = 0
    mae_price: float = 0.0
    mfe_price: float = 0.0

    tp1_done: bool = False
    tp2_done: bool = False
    tp3_done: bool = False


# ============================================================
# UTILS / IO
# ============================================================

def now_ts() -> int:
    return int(time.time())

def sha_id(*parts: str) -> str:
    s = "|".join(parts)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

def clamp(x: float, a: float, b: float) -> float:
    return max(a, min(b, x))

def jsonl_append(path: str, obj: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def json_read(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.loads(f.read())

def json_write(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False))

def safe_mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0

def corr(a: List[float], b: List[float]) -> float:
    n = min(len(a), len(b))
    if n < 10:
        return 0.0
    a = a[-n:]
    b = b[-n:]
    ma = safe_mean(a)
    mb = safe_mean(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va <= 1e-12 or vb <= 1e-12:
        return 0.0
    cov = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    return float(cov / math.sqrt(va * vb))

def utc_now() -> datetime:
    return datetime.now(timezone.utc)

def day_key_utc(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


# ============================================================
# DISCORD
# ============================================================

class DiscordWebhook:
    def __init__(self, env_var: str):
        self.url = os.getenv(env_var, "").strip()

    def send(self, content: str) -> None:
        if not self.url:
            print(content)
            return
        import urllib.request
        payload = {"content": content[:1900]}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
        except Exception as e:
            print(f"[DISCORD ERROR] {e} | msg={content[:240]}")

def fmt_event(ev: DetectionEvent) -> str:
    emo = "🟡" if ev.stage == "PREALERT" else "🟢"
    return (
        f"{emo} **[{ev.stage}] {ev.symbol} {ev.timeframe} (HTF {ev.htf})** "
        f"`{ev.setup}` **{ev.side.value.upper()}** | Score **{ev.score:.2f}** | Regime `{ev.regime.value}`\n"
        f"Entry **{ev.entry:.2f}** | SL **{ev.sl:.2f}** | TP1 **{ev.tp1:.2f}** TP2 **{ev.tp2:.2f}** TP3 **{ev.tp3:.2f}**\n"
        f"ATR% {ev.context.get('atr_pct', 0):.2f} | ADX {ev.context.get('adx', 0):.1f} | CHOP {ev.context.get('chop', 0):.1f} | "
        f"H {ev.context.get('hurst', 0):.2f} | Spread {ev.context.get('spread', 0):.3f}\n"
        f"Reasons: {', '.join(ev.reasons[:10])}\n"
        f"_Ceci n'est pas un conseil financier._"
    )


# ============================================================
# INDICATORS (streaming) + KAMA + HURST
# ============================================================

def true_range(curr: Candle, prev: Candle) -> float:
    return max(curr.h - curr.l, abs(curr.h - prev.c), abs(curr.l - prev.c))

def ema(prev: float, x: float, alpha: float) -> float:
    return alpha * x + (1 - alpha) * prev

def hurst_exponent_from_prices(prices: List[float]) -> float:
    n = len(prices)
    if n < 20:
        return 0.5
    rets = []
    for i in range(1, n):
        p0 = max(1e-12, prices[i - 1])
        p1 = max(1e-12, prices[i])
        rets.append(math.log(p1 / p0))
    m = safe_mean(rets)
    x = [r - m for r in rets]
    y = []
    s = 0.0
    for v in x:
        s += v
        y.append(s)
    if not y:
        return 0.5
    R = max(y) - min(y)
    S = math.sqrt(safe_mean([v * v for v in x])) if x else 1e-9
    if S <= 1e-12 or R <= 1e-12:
        return 0.5
    return float(math.log(R / S) / math.log(n))

def kama_update(prev_kama: float, prices: Deque[float], period: int, fast: int, slow: int) -> float:
    if len(prices) < period + 1:
        return prev_kama
    change = abs(prices[-1] - prices[-period - 1])
    volatility = 0.0
    ps = list(prices)[-period - 1:]
    for i in range(1, len(ps)):
        volatility += abs(ps[i] - ps[i - 1])
    er = (change / volatility) if volatility > 1e-12 else 0.0
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    return prev_kama + sc * (prices[-1] - prev_kama)

class FeatureEngine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.prev: Optional[Candle] = None

        self.ema_fast: Optional[float] = None
        self.ema_slow: Optional[float] = None

        self.atr: Optional[float] = None
        self.tr_q: Deque[float] = deque(maxlen=cfg.atr_period)

        self.pdm: Optional[float] = None
        self.ndm: Optional[float] = None
        self.adx: Optional[float] = None
        self.dx_q: Deque[float] = deque(maxlen=cfg.adx_period)

        self.chop_candles: Deque[Candle] = deque(maxlen=cfg.chop_period)

        self.atr_hist: Deque[float] = deque(maxlen=60)
        self.spread_hist: Deque[float] = deque(maxlen=60)

        self.close_hist: Deque[float] = deque(maxlen=900)
        self.kama: Optional[float] = None

    def update(self, c: Candle) -> Dict[str, float]:
        feats: Dict[str, float] = {}

        if self.prev is None:
            self.prev = c
            self.ema_fast = c.c
            self.ema_slow = c.c
            self.kama = c.c
            self.chop_candles.append(c)
            self.spread_hist.append(max(0.0, c.spread))
            self.close_hist.append(c.c)
            return feats

        assert self.ema_fast is not None and self.ema_slow is not None and self.kama is not None

        self.close_hist.append(c.c)

        # EMA
        af = 2 / (self.cfg.ema_fast + 1)
        as_ = 2 / (self.cfg.ema_slow + 1)
        self.ema_fast = ema(self.ema_fast, c.c, af)
        self.ema_slow = ema(self.ema_slow, c.c, as_)

        # KAMA
        self.kama = kama_update(self.kama, self.close_hist, self.cfg.kama_period, self.cfg.kama_fast, self.cfg.kama_slow)

        # ATR (Wilder)
        tr = true_range(c, self.prev)
        self.tr_q.append(tr)
        if self.atr is None:
            if len(self.tr_q) == self.cfg.atr_period:
                self.atr = sum(self.tr_q) / self.cfg.atr_period
        else:
            self.atr = (self.atr * (self.cfg.atr_period - 1) + tr) / self.cfg.atr_period

        # ADX (Wilder)
        up = c.h - self.prev.h
        dn = self.prev.l - c.l
        pdm = up if (up > dn and up > 0) else 0.0
        ndm = dn if (dn > up and dn > 0) else 0.0

        if self.pdm is None:
            self.pdm, self.ndm = pdm, ndm
        else:
            self.pdm = (self.pdm * (self.cfg.adx_period - 1) + pdm) / self.cfg.adx_period
            self.ndm = (self.ndm * (self.cfg.adx_period - 1) + ndm) / self.cfg.adx_period

        if self.atr is not None and self.atr > 0:
            pdi = 100.0 * (self.pdm / self.atr)
            ndi = 100.0 * (self.ndm / self.atr)
            s = pdi + ndi
            dx = 0.0 if s == 0 else 100.0 * abs(pdi - ndi) / s
            self.dx_q.append(dx)

            if self.adx is None:
                if len(self.dx_q) == self.cfg.adx_period:
                    self.adx = sum(self.dx_q) / self.cfg.adx_period
            else:
                self.adx = (self.adx * (self.cfg.adx_period - 1) + dx) / self.cfg.adx_period

        # CHOP
        self.chop_candles.append(c)
        chop_val: Optional[float] = None
        if len(self.chop_candles) == self.cfg.chop_period:
            highs = max(x.h for x in self.chop_candles)
            lows = min(x.l for x in self.chop_candles)
            rng = highs - lows
            if rng > 0:
                sum_tr = 0.0
                prev_local = self.chop_candles[0]
                for x in list(self.chop_candles)[1:]:
                    sum_tr += true_range(x, prev_local)
                    prev_local = x
                if sum_tr > 0:
                    chop_val = 100.0 * (math.log10(sum_tr / rng) / math.log10(self.cfg.chop_period))

        # histories for crisis proxy
        self.spread_hist.append(max(0.0, c.spread))
        if self.atr is not None:
            self.atr_hist.append(self.atr)

        # hurst (max window; engine can interpret)
        hurst_val = 0.5
        if len(self.close_hist) >= self.cfg.hurst_window_min + 2:
            w = min(self.cfg.hurst_window_max, len(self.close_hist) - 1)
            hurst_val = hurst_exponent_from_prices(list(self.close_hist)[-w:])

        # output features
        feats["ema_fast"] = float(self.ema_fast)
        feats["ema_slow"] = float(self.ema_slow)
        feats["kama"] = float(self.kama)
        feats["trend_bias"] = 1.0 if self.kama > self.ema_slow else (-1.0 if self.kama < self.ema_slow else 0.0)
        feats["spread"] = float(c.spread)
        feats["hurst"] = float(hurst_val)

        if self.atr is not None:
            feats["atr"] = float(self.atr)
            feats["atr_pct"] = float((self.atr / max(1e-12, c.c)) * 100.0)

        if self.adx is not None:
            feats["adx"] = float(self.adx)

        if chop_val is not None:
            feats["chop"] = float(chop_val)

        self.prev = c
        return feats

    def atr_ma(self) -> Optional[float]:
        return (sum(self.atr_hist) / len(self.atr_hist)) if len(self.atr_hist) >= 25 else None

    def spread_ma(self) -> Optional[float]:
        return (sum(self.spread_hist) / len(self.spread_hist)) if len(self.spread_hist) >= 25 else None

    def last_returns(self, window: int) -> List[float]:
        cs = list(self.close_hist)
        if len(cs) < window + 1:
            return []
        out = []
        start = len(cs) - window
        for i in range(start, len(cs)):
            p0 = cs[i - 1]
            p1 = cs[i]
            if abs(p0) < 1e-12:
                continue
            out.append((p1 - p0) / p0)
        return out


class RegimeDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def classify(self, feats: Dict[str, float], fe: FeatureEngine) -> Regime:
        # crisis proxy
        if self.cfg.enable_crisis_proxy:
            atr = feats.get("atr")
            atr_ma = fe.atr_ma()
            spr = feats.get("spread", 0.0)
            spr_ma = fe.spread_ma()
            if atr is not None and atr_ma is not None and atr > self.cfg.atr_spike_mult * atr_ma:
                return Regime.CRISIS
            if spr_ma is not None and spr > self.cfg.spread_spike_mult * spr_ma:
                return Regime.CRISIS

        # modern hint
        hurst = feats.get("hurst", 0.5)
        kama = feats.get("kama")
        ema_slow = feats.get("ema_slow")

        if kama is not None and ema_slow is not None:
            dev = abs(kama - ema_slow) / max(1e-9, abs(ema_slow))
            if hurst > 0.53 and dev > 0.0003:
                return Regime.TREND
            if hurst < 0.48:
                return Regime.RANGE

        # fallback
        adx = feats.get("adx")
        chop = feats.get("chop")
        if adx is None or chop is None:
            return Regime.UNKNOWN
        if adx >= self.cfg.min_adx_trend and chop < self.cfg.max_chop:
            return Regime.TREND
        if chop >= self.cfg.max_chop:
            return Regime.RANGE
        return Regime.UNKNOWN


# ============================================================
# LIVE-SAFE MARKET STRUCTURE (BOS/CHOCH)
# ============================================================

@dataclass(frozen=True)
class SwingPoint:
    ts: int
    price: float
    kind: str # "H" or "L"

@dataclass
class ProvisionalBreak:
    side: Side
    level: float
    ts: int

class MarketStructure:
    """
    Live-safe:
      - fractal swings (recognized only when window complete)
      - provisional BOS on wick break
      - confirm BOS only on next bar close beyond level
      - CHOCH if direction flips
    """
    def __init__(self, lookback: int = 5, min_leg_atr: float = 0.4):
        self.lb = lookback
        self.min_leg_atr = min_leg_atr
        self.window: Deque[Candle] = deque(maxlen=2 * lookback + 1)
        self.swings: Deque[SwingPoint] = deque(maxlen=80)
        self.last_swing_high: Optional[SwingPoint] = None
        self.last_swing_low: Optional[SwingPoint] = None
        self.pending: Optional[ProvisionalBreak] = None
        self.confirmed_dir: Optional[Side] = None

    def update(self, c: Candle, atr: Optional[float]) -> Dict[str, Optional[object]]:
        out: Dict[str, Optional[object]] = {
            "swing_high": None,
            "swing_low": None,
            "provisional_bos": None, # Side
            "bos": None, # +1 / -1
            "choch": None, # +1 / -1
        }

        # 1) confirm pending on this close
        if self.pending is not None:
            if self.pending.side == Side.LONG and c.c > self.pending.level:
                out["bos"] = 1.0
                if self.confirmed_dir == Side.SHORT:
                    out["choch"] = 1.0
                self.confirmed_dir = Side.LONG
                self.pending = None
            elif self.pending.side == Side.SHORT and c.c < self.pending.level:
                out["bos"] = -1.0
                if self.confirmed_dir == Side.LONG:
                    out["choch"] = -1.0
                self.confirmed_dir = Side.SHORT
                self.pending = None
            else:
                self.pending = None

        # 2) update swing window
        self.window.append(c)
        if len(self.window) == self.window.maxlen:
            mid = self.window[self.lb]
            left = list(self.window)[:self.lb]
            right = list(self.window)[self.lb + 1 :]

            if all(mid.h > x.h for x in left + right):
                leg = mid.h - (self.last_swing_low.price if self.last_swing_low else mid.l)
                if atr is None or leg >= self.min_leg_atr * atr:
                    sp = SwingPoint(mid.ts, mid.h, "H")
                    self.swings.append(sp)
                    self.last_swing_high = sp
                    out["swing_high"] = mid.h

            if all(mid.l < x.l for x in left + right):
                leg = (self.last_swing_high.price if self.last_swing_high else mid.h) - mid.l
                if atr is None or leg >= self.min_leg_atr * atr:
                    sp = SwingPoint(mid.ts, mid.l, "L")
                    self.swings.append(sp)
                    self.last_swing_low = sp
                    out["swing_low"] = mid.l

        # 3) provisional wick breaks
        if self.last_swing_high and c.h > self.last_swing_high.price:
            self.pending = ProvisionalBreak(Side.LONG, self.last_swing_high.price, c.ts)
            out["provisional_bos"] = Side.LONG

        if self.last_swing_low and c.l < self.last_swing_low.price:
            self.pending = ProvisionalBreak(Side.SHORT, self.last_swing_low.price, c.ts)
            out["provisional_bos"] = Side.SHORT

        return out


# ============================================================
# PATTERN ENGINE (simple + extensible)
# ============================================================

class PatternEngine:
    """
    Lightweight pattern layer to catch:
      - Rejection at last swing level (wick rejection)
      - Double top / double bottom (approx)
      - Engulfing candle
    Returns small boosts + reasons, not "signals" alone.
    """
    def __init__(self):
        self.last_candles: Deque[Candle] = deque(maxlen=5)

    def update(self, c: Candle) -> None:
        self.last_candles.append(c)

    def score_patterns(
        self,
        side_hint: Optional[Side],
        c: Candle,
        ms: Dict[str, Optional[object]],
        atr: Optional[float]
    ) -> Tuple[float, List[str]]:
        if atr is None or atr <= 0:
            return (0.0, [])

        reasons: List[str] = []
        bonus = 0.0

        # Engulfing (last two candles)
        if len(self.last_candles) >= 2:
            prev = self.last_candles[-2]
            # bullish engulfing
            if c.c > c.o and prev.c < prev.o and c.c > prev.o and c.o < prev.c:
                if side_hint in (None, Side.LONG):
                    bonus += 0.06
                    reasons.append("pattern_engulf_bull")
            # bearish engulfing
            if c.c < c.o and prev.c > prev.o and c.c < prev.o and c.o > prev.c:
                if side_hint in (None, Side.SHORT):
                    bonus += 0.06
                    reasons.append("pattern_engulf_bear")

        # Rejection near swing level
        sh = ms.get("swing_high")
        sl = ms.get("swing_low")
        wick_up = (c.h - max(c.o, c.c))
        wick_dn = (min(c.o, c.c) - c.l)
        body = abs(c.c - c.o)

        # strong upper rejection
        if wick_up > 1.2 * body and side_hint in (None, Side.SHORT):
            bonus += 0.04
            reasons.append("wick_reject_up")

        # strong lower rejection
        if wick_dn > 1.2 * body and side_hint in (None, Side.LONG):
            bonus += 0.04
            reasons.append("wick_reject_dn")

        # crude double top/bottom (needs 4 candles)
        if len(self.last_candles) >= 4:
            hs = [x.h for x in list(self.last_candles)[-4:]]
            ls = [x.l for x in list(self.last_candles)[-4:]]
            hmax = max(hs); hmin = min(hs)
            lmax = max(ls); lmin = min(ls)
            # double top if two highs within ~0.25 ATR near max
            if (hmax - sorted(hs)[-2]) <= 0.25 * atr and (hmax - hmin) > 0.6 * atr:
                if side_hint in (None, Side.SHORT):
                    bonus += 0.05
                    reasons.append("pattern_double_top")
            # double bottom
            if (sorted(ls)[1] - lmin) <= 0.25 * atr and (lmax - lmin) > 0.6 * atr:
                if side_hint in (None, Side.LONG):
                    bonus += 0.05
                    reasons.append("pattern_double_bottom")

        # cap
        return (clamp(bonus, 0.0, 0.15), reasons)


# ============================================================
# PERF DB + TF SELECTION (Thompson)
# ============================================================

BucketKey = Tuple[str, str, str, str] # symbol, tf, setup, regime

@dataclass
class BucketStats:
    trades: int = 0
    wins: int = 0
    losses: int = 0
    sum_r: float = 0.0
    sum_r2: float = 0.0
    sl_hits: int = 0
    tp3_hits: int = 0

    @property
    def winrate(self) -> float:
        return self.wins / self.trades if self.trades else 0.0

    @property
    def avg_r(self) -> float:
        return self.sum_r / self.trades if self.trades else 0.0

    @property
    def stdev_r(self) -> float:
        if self.trades < 2:
            return 0.0
        mean = self.avg_r
        var = max(0.0, (self.sum_r2 / self.trades) - mean * mean)
        return math.sqrt(var)

class PerfDB:
    def __init__(self, path: str):
        self.path = path
        self.db: Dict[str, BucketStats] = {}
        self.load()

    def _k(self, key: BucketKey) -> str:
        return "|".join(key)

    def load(self):
        if not os.path.exists(self.path):
            return
        raw = json_read(self.path, {})
        for k, v in raw.items():
            self.db[k] = BucketStats(**v)

    def save(self):
        raw = {k: asdict(v) for k, v in self.db.items()}
        json_write(self.path, raw)

    def get(self, key: BucketKey) -> BucketStats:
        kk = self._k(key)
        if kk not in self.db:
            self.db[kk] = BucketStats()
        return self.db[kk]

    def update(self, key: BucketKey, result: str, r: float):
        st = self.get(key)
        st.trades += 1
        st.sum_r += r
        st.sum_r2 += r * r
        if result in ("TP1", "TP2", "TP3"):
            st.wins += 1
        if result == "SL":
            st.losses += 1
            st.sl_hits += 1
        if result == "TP3":
            st.tp3_hits += 1

class ThompsonTFSelector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ab: Dict[Tuple[str, str], Tuple[float, float]] = {}
        for s in cfg.symbols:
            for tf in cfg.timeframes:
                self.ab[(s, tf)] = (cfg.thompson_prior_a, cfg.thompson_prior_b)

    def update_from_outcome(self, symbol: str, tf: str, is_win: bool):
        a, b = self.ab[(symbol, tf)]
        if is_win:
            a += 1.0
        else:
            b += 1.0
        self.ab[(symbol, tf)] = (a, b)

    def sample_score(self, symbol: str, tf: str, trades_hint: int) -> float:
        a, b = self.ab[(symbol, tf)]
        x = random.betavariate(a, b)
        if trades_hint < self.cfg.thompson_min_trades:
            x = 0.6 * x + 0.4 * random.random()
        return x

    def pick_active(self, symbol: str, trades_hint: Dict[Tuple[str, str], int]) -> List[str]:
        scored = []
        for tf in self.cfg.timeframes:
            t = trades_hint.get((symbol, tf), 0)
            scored.append((self.sample_score(symbol, tf, t), tf))
        scored.sort(reverse=True, key=lambda z: z[0])
        return [tf for _, tf in scored[: self.cfg.max_active_tfs_per_symbol]]


# ============================================================
# KILL SWITCH + PORTFOLIO RISK
# ============================================================

class KillSwitch:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.symbol_sl_times: Dict[str, Deque[int]] = {s: deque(maxlen=20) for s in cfg.symbols}
        self.symbol_block_until: Dict[str, int] = {s: 0 for s in cfg.symbols}

        self.equity_peak: float = cfg.equity
        self.equity: float = cfg.equity
        self.global_block_until: int = 0

    def allow_symbol(self, symbol: str, ts: int) -> bool:
        return ts >= self.symbol_block_until.get(symbol, 0)

    def allow_global(self, ts: int) -> bool:
        return ts >= self.global_block_until

    def on_outcome(self, symbol: str, outcome: TradeOutcome):
        # simple equity proxy
        self.equity += (outcome.r_multiple * (self.cfg.equity * (self.cfg.risk_per_trade_pct / 100.0)))
        self.equity_peak = max(self.equity_peak, self.equity)
        dd = (self.equity_peak - self.equity) / max(1e-9, self.equity_peak) * 100.0

        if dd >= self.cfg.kill_global_dd_pct:
            self.global_block_until = now_ts() + self.cfg.kill_global_minutes * 60

        if outcome.result == "SL":
            self.symbol_sl_times[symbol].append(outcome.ts_close)
            self._check_symbol(symbol)

    def _check_symbol(self, symbol: str):
        times = list(self.symbol_sl_times[symbol])
        if len(times) < self.cfg.kill_sl_streak:
            return
        lastN = times[-self.cfg.kill_sl_streak:]
        # if N SL within 2 hours, block symbol
        if (lastN[-1] - lastN[0]) <= (2 * 60 * 60):
            self.symbol_block_until[symbol] = now_ts() + self.cfg.kill_symbol_minutes * 60


class CorrSizer:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def adjusted_risk_pct(
        self,
        base_risk_pct: float,
        symbol: str,
        tf: str,
        fe_map: Dict[Tuple[str, str], FeatureEngine],
        open_symbols: List[str],
    ) -> float:
        if not open_symbols:
            return base_risk_pct
        fe = fe_map.get((symbol, tf))
        if fe is None:
            return base_risk_pct
        r0 = fe.last_returns(self.cfg.corr_window_bars)
        if not r0:
            return base_risk_pct

        worst = 0.0
        for sym2 in open_symbols:
            if sym2 == symbol:
                continue
            fe2 = fe_map.get((sym2, tf))
            if fe2 is None:
                continue
            r2 = fe2.last_returns(self.cfg.corr_window_bars)
            if not r2:
                continue
            worst = max(worst, abs(corr(r0, r2)))

        if worst >= self.cfg.corr_threshold:
            return max(0.1, base_risk_pct / self.cfg.corr_risk_divisor)
        return base_risk_pct


# ============================================================
# POSITION MANAGER (TP + BE + MAE/MFE)
# ============================================================

class PositionManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.positions: Dict[str, Position] = {}
        self.cooldown: Dict[Tuple[str, str], int] = {} # (symbol, tf) -> bars remaining

    def open_positions_count(self) -> int:
        return len(self.positions)

    def current_total_risk_pct(self) -> float:
        return self.open_positions_count() * self.cfg.risk_per_trade_pct

    def can_open(self, symbol: str, tf: str) -> bool:
        return self.cooldown.get((symbol, tf), 0) <= 0

    def tick_cooldowns(self):
        for k in list(self.cooldown.keys()):
            self.cooldown[k] = max(0, self.cooldown[k] - 1)

    def open_trade(self, ev: DetectionEvent, risk_pct: float) -> Optional[Position]:
        if self.open_positions_count() >= self.cfg.max_open_positions:
            return None
        if self.current_total_risk_pct() + risk_pct > self.cfg.max_total_risk_pct:
            return None
        if not self.can_open(ev.symbol, ev.timeframe):
            return None

        risk_cash = self.cfg.equity * (risk_pct / 100.0)
        risk_per_unit = abs(ev.entry - ev.sl)
        if risk_per_unit <= 1e-12:
            return None
        qty = risk_cash / risk_per_unit

        pos = Position(
            event_id=ev.event_id,
            symbol=ev.symbol,
            timeframe=ev.timeframe,
            setup=ev.setup,
            regime=ev.regime.value,
            side=ev.side,
            qty=qty,
            entry=ev.entry,
            sl=ev.sl,
            tp1=ev.tp1,
            tp2=ev.tp2,
            tp3=ev.tp3,
            remaining=1.0,
            opened_ts=ev.ts,
            mae_price=ev.entry,
            mfe_price=ev.entry,
        )
        self.positions[ev.event_id] = pos
        return pos

    def on_candle(self, symbol: str, tf: str, c: Candle, atr: Optional[float]) -> List[TradeOutcome]:
        self.tick_cooldowns()
        outs: List[TradeOutcome] = []

        for eid in list(self.positions.keys()):
            pos = self.positions[eid]
            if pos.symbol != symbol or pos.timeframe != tf:
                continue

            # MAE/MFE update
            if pos.side == Side.LONG:
                pos.mae_price = min(pos.mae_price, c.l)
                pos.mfe_price = max(pos.mfe_price, c.h)
            else:
                pos.mae_price = max(pos.mae_price, c.h)
                pos.mfe_price = min(pos.mfe_price, c.l)

            # SL
            if pos.side == Side.LONG and c.l <= pos.sl:
                outs.append(self._close(pos, "SL", pos.sl, c.ts))
                self.cooldown[(symbol, tf)] = self.cfg.cooldown_bars_after_sl
                del self.positions[eid]
                continue
            if pos.side == Side.SHORT and c.h >= pos.sl:
                outs.append(self._close(pos, "SL", pos.sl, c.ts))
                self.cooldown[(symbol, tf)] = self.cfg.cooldown_bars_after_sl
                del self.positions[eid]
                continue

            fr1, fr2, fr3 = self.cfg.tp_fracs

            # TP1 + BE move
            if not pos.tp1_done:
                if pos.side == Side.LONG and c.h >= pos.tp1:
                    pos.tp1_done = True
                    pos.remaining -= fr1
                    outs.append(self._outcome(pos, "TP1", pos.tp1, c.ts))
                    pos.sl = pos.entry + (self.cfg.be_buffer_atr * atr if atr else 0.0)
                elif pos.side == Side.SHORT and c.l <= pos.tp1:
                    pos.tp1_done = True
                    pos.remaining -= fr1
                    outs.append(self._outcome(pos, "TP1", pos.tp1, c.ts))
                    pos.sl = pos.entry - (self.cfg.be_buffer_atr * atr if atr else 0.0)

            # TP2
            if pos.tp1_done and not pos.tp2_done:
                if pos.side == Side.LONG and c.h >= pos.tp2:
                    pos.tp2_done = True
                    pos.remaining -= fr2
                    outs.append(self._outcome(pos, "TP2", pos.tp2, c.ts))
                elif pos.side == Side.SHORT and c.l <= pos.tp2:
                    pos.tp2_done = True
                    pos.remaining -= fr2
                    outs.append(self._outcome(pos, "TP2", pos.tp2, c.ts))

            # TP3 close
            if pos.tp2_done and not pos.tp3_done:
                if pos.side == Side.LONG and c.h >= pos.tp3:
                    pos.tp3_done = True
                    outs.append(self._close(pos, "TP3", pos.tp3, c.ts))
                    del self.positions[eid]
                elif pos.side == Side.SHORT and c.l <= pos.tp3:
                    pos.tp3_done = True
                    outs.append(self._close(pos, "TP3", pos.tp3, c.ts))
                    del self.positions[eid]

        return outs

    def _r_multiple(self, pos: Position, close_price: float) -> float:
        one_r = abs(pos.entry - pos.sl)
        if one_r <= 1e-12:
            return 0.0
        return (close_price - pos.entry) / one_r if pos.side == Side.LONG else (pos.entry - close_price) / one_r

    def _mae_mfe_r(self, pos: Position) -> Tuple[float, float]:
        one_r = abs(pos.entry - pos.sl)
        if one_r <= 1e-12:
            return (0.0, 0.0)
        if pos.side == Side.LONG:
            mae = (pos.mae_price - pos.entry) / one_r
            mfe = (pos.mfe_price - pos.entry) / one_r
        else:
            mae = (pos.entry - pos.mae_price) / one_r
            mfe = (pos.entry - pos.mfe_price) / one_r
        return (float(mae), float(mfe))

    def _outcome(self, pos: Position, result: str, price: float, ts_close: int) -> TradeOutcome:
        r = self._r_multiple(pos, price)
        mae, mfe = self._mae_mfe_r(pos)
        return TradeOutcome(pos.event_id, ts_close, pos.symbol, pos.timeframe, pos.setup, pos.regime, result, float(r), mae, mfe)

    def _close(self, pos: Position, result: str, price: float, ts_close: int) -> TradeOutcome:
        r = self._r_multiple(pos, price)
        mae, mfe = self._mae_mfe_r(pos)
        return TradeOutcome(pos.event_id, ts_close, pos.symbol, pos.timeframe, pos.setup, pos.regime, result, float(r), mae, mfe)


# ============================================================
# SIGNAL ENGINE (Sniper-like with improvements)
# ============================================================

class SignalEngine:
    """
    Strategy logic:
      - PREALERT: provisional BOS aligned with HTF bias + good regime
      - TRADE: confirmed BOS aligned with HTF bias
      - Countertrend allowed only in RANGE (hurst low) and flagged as retrace
      - Pattern boosts + spread/atr% gating
      - "Coach-ready": score is explicit and reasons are logged
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def score(
        self,
        feats_ltf: Dict[str, float],
        feats_htf: Dict[str, float],
        regime: Regime,
        ms: Dict[str, Optional[object]],
        patt_bonus: float,
        patt_reasons: List[str],
    ) -> Tuple[float, List[str], Side, str]:
        reasons: List[str] = []
        score = 0.0

        atr_pct = feats_ltf.get("atr_pct", 0.0)
        chop = feats_ltf.get("chop", 100.0)
        adx = feats_ltf.get("adx", 0.0)
        hurst = feats_ltf.get("hurst", 0.5)
        spread = feats_ltf.get("spread", 0.0)

        # Hard gates
        if atr_pct < self.cfg.min_atr_pct:
            return (0.0, ["atr_low"], Side.FLAT, "")

        # Score base: trend quality + anti-range + hurst
        score += clamp((adx - 12.0) / 30.0, 0.0, 1.0) * 0.18
        score += clamp((70.0 - chop) / 25.0, 0.0, 1.0) * 0.12
        score += clamp((hurst - 0.45) / 0.15, 0.0, 1.0) * 0.10

        # Spread penalty (proxy)
        score *= clamp(1.0 / (1.0 + spread), 0.35, 1.0)

        # HTF bias
        htf_bias = feats_htf.get("trend_bias", 0.0)
        if htf_bias > 0:
            reasons.append("htf_up")
        elif htf_bias < 0:
            reasons.append("htf_down")
        else:
            reasons.append("htf_flat")

        # Structure
        prov = ms.get("provisional_bos")
        bos = ms.get("bos")
        choch = ms.get("choch")

        setup = ""
        side = Side.FLAT

        # Pattern boost (small but meaningful)
        if patt_bonus > 0:
            score += patt_bonus
            reasons.extend(patt_reasons)

        # Crisis penalty
        if regime == Regime.CRISIS:
            score *= 0.80
            reasons.append("crisis_penalty")

        # PREALERT
        if prov in (Side.LONG, Side.SHORT):
            if (prov == Side.LONG and htf_bias >= 0) or (prov == Side.SHORT and htf_bias <= 0):
                score += 0.22
                reasons.append("provisional_bos_aligned")
                setup = "MS_PROVISIONAL"
                side = prov
            else:
                reasons.append("provisional_against_htf")

        # TRADE on confirmed BOS
        if bos in (1.0, -1.0):
            bside = Side.LONG if bos > 0 else Side.SHORT
            if (bside == Side.LONG and htf_bias >= 0) or (bside == Side.SHORT and htf_bias <= 0):
                score += 0.30
                reasons.append("bos_confirmed_aligned")
                setup = "MS_BOS_CONFIRMED"
                side = bside
            else:
                # countertrend only as retrace in range-ish regime
                if regime == Regime.RANGE and feats_ltf.get("hurst", 0.5) < 0.50:
                    score += 0.14
                    reasons.append("bos_countertrend_retrace")
                    setup = "MS_BOS_RETRACE"
                    side = bside
                else:
                    reasons.append("bos_against_htf")

        if choch in (1.0, -1.0):
            reasons.append("choch")

        return (clamp(score, 0.0, 1.0), reasons, side, setup)

    def build_levels(self, side: Side, entry: float, atr: float, retrace: bool, cfg: Config) -> Tuple[float, float, float, float]:
        mult = cfg.sl_atr_mult_retrace if retrace else cfg.sl_atr_mult_trend
        one_r = mult * atr
        if side == Side.LONG:
            sl = entry - one_r
            return (sl, entry + one_r, entry + 2 * one_r, entry + 3 * one_r)
        else:
            sl = entry + one_r
            return (sl, entry - one_r, entry - 2 * one_r, entry - 3 * one_r)


# ============================================================
# COACH (daily, safe)
# ============================================================

class Coach:
    """
    Daily adaptive tuning with guardrails:
    - Adjust min_trade_score slightly based on recent winrate / drawdown proxy
    - Adjust SL ATR multiplier slightly based on MAE/MFE tendencies
    - Freeze if crisis conditions are frequent (optional)
    """
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.path = cfg.params_path
        self.state = json_read(self.path, {
            "min_trade_score": cfg.min_trade_score,
            "sl_atr_mult_trend": cfg.sl_atr_mult_trend,
            "sl_atr_mult_retrace": cfg.sl_atr_mult_retrace,
            "last_run_day": "",
        })

    def get_params(self) -> Dict[str, float]:
        return {
            "min_trade_score": float(self.state.get("min_trade_score", self.cfg.min_trade_score)),
            "sl_atr_mult_trend": float(self.state.get("sl_atr_mult_trend", self.cfg.sl_atr_mult_trend)),
            "sl_atr_mult_retrace": float(self.state.get("sl_atr_mult_retrace", self.cfg.sl_atr_mult_retrace)),
        }

    def maybe_run(self, outcomes_today: List[TradeOutcome], crisis_count_today: int) -> Dict[str, float]:
        if not self.cfg.coach_enabled:
            return self.get_params()

        now = utc_now()
        run_day = now.strftime("%Y-%m-%d")
        last_run_day = self.state.get("last_run_day", "")
        if run_day == last_run_day:
            return self.get_params()

        # Only run at/after scheduled time UTC
        if (now.hour, now.minute) < (self.cfg.coach_run_hour_utc, self.cfg.coach_run_minute_utc):
            return self.get_params()

        if self.cfg.coach_freeze_on_crisis and crisis_count_today > 6:
            self.state["last_run_day"] = run_day
            json_write(self.path, self.state)
            return self.get_params()

        # Need enough samples
        if len(outcomes_today) < self.cfg.coach_min_samples:
            self.state["last_run_day"] = run_day
            json_write(self.path, self.state)
            return self.get_params()

        wins = sum(1 for o in outcomes_today if o.result in ("TP1", "TP2", "TP3"))
        sls = sum(1 for o in outcomes_today if o.result == "SL")
        total = len(outcomes_today)
        winrate = wins / total if total else 0.0

        mae_avg = safe_mean([o.mae_r for o in outcomes_today])
        mfe_avg = safe_mean([o.mfe_r for o in outcomes_today])

        # Update min_trade_score (if winrate low, become stricter; if good, relax slightly)
        mts = float(self.state.get("min_trade_score", self.cfg.min_trade_score))
        if winrate < 0.46:
            mts = clamp(mts + self.cfg.coach_step_score, 0.55, 0.92)
        elif winrate > 0.56:
            mts = clamp(mts - self.cfg.coach_step_score, 0.55, 0.92)

        # Update SL ATR mult (if MAE very negative => SL too tight or too-early entries)
        slt = float(self.state.get("sl_atr_mult_trend", self.cfg.sl_atr_mult_trend))
        slr = float(self.state.get("sl_atr_mult_retrace", self.cfg.sl_atr_mult_retrace))

        if mae_avg < -1.5:
            slt = clamp(slt + self.cfg.coach_step_atr, 0.8, 3.0)
            slr = clamp(slr + self.cfg.coach_step_atr, 0.8, 3.5)
        elif mfe_avg > 3.8 and winrate > 0.52:
            # if you often have big MFE, can tighten a hair to improve R efficiency
            slt = clamp(slt - 0.5 * self.cfg.coach_step_atr, 0.8, 3.0)

        self.state["min_trade_score"] = mts
        self.state["sl_atr_mult_trend"] = slt
        self.state["sl_atr_mult_retrace"] = slr
        self.state["last_run_day"] = run_day
        json_write(self.path, self.state)
        return self.get_params()


# ============================================================
# DEMO DATA FEED (replace with real broker/exchange adapter)
# ============================================================

def demo_feed(seed: int, n: int = 5000, seconds_per_bar: int = 60) -> Iterable[Candle]:
    rnd = seed
    price = 100.0 + (seed % 20)
    ts = int(time.time()) - n * seconds_per_bar
    for _ in range(n):
        ts += seconds_per_bar
        rnd = (1103515245 * rnd + 12345) & 0x7fffffff
        drift = ((rnd % 1000) / 1000.0 - 0.5) * 0.8
        impulse = 0.0
        if (rnd % 97) == 0:
            impulse = ((rnd % 2000) / 1000.0 - 1.0) * 4.0
        price = max(1.0, price + drift + impulse)
        h = price + abs(((rnd % 1000) / 1000.0) * 0.9)
        l = price - abs((((rnd >> 7) % 1000) / 1000.0) * 0.9)
        o = price + (((rnd >> 9) % 1000) / 1000.0 - 0.5) * 0.3
        c = price + (((rnd >> 11) % 1000) / 1000.0 - 0.5) * 0.3
        spread = abs((((rnd >> 13) % 1000) / 1000.0) * 0.08) + 0.01
        v = ((rnd >> 15) % 1000) + 100
        yield Candle(ts, o, h, l, c, v, spread)


# ============================================================
# ORCHESTRATOR / ENGINE
# ============================================================

class WarfareEngine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.discord = DiscordWebhook(cfg.discord_webhook_env)
        self.perf = PerfDB(cfg.perfdb_path)
        self.kill = KillSwitch(cfg)
        self.pos = PositionManager(cfg)
        self.sig = SignalEngine(cfg)
        self.bandit = ThompsonTFSelector(cfg)
        self.corrsizer = CorrSizer(cfg)
        self.coach = Coach(cfg)

        # per (symbol, tf)
        self.fe: Dict[Tuple[str, str], FeatureEngine] = {}
        self.rd: Dict[Tuple[str, str], RegimeDetector] = {}
        self.ms: Dict[Tuple[str, str], MarketStructure] = {}
        self.patt: Dict[Tuple[str, str], PatternEngine] = {}

        # HTF fe for bias
        self.fe_htf: Dict[Tuple[str, str], FeatureEngine] = {}
        self.rd_htf: Dict[Tuple[str, str], RegimeDetector] = {}

        # demo streams
        self.demo_iters: Dict[Tuple[str, str], iter] = {}

        for s_i, s in enumerate(cfg.symbols):
            for tf in cfg.timeframes:
                self.fe[(s, tf)] = FeatureEngine(cfg)
                self.rd[(s, tf)] = RegimeDetector(cfg)
                self.ms[(s, tf)] = MarketStructure(lookback=5, min_leg_atr=0.4)
                self.patt[(s, tf)] = PatternEngine()

                secs = 60
                if tf.startswith("M"):
                    secs = int(tf[1:]) * 60
                elif tf.startswith("H"):
                    secs = int(tf[1:]) * 3600
                stream = demo_feed(seed=1000 + s_i * 37 + (hash(tf) % 97), n=8000, seconds_per_bar=secs)
                self.demo_iters[(s, tf)] = iter(stream)

            for htf in set(cfg.htf_map.values()):
                self.fe_htf[(s, htf)] = FeatureEngine(cfg)
                self.rd_htf[(s, htf)] = RegimeDetector(cfg)

        # runtime state
        self.trades_hint: Dict[Tuple[str, str], int] = {(s, tf): 0 for s in cfg.symbols for tf in cfg.timeframes}
        self.runtime_state = json_read(cfg.state_path, {
            "active_tfs": {s: list(cfg.timeframes[:cfg.max_active_tfs_per_symbol]) for s in cfg.symbols},
            "alerts_by_day": {},
        })

        self.crisis_count_by_day: Dict[str, int] = {}

    def _alerts_today(self, day: str) -> int:
        return int(self.runtime_state.get("alerts_by_day", {}).get(day, 0))

    def _inc_alerts_today(self, day: str) -> None:
        d = self.runtime_state.setdefault("alerts_by_day", {})
        d[day] = int(d.get(day, 0)) + 1

    def active_tfs_for_symbol(self, symbol: str) -> List[str]:
        a = self.runtime_state.get("active_tfs", {}).get(symbol)
        if isinstance(a, list) and a:
            return [x for x in a if x in self.cfg.timeframes]
        return list(self.cfg.timeframes[: self.cfg.max_active_tfs_per_symbol])

    def rotate_active_tfs(self):
        # refresh every minute (simple)
        if int(time.time()) % 60 != 0:
            return

        active_map = self.runtime_state.get("active_tfs", {})
        for sym in self.cfg.symbols:
            chosen = self.bandit.pick_active(sym, self.trades_hint)
            active_map[sym] = chosen
        self.runtime_state["active_tfs"] = active_map
        json_write(self.cfg.state_path, self.runtime_state)

    def next_candle(self, symbol: str, tf: str) -> Candle:
        it = self.demo_iters[(symbol, tf)]
        try:
            return next(it)
        except StopIteration:
            # restart stream
            secs = 60
            if tf.startswith("M"):
                secs = int(tf[1:]) * 60
            elif tf.startswith("H"):
                secs = int(tf[1:]) * 3600
            s_i = list(self.cfg.symbols).index(symbol)
            stream = demo_feed(seed=1000 + s_i * 37 + (hash(tf) % 97), n=8000, seconds_per_bar=secs)
            self.demo_iters[(symbol, tf)] = iter(stream)
            return next(self.demo_iters[(symbol, tf)])

    def step_symbol_tf(self, symbol: str, tf: str):
        c = self.next_candle(symbol, tf)
        day = day_key_utc(c.ts)

        # daily alert cap
        if self._alerts_today(day) >= self.cfg.max_alerts_per_day:
            return

        # kill checks
        if not self.kill.allow_global(c.ts):
            return
        if not self.kill.allow_symbol(symbol, c.ts):
            return

        fe_ltf = self.fe[(symbol, tf)]
        feats_ltf = fe_ltf.update(c)
        if not feats_ltf:
            return

        regime = self.rd[(symbol, tf)].classify(feats_ltf, fe_ltf)
        if regime == Regime.CRISIS:
            self.crisis_count_by_day[day] = self.crisis_count_by_day.get(day, 0) + 1

        # HTF bias (demo: uses same candle; real: use HTF candles)
        htf = self.cfg.htf_map.get(tf, tf)
        fe_h = self.fe_htf[(symbol, htf)]
        feats_htf = fe_h.update(c)
        if not feats_htf:
            feats_htf = {"trend_bias": 0.0}

        # structure
        ms_out = self.ms[(symbol, tf)].update(c, feats_ltf.get("atr"))

        # patterns
        pe = self.patt[(symbol, tf)]
        pe.update(c)
        patt_bonus, patt_reasons = pe.score_patterns(None, c, ms_out, feats_ltf.get("atr"))

        # manage open positions first
        outs = self.pos.on_candle(symbol, tf, c, feats_ltf.get("atr"))
        for o in outs:
            jsonl_append(self.cfg.outcomes_path, asdict(o))
            self.kill.on_outcome(symbol, o)

            key = (o.symbol, o.timeframe, o.setup, o.regime)
            self.perf.update(key, o.result, o.r_multiple)
            self.trades_hint[(o.symbol, o.timeframe)] = self.trades_hint.get((o.symbol, o.timeframe), 0) + 1

            self.bandit.update_from_outcome(o.symbol, o.timeframe, is_win=(o.result in ("TP1", "TP2", "TP3")))

        if outs:
            self.perf.save()

        # Coach params (daily)
        params = self.coach.get_params()
        # apply to runtime config (soft override)
        min_trade_score = float(params["min_trade_score"])
        sl_atr_mult_trend = float(params["sl_atr_mult_trend"])
        sl_atr_mult_retrace = float(params["sl_atr_mult_retrace"])

        # score signal
        score, reasons, side, setup = self.sig.score(feats_ltf, feats_htf, regime, ms_out, patt_bonus, patt_reasons)
        if side == Side.FLAT or not setup:
            return

        stage = "PREALERT" if setup == "MS_PROVISIONAL" else "TRADE"
        threshold = self.cfg.min_prealert_score if stage == "PREALERT" else min_trade_score
        if score < threshold:
            return

        atr = feats_ltf.get("atr")
        if atr is None or atr <= 0:
            return

        # Build levels (use coached ATR mult)
        entry = c.c
        retrace = (setup == "MS_BOS_RETRACE")
        # temporarily override cfg values for this calc
        tmp_cfg = self.cfg
        tmp_cfg.sl_atr_mult_trend = sl_atr_mult_trend
        tmp_cfg.sl_atr_mult_retrace = sl_atr_mult_retrace

        sl, tp1, tp2, tp3 = self.sig.build_levels(side, entry, atr, retrace=retrace, cfg=tmp_cfg)

        ev = DetectionEvent(
            event_id=sha_id(symbol, tf, str(c.ts), stage, setup, side.value, f"{score:.4f}"),
            ts=c.ts,
            symbol=symbol,
            timeframe=tf,
            htf=htf,
            stage=stage,
            setup=setup,
            side=side,
            score=float(score),
            regime=regime,
            entry=float(entry),
            sl=float(sl),
            tp1=float(tp1),
            tp2=float(tp2),
            tp3=float(tp3),
            context={
                "atr_pct": float(feats_ltf.get("atr_pct", 0.0)),
                "adx": float(feats_ltf.get("adx", 0.0)),
                "chop": float(feats_ltf.get("chop", 0.0)),
                "hurst": float(feats_ltf.get("hurst", 0.5)),
                "spread": float(feats_ltf.get("spread", 0.0)),
                "htf_bias": float(feats_htf.get("trend_bias", 0.0)),
                "kama": float(feats_ltf.get("kama", 0.0)),
            },
            reasons=reasons
        )

        jsonl_append(self.cfg.events_path, asdict(ev))
        self.discord.send(fmt_event(ev))
        self._inc_alerts_today(day)
        json_write(self.cfg.state_path, self.runtime_state)

        # open trade only on TRADE stage
        if stage == "TRADE":
            open_syms = sorted({p.symbol for p in self.pos.positions.values()})
            risk_pct = self.corrsizer.adjusted_risk_pct(self.cfg.risk_per_trade_pct, symbol, tf, self.fe, open_syms)
            self.pos.open_trade(ev, risk_pct=risk_pct)

        # Coach run (daily scheduled)
        if self.cfg.coach_enabled:
            # pull today's outcomes from file quickly (bounded)
            outcomes_today = self._read_outcomes_today(day, max_rows=8000)
            crisis_ct = int(self.crisis_count_by_day.get(day, 0))
            self.coach.maybe_run(outcomes_today, crisis_ct)

    def _read_outcomes_today(self, day: str, max_rows: int = 5000) -> List[TradeOutcome]:
        path = self.cfg.outcomes_path
        if not os.path.exists(path):
            return []
        out: List[TradeOutcome] = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                lines = f.readlines()[-max_rows:]
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                ts = int(obj.get("ts_close", 0))
                if day_key_utc(ts) != day:
                    continue
                out.append(TradeOutcome(**obj))
        except Exception:
            return []
        return out

    async def worker_loop(self):
        while True:
            self.rotate_active_tfs()

            for sym in self.cfg.symbols:
                active = self.active_tfs_for_symbol(sym)
                for tf in active:
                    self.step_symbol_tf(sym, tf)

            await asyncio.sleep(self.cfg.worker_cycle_seconds)


# ============================================================
# FASTAPI / RAILWAY
# ============================================================

def make_app():
    if not HAS_FASTAPI:
        return None
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True, "service": "sniper_warfare", "ts": now_ts()}

    return app

async def main_async():
    cfg = Config()
    engine = WarfareEngine(cfg)
    app = make_app()

    if app is None or not cfg.serve_health:
        await engine.worker_loop()
        return

    port = int(os.getenv(cfg.port_env, "8080"))

    async def run_api():
        config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info")
        server = uvicorn.Server(config)
        await server.serve()

    await asyncio.gather(engine.worker_loop(), run_api())

def main():
    asyncio.run(main_async())

if __name__ == "__main__":
    main()