import numpy as np

DOJI = 0.1
SMALL = 0.35
LONG = 1.0
SHORT = 0.6
WICK = 2.0
TREND = 5
MATCH = 0.05


def lag(x, k):
    x = np.asarray(x, dtype=float)
    if k == 0:
        return x
    out = np.full_like(x, np.nan)
    out[:, k:] = x[:, :-k]
    return out


class Bars:
    def __init__(self, o, h, l, c, v, avg_body, k=0):
        o, h, l, c, v, a = (lag(x, k) for x in (o, h, l, c, v, avg_body))
        with np.errstate(invalid="ignore"):
            self.o, self.h, self.l, self.c = o, h, l, c
            self.body = np.abs(c - o)
            self.rng = h - l
            self.top = np.maximum(o, c)
            self.bot = np.minimum(o, c)
            self.up = h - self.top
            self.lo = self.bot - l
            self.mid = (o + c) / 2
            self.bull = c > o
            self.bear = c < o
            self.live = (self.rng > 0) & (v > 0)
            self.long = self.body >= LONG * a
            self.small = self.body <= SHORT * a
            self.solid = self.body >= 0.6 * self.rng
            self.doji = self.body <= DOJI * self.rng


def trend(c, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = lag(c, n) / lag(c, n + TREND) - 1
        return r > 0, r < 0


def near(a, b, x, y):
    return np.abs(a - b) <= MATCH * np.fmax(x.rng, y.rng)


def detect(o, h, l, c, v, avg_body):
    z, p, q, r, s = (Bars(o, h, l, c, v, avg_body, k) for k in range(5))
    up1, dn1 = trend(c, 1)
    up2, dn2 = trend(c, 2)
    up3, dn3 = trend(c, 3)
    up4, dn4 = trend(c, 4)
    up5, dn5 = trend(c, 5)
    two = z.live & p.live
    three = two & q.live
    four = three & r.live
    five = four & s.live
    out = {}
    with np.errstate(invalid="ignore"):
        hammer_shape = z.live & ~z.doji & (z.body <= SMALL * z.rng) & (z.lo >= WICK * z.body) & (z.lo >= 0.6 * z.rng) & (z.up <= 0.1 * z.rng)
        inverted_shape = z.live & ~z.doji & (z.body <= SMALL * z.rng) & (z.up >= WICK * z.body) & (z.up >= 0.6 * z.rng) & (z.lo <= 0.1 * z.rng)
        inside_range = lambda k: (k.h <= s.h) & (k.l >= s.l)
        middle = r.small & q.small & p.small & inside_range(r) & inside_range(q) & inside_range(p)

        out["bullish_engulfing"] = (1, two & p.bear & z.bull & (z.o <= p.c) & (z.c >= p.o) & (z.body > p.body) & dn2)
        out["hammer"] = (1, hammer_shape & dn1)
        out["morning_star"] = (1, three & q.bear & q.long & (p.body <= 0.5 * q.body) & (p.top <= q.c) & z.bull & z.long & (z.c > q.mid) & dn3)
        out["piercing_line"] = (1, two & p.bear & p.long & z.bull & (z.o < p.c) & (z.c > p.mid) & (z.c < p.o) & dn2)
        out["bullish_harami"] = (1, two & p.bear & p.long & z.bull & (z.top <= p.o) & (z.bot >= p.c) & (z.body <= 0.5 * p.body) & dn2)
        out["three_white_soldiers"] = (1, three & q.bull & p.bull & z.bull & q.long & p.long & z.long & q.solid & p.solid & z.solid & (p.o >= q.bot) & (p.o <= q.top) & (z.o >= p.bot) & (z.o <= p.top) & (p.c > q.c) & (z.c > p.c) & dn3)
        out["inverted_hammer"] = (1, inverted_shape & dn1)
        out["dragonfly_doji"] = (1, z.live & z.doji & (z.up <= 0.1 * z.rng) & (z.lo >= 0.6 * z.rng) & dn1)
        out["bullish_abandoned_baby"] = (1, three & q.bear & q.long & p.doji & (p.top <= q.c) & z.bull & z.long & (z.o >= p.top) & dn3)
        out["three_inside_up"] = (1, three & q.bear & q.long & p.bull & (p.top <= q.o) & (p.bot >= q.c) & (p.c > q.mid) & z.bull & (z.c > q.o) & dn3)
        out["three_outside_up"] = (1, three & q.bear & p.bull & (p.o <= q.c) & (p.c >= q.o) & (p.body > q.body) & z.bull & (z.c > p.c) & dn3)
        out["bullish_kicker"] = (1, two & p.bear & p.long & z.bull & z.long & (z.body > p.body) & (z.o > p.c) & dn2)
        out["tweezer_bottom"] = (1, two & p.bear & z.bull & near(z.l, p.l, z, p) & (np.abs(z.body - p.body) <= 0.25 * np.fmax(z.body, p.body)) & dn2)
        out["rising_three_methods"] = (1, five & s.bull & s.long & r.bear & q.bear & p.bear & middle & z.bull & z.long & (z.c > s.h) & up5)
        out["concealing_baby_swallow"] = (1, four & r.bear & r.long & q.bear & q.long & p.small & (p.top <= q.c) & z.bear & z.long & (z.top >= p.h) & (z.bot <= p.l) & dn4)
        out["mat_hold"] = (1, five & s.bull & s.long & r.bear & q.bear & p.bear & middle & (r.l >= s.mid) & (q.l >= s.mid) & (p.l >= s.mid) & z.bull & z.long & (z.c > s.h) & up5)
        out["bullish_separating_lines"] = (1, two & p.bear & z.bull & z.long & near(z.o, p.o, z, p) & up2)
        out["bullish_belt_hold"] = (1, z.live & z.bull & z.long & z.solid & (z.lo <= 0.05 * z.rng) & (z.up <= 0.2 * z.rng) & dn1)
        out["three_line_strike"] = (1, four & r.bull & q.bull & p.bull & (q.c > r.c) & (p.c > q.c) & z.bear & z.long & (z.o >= p.c) & (z.c < r.o))
        out["ladder_bottom"] = (1, five & s.bear & r.bear & q.bear & s.long & r.long & q.long & (r.c < s.c) & (q.c < r.c) & p.small & z.bull & z.long & (z.c > p.top))
        out["meeting_lines"] = (1, two & p.bear & p.long & z.bull & z.long & (z.o < p.c) & near(z.c, p.c, z, p) & dn2)

        out["bearish_engulfing"] = (-1, two & p.bull & z.bear & (z.o >= p.c) & (z.c <= p.o) & (z.body > p.body) & up2)
        out["bearish_belt_hold"] = (-1, z.live & z.bear & z.long & z.solid & (z.up <= 0.05 * z.rng) & (z.lo <= 0.2 * z.rng) & up1)
        out["three_black_crows"] = (-1, three & q.bear & p.bear & z.bear & q.long & p.long & z.long & q.solid & p.solid & z.solid & (p.o >= q.bot) & (p.o <= q.top) & (z.o >= p.bot) & (z.o <= p.top) & (p.c < q.c) & (z.c < p.c))
        out["bearish_three_line_strike"] = (-1, four & r.bear & q.bear & p.bear & (q.c < r.c) & (p.c < q.c) & z.bull & z.long & (z.o <= p.c) & (z.c > r.o))
        out["hanging_man"] = (-1, hammer_shape & up1)
        out["upside_gap_two_crows"] = (-1, three & q.bull & q.long & p.bear & p.small & (p.bot >= q.c) & z.bear & (z.body <= q.body) & (z.c < p.c) & (z.c > q.c) & up3)
        out["evening_star"] = (-1, three & q.bull & q.long & (p.body <= 0.5 * q.body) & (p.bot >= q.c) & z.bear & z.long & (z.c < q.mid) & up3)
        out["shooting_star"] = (-1, inverted_shape & up1)
        out["bearish_harami"] = (-1, two & p.bull & p.long & z.bear & (z.top <= p.c) & (z.bot >= p.o) & (z.body <= 0.5 * p.body) & up2)
        out["bearish_doji_star"] = (-1, two & p.bull & p.long & z.doji & (z.bot >= p.c) & up2)
        out["bearish_abandoned_baby"] = (-1, three & q.bull & q.long & p.doji & (p.bot >= q.c) & z.bear & z.long & (z.o <= p.bot) & up3)
        out["tweezer_top"] = (-1, two & p.bull & z.bear & near(z.h, p.h, z, p) & up2)
        out["bearish_kicker"] = (-1, two & p.bull & p.long & z.bear & z.long & (z.o < p.o) & up2)
        out["three_inside_down"] = (-1, three & q.bull & q.long & p.bear & (p.top <= q.c) & (p.bot >= q.o) & z.bear & (z.c < p.c) & up3)
        out["three_outside_down"] = (-1, three & q.bull & p.bear & (p.o >= q.c) & (p.c <= q.o) & (p.body > q.body) & z.bear & (z.c < p.c) & up3)
        out["bearish_mat_hold"] = (-1, five & s.bear & s.long & r.bull & q.bull & p.bull & middle & z.bear & z.long & (z.c < s.c) & dn5)
        out["dark_cloud_cover"] = (-1, two & p.bull & p.long & z.bear & (z.o > p.h) & (z.c < p.mid) & (z.c > p.o) & up2)
    return {k: (d, np.nan_to_num(m.astype(float)) > 0.5) for k, (d, m) in out.items()}


DIRECTION = {k: d for k, (d, _) in detect(*(np.ones((1, 8)) for _ in range(6))).items()}
NAMES = list(DIRECTION)
