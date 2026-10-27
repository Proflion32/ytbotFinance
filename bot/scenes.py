"""Manim scenes, one per planned scene. Vertical 9:16 frame (4.5 x 8 units).
Visuals live in y in [-2.3, 3.6]; the bottom band is reserved for captions."""
import html
import re
import textwrap
from pathlib import Path

import numpy as np
from manim import (BOLD, DOWN, LEFT, RIGHT, UP, Axes, Create, DashedVMobject, Dot, FadeIn,
                   GrowFromEdge, Group, LaggedStart, Line, MarkupText, MathTex, Rectangle, Scene, Text, ValueTracker, VGroup,
                   Write, always_redraw, linear, smooth, tempconfig)

from . import config, finance

C = config
FW = 3.9  # max content width


# ---------------- helpers ----------------
def txt(s, size=24, color=C.FG, bold=False, **kw):
    return Text(s, font=C.FONT, font_size=size, color=color, weight=BOLD if bold else "NORMAL", **kw)


def highlight_markup(text: str, chars: int) -> str:
    """Wraps text without ever breaking inside a word, and colours each *starred* phrase gold where it actually is.
    (Colouring by matching text would also colour every other 'n' on the card when the star is around one letter.)"""
    nbsp = "\u00a0"
    phrases = [h.strip() for h in re.findall(r"\*([^*]+)\*", text) if h.strip()]

    def keep_together(m):   # a short highlighted phrase stays on one line; a long one may wrap between its words
        h = m.group(1).strip()
        return h.replace(" ", nbsp) if len(h) <= chars + 5 else h

    plain = re.sub(r"\*([^*]+)\*", keep_together, text).replace("*", "")
    # keep maths in one piece: no line break inside brackets or next to an operator ("PV × (1 + r × n)")
    plain = re.sub(r"\([^()]*\)", lambda m: m.group(0).replace(" ", nbsp), plain)
    plain = re.sub(r" ([×÷+=−-]) ", lambda m: nbsp + m.group(1) + nbsp, plain)
    wrapped = textwrap.fill(plain, chars, break_long_words=False, break_on_hyphens=False)
    markup, pos = "", 0
    for h in phrases:   # in order, as whole words, allowing a line break between the phrase's words
        pattern = r"(?<!\w)" + r"[\s\u00a0]+".join(re.escape(w) for w in h.split()) + r"(?!\w)"
        m = re.compile(pattern).search(wrapped, pos)
        if not m:
            continue
        markup += html.escape(wrapped[pos:m.start()], quote=False) + \
            f'<span foreground="{C.GOLD}">{html.escape(m.group(0), quote=False)}</span>'
        pos = m.end()
    return markup + html.escape(wrapped[pos:], quote=False)


def rich(text, size=40, chars=14, color=C.FG):
    """Big wrapped text with *starred* words in gold."""
    markup = highlight_markup(text, chars)
    m = MarkupText(markup, font=C.FONT, font_size=size, color=color, weight=BOLD, line_spacing=0.85)
    if m.width > FW:
        m.scale_to_fit_width(FW)
    if m.height > 3.0:   # long hook text: shrink rather than spill into the captions
        m.scale_to_fit_height(3.0)
    return m


def fit(m, w=FW):
    if m.width > w:
        m.scale_to_fit_width(w)
    return m


TEXT_TYPES = {"hook", "point", "outro"}
MIN_VISUAL_S = 2.6   # the longest chart/calculator animation is ~2.2 s; a shorter scene would cut its ending off


def min_duration(spec: dict) -> float:
    return 0.0 if spec.get("type") in TEXT_TYPES or spec.get("continues") else MIN_VISUAL_S


def short_money(v):
    return finance.money(v)


class SpecScene(Scene):
    def __init__(self, spec: dict, dur: float, **kw):
        self.spec, self.dur = spec, dur
        super().__init__(**kw)

    # every builder must stay within self.dur; leftover time is filled with a hold
    def construct(self):
        s = self.spec
        if s.get("title") and s["type"] not in ("hook", "outro"):
            self.add(fit(txt(s["title"].upper(), 18, C.MUTED, bold=True)).move_to(UP * 3.45))
        getattr(self, f"b_{s['type']}")(s, self.dur)
        left = self.dur - self.renderer.time
        self._holding = True
        if left > 1.0:   # long narration: a slow push-in keeps the frame alive instead of freezing
            # freeze live counters/curves at their final values first, and leave ValueTrackers out of the group
            shown = [m for m in self.mobjects if not isinstance(m, ValueTracker)]
            for m in shown:
                m.clear_updaters()
            self.play(Group(*shown).animate.scale(1.04), run_time=left, rate_func=linear)
        elif left > 1 / C.FPS:
            self.wait(left)

    def play(self, *args, **kwargs):
        # a scene that continues the previous one (same calculator, same inputs) starts at its finished state
        # instead of replaying the same animation; the push-in above then carries it
        if self.spec.get("continues") and not getattr(self, "_holding", False):
            kwargs["run_time"] = 1 / C.FPS
        super().play(*args, **kwargs)

    def rt(self, frac, lo=0.3, hi=4.0):
        return float(np.clip(self.dur * frac, lo, hi))

    # ---------------- text scenes ----------------
    def b_hook(self, s, dur):
        m = rich(s["text"], 46, 13).move_to(UP * 0.8)
        self.play(FadeIn(m, shift=UP * 0.3, scale=0.92), run_time=self.rt(0.15, 0.3, 0.6))

    def b_point(self, s, dur):
        m = rich(s["text"], 36, 16).move_to(UP * 0.8)
        bar = Line(LEFT * 0.8, RIGHT * 0.8, color=C.ACCENT, stroke_width=8).next_to(m, DOWN, buff=0.35)
        self.play(FadeIn(m, shift=UP * 0.2), run_time=self.rt(0.15, 0.3, 0.6))
        self.play(Create(bar), run_time=self.rt(0.1, 0.3, 0.5))

    def b_outro(self, s, dur):
        m = rich(s.get("text") or C.OUTRO_TEXT, 38, 15).move_to(UP * 0.6)
        self.play(FadeIn(m, scale=0.9), run_time=self.rt(0.2, 0.3, 0.7))

    # ---------------- equations ----------------
    def b_equation(self, s, dur):
        eq = fit(MathTex(s["latex"], font_size=58, color=C.FG)).move_to(UP * 1.6)
        self.play(Write(eq), run_time=self.rt(0.35, 0.8, 2.5))
        rows = VGroup()
        for sym, meaning in s.get("legend", []):
            sym = re.sub(r"(?<![\\A-Za-z{])([A-Za-z]{2,})(?![A-Za-z}])", r"\\text{\1}", sym)  # NI -> \text{NI}
            if re.fullmatch(r"[A-Za-z]", sym) and f"\\text{{{sym}}}" in s["latex"]:
                sym = f"\\text{{{sym}}}"   # match the formula: upright D in the formula -> upright D here
            try:
                symm = MathTex(sym, font_size=40, color=C.GOLD)
            except Exception:
                symm = txt(sym, 26, C.GOLD, bold=True)
            rows.add(VGroup(symm, txt(f"= {meaning}", 22, C.FG)).arrange(RIGHT, buff=0.2))
        if len(rows):
            rows.arrange(DOWN, aligned_edge=LEFT, buff=0.28)
            fit(rows).next_to(eq, DOWN, buff=0.6)
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.5),
                      run_time=self.rt(0.35, 0.6, 3.0))

    # ---------------- calculators ----------------
    def b_growth(self, s, dur):
        p, res = s["params"], s["result"]
        P, r, Y, M = p["principal"], p["rate"], p["years"], p["monthly"]
        f = lambda x: finance.growth_value(P, r, x, M)
        ymax = max(res["final"], res["contributed"]) * 1.08
        ax = Axes(x_range=[0, Y, max(Y / 4, 1)], y_range=[0, ymax, ymax / 4], x_length=3.7, y_length=2.9,
                  tips=False, axis_config={"color": C.MUTED, "stroke_width": 2, "include_ticks": False}
                  ).move_to(DOWN * 0.3)   # high enough that the captions below never touch the axis labels
        labels = VGroup(txt("0", 16, C.MUTED).next_to(ax.c2p(0, 0), DOWN, buff=0.12),
                        txt(f"{Y} yrs", 16, C.MUTED).next_to(ax.c2p(Y, 0), DOWN, buff=0.12).align_to(ax, RIGHT))
        parts = ([f"{short_money(P)} start"] if P else []) + ([f"{short_money(M)}/mo"] if M else [])
        info = txt(" + ".join(parts) + f" at {finance.pct(r, 2)}", 18, C.MUTED)
        put_in = DashedVMobject(ax.plot(lambda x: P + 12 * M * x, x_range=[0, Y], color=C.MUTED, stroke_width=3),
                                num_dashes=30)
        if M == 0 and r > 0:   # a lump sum: show simple interest too, the line compounding pulls away from
            put_in = VGroup(put_in, DashedVMobject(ax.plot(lambda x: P * (1 + r * x), x_range=[0, Y], color=C.BLUE,
                                                           stroke_width=3), num_dashes=30))
            # labelled in the line above the chart, in the dashed line's colour, so it never sits on a curve
            info = VGroup(info, txt(f"simple interest {short_money(res['simple_final'])}", 18, C.BLUE)
                          ).arrange(RIGHT, buff=0.3)
        fit(info).next_to(ax, UP, buff=0.25)
        t = ValueTracker(0.001)
        curve = always_redraw(lambda: ax.plot(f, x_range=[0, max(t.get_value(), 0.001)],
                                              color=C.ACCENT, stroke_width=6))
        counter = always_redraw(lambda: fit(txt(short_money(f(t.get_value())), 50, C.GOLD, bold=True))
                                .move_to(UP * 2.55))
        self.play(FadeIn(ax), FadeIn(labels), FadeIn(info), run_time=0.4)
        self.add(curve, counter)
        self.play(Create(put_in), t.animate.set_value(Y), run_time=self.rt(0.6, 1.5, 6.0), rate_func=linear)
        tag = txt(f"you put in {short_money(res['contributed'])}", 18, C.MUTED).next_to(counter, DOWN, buff=0.12)
        self.play(FadeIn(tag), run_time=0.3)

    def b_compare_growth(self, s, dur):
        items = s["result"]["items"]
        top = max(i["final"] for i in items)
        colors = [C.ACCENT, C.BLUE, C.GOLD]
        rows = VGroup()
        for k, it in enumerate(items):
            lab = txt(f"{it['label']}  ({finance.pct(it['rate'], 2)}, {it['years']} yrs)", 20, C.FG, bold=True)
            bar = Rectangle(width=max(3.1 * it["final"] / top, 0.05), height=0.42, fill_color=colors[k],
                            fill_opacity=1, stroke_width=0)
            val = txt(short_money(it["final"]), 22, colors[k], bold=True)
            rows.add(VGroup(fit(lab), bar, val))
        for r in rows:
            r[0].align_to(r[1], LEFT)
        y = 2.6
        for r in rows:
            r[0].move_to([-1.95 + r[0].width / 2, y, 0])
            r[1].move_to([-1.95 + r[1].width / 2, y - 0.45, 0])
            r[2].next_to(r[1], DOWN, buff=0.12).align_to(r[1], LEFT)
            y -= 1.4
        self.play(*[FadeIn(r[0]) for r in rows], run_time=0.4)
        self.play(*[GrowFromEdge(r[1], LEFT) for r in rows], run_time=self.rt(0.35, 1.0, 3.0))
        self.play(*[FadeIn(r[2], shift=UP * 0.1) for r in rows], run_time=0.4)
        gap = txt(f"Gap: {short_money(s['result']['gap'])}", 26, C.GOLD, bold=True).move_to(DOWN * 1.75)
        self.play(FadeIn(gap, scale=1.1), run_time=0.4)

    def b_loan(self, s, dur):
        p, res = s["params"], s["result"]
        head = txt(f"{short_money(p['principal'])} at {finance.pct(p['rate'], 2)} for {p['years']:g} yrs", 20, C.MUTED)
        fit(head).move_to(UP * 2.95)
        pay_l = txt("Monthly payment", 20, C.FG).move_to(UP * 2.3)
        pay = txt(short_money(res["payment"]), 52, C.GOLD, bold=True).move_to(UP * 1.6)
        total = res["total_paid"]
        w_p = min(max(3.8 * p["principal"] / total, 0.02), 3.78)
        bar_p = Rectangle(width=w_p, height=0.55, fill_color=C.BLUE, fill_opacity=1, stroke_width=0)
        bar_i = Rectangle(width=3.8 - w_p, height=0.55, fill_color=C.RED, fill_opacity=1, stroke_width=0)
        bars = VGroup(bar_p, bar_i).arrange(RIGHT, buff=0).move_to(DOWN * 0.1)
        leg = VGroup(
            VGroup(txt("Borrowed", 18, C.BLUE, bold=True), txt(short_money(p["principal"]), 24, C.FG, bold=True)
                   ).arrange(DOWN, buff=0.08),
            VGroup(txt("Interest", 18, C.RED, bold=True), txt(short_money(res["interest"]), 24, C.FG, bold=True)
                   ).arrange(DOWN, buff=0.08),
        ).arrange(RIGHT, buff=1.0).next_to(bars, DOWN, buff=0.35)
        tot = txt(f"Total paid: {short_money(total)}", 24, C.GOLD, bold=True).next_to(leg, DOWN, buff=0.4)
        self.play(FadeIn(head), FadeIn(pay_l), FadeIn(pay, scale=1.2), run_time=self.rt(0.15, 0.4, 0.8))
        self.play(GrowFromEdge(bar_p, LEFT), run_time=self.rt(0.15, 0.4, 1.0))
        self.play(GrowFromEdge(bar_i, LEFT), run_time=self.rt(0.2, 0.5, 1.5))
        self.play(FadeIn(leg), FadeIn(fit(tot)), run_time=0.4)

    def b_rule72(self, s, dur):
        r, res = s["params"]["rate"], s["result"]
        rate_txt = f"{r * 100:g}"
        eq = fit(MathTex(r"\frac{72}{" + rate_txt + r"} \approx " + f"{res['approx']:.1f}",
                         font_size=80, color=C.FG)).move_to(UP * 1.4)
        sub = txt("years to double your money", 22, C.MUTED).next_to(eq, DOWN, buff=0.35)
        exact = txt(f"Exact answer: {res['exact']:.1f} years", 22, C.GOLD, bold=True).next_to(sub, DOWN, buff=0.6)
        self.play(Write(eq), run_time=self.rt(0.3, 0.8, 2.0))
        self.play(FadeIn(sub), run_time=0.4)
        self.play(FadeIn(exact, shift=UP * 0.1), run_time=0.4)

    def b_real_return(self, s, dur):
        p, res = s["params"], s["result"]
        head = fit(txt(f"{short_money(p['principal'])} at {finance.pct(p['nominal_rate'], 2)} for {p['years']} yrs, "
                       f"{finance.pct(p['inflation'], 2)} inflation", 19, C.MUTED)).move_to(UP * 2.95)
        top = res["nominal_final"]
        rows = VGroup()
        for label, value, col in (("Your balance", res["nominal_final"], C.BLUE),
                                  ("What it buys in today's money", res["real_final"], C.GOLD)):
            lab = fit(txt(label, 20, C.FG, bold=True))
            bar = Rectangle(width=max(3.6 * value / top, 0.05), height=0.5, fill_color=col, fill_opacity=1,
                            stroke_width=0)
            val = txt(short_money(value), 30, col, bold=True)
            rows.add(VGroup(lab, bar, val))
        y = 2.25
        for r in rows:
            r[0].move_to([-1.9 + r[0].width / 2, y, 0])
            r[1].move_to([-1.9 + r[1].width / 2, y - 0.5, 0])
            r[2].next_to(r[1], DOWN, buff=0.14).align_to(r[1], LEFT)
            y -= 1.75
        real = txt(f"Real return: {finance.pct(res['real_rate'], 2)} a year", 26,
                   C.ACCENT if res["real_rate"] >= 0 else C.RED, bold=True)
        fit(real).move_to(DOWN * 1.2)
        note = fit(txt(f"not {finance.pct(p['nominal_rate'], 2)}", 20, C.MUTED)).next_to(real, DOWN, buff=0.12)
        self.play(FadeIn(head), *[FadeIn(r[0]) for r in rows], run_time=0.4)
        self.play(GrowFromEdge(rows[0][1], LEFT), FadeIn(rows[0][2]), run_time=self.rt(0.2, 0.5, 1.5))
        self.play(GrowFromEdge(rows[1][1], LEFT), FadeIn(rows[1][2]), run_time=self.rt(0.2, 0.5, 1.5))
        self.play(FadeIn(real, scale=1.1), FadeIn(note), run_time=0.4)

    def b_present_value(self, s, dur):
        p, res = s["params"], s["result"]
        A, r, Y = p["amount"], p["rate"], p["years"]
        head = fit(txt(f"{short_money(A)} in {Y} years, discounted at {finance.pct(r, 2)}", 20, C.MUTED)).move_to(UP * 2.95)
        eq = fit(MathTex(r"PV = \frac{" + f"{A:,.0f}".replace(",", "{,}") + r"}{(1 + " + f"{r:g}" + r")^{" + f"{Y}" + r"}}",
                         font_size=52, color=C.FG)).move_to(UP * 1.85)
        rows = VGroup()
        for label, value, col in (("Paid in the future", A, C.BLUE), ("Worth today", res["present_value"], C.GOLD)):
            lab = fit(txt(label, 20, C.FG, bold=True))
            bar = Rectangle(width=max(2.0 * value / A, 0.05), height=0.5, fill_color=col, fill_opacity=1,
                            stroke_width=0)   # max 2.0 wide so the value always fits to its right
            val = fit(txt(short_money(value), 28, col, bold=True), 1.7)
            rows.add(VGroup(lab, bar, val))
        y = 0.95
        for row in rows:
            row[0].move_to([-1.9 + row[0].width / 2, y, 0])
            row[1].move_to([-1.9 + row[1].width / 2, y - 0.48, 0])
            row[2].next_to(row[1], RIGHT, buff=0.15)
            y -= 1.35
        self.play(FadeIn(head), Write(eq), run_time=self.rt(0.25, 0.6, 2.0))
        self.play(*[FadeIn(row[0]) for row in rows], GrowFromEdge(rows[0][1], LEFT), FadeIn(rows[0][2]),
                  run_time=self.rt(0.15, 0.4, 1.2))
        self.play(GrowFromEdge(rows[1][1], LEFT), FadeIn(rows[1][2]), run_time=self.rt(0.2, 0.5, 1.5))

    def b_inflation(self, s, dur):
        p, res = s["params"], s["result"]
        A, r, Y = p["amount"], p["rate"], p["years"]
        head = fit(txt(f"{short_money(A)} after {Y} years of {finance.pct(r, 2)} inflation", 20, C.MUTED)).move_to(UP * 2.9)
        t = ValueTracker(0)
        val = lambda: A / (1 + r) ** t.get_value()
        counter = always_redraw(lambda: txt(short_money(val()), 58, C.RED, bold=True).move_to(UP * 1.9))
        base = Rectangle(width=3.6, height=0.6, stroke_color=C.MUTED, stroke_width=2).move_to(UP * 0.5)
        left_x = base.get_left()[0]
        fill = always_redraw(lambda: Rectangle(width=max(3.6 * val() / A, 0.02), height=0.6, fill_color=C.RED,
                                               fill_opacity=1, stroke_width=0
                                               ).move_to([left_x + 1.8 * val() / A, 0.5, 0]))
        cap = txt("of buying power left", 20, C.FG).next_to(base, DOWN, buff=0.3)
        self.play(FadeIn(head), FadeIn(base), FadeIn(cap), run_time=0.4)
        self.add(fill, counter)
        self.play(t.animate.set_value(Y), run_time=self.rt(0.55, 1.2, 5.0), rate_func=smooth)
        lost = txt(f"-{finance.pct(res['lost_pct'], 0)}", 34, C.RED, bold=True).next_to(cap, DOWN, buff=0.35)
        self.play(FadeIn(lost, scale=1.2), run_time=0.3)

    # ---------------- exam-level calculators ----------------
    def _plain_axes(self, x_range, y_range, x_len=3.6, y_len=2.6, center=DOWN * 0.35):
        return Axes(x_range=x_range, y_range=y_range, x_length=x_len, y_length=y_len, tips=False,
                    axis_config={"color": C.MUTED, "stroke_width": 2, "include_ticks": False}).move_to(center)

    def _result(self, label, value, color=C.GOLD, y=2.55):
        head = txt(value, 50, color, bold=True)
        lab = txt(label, 19, C.MUTED)
        return fit(VGroup(lab, head).arrange(DOWN, buff=0.1)).move_to(UP * y)

    def b_ear(self, s, dur):
        p, res = s["params"], s["result"]
        r, m = p["stated_rate"], p["periods"]
        eq = fit(MathTex(r"\text{EAR} = \left(1 + \frac{" + f"{r:g}" + "}{" + f"{m:g}" + r"}\right)^{" + f"{m:g}"
                         + r"} - 1", font_size=50, color=C.FG)).move_to(UP * 1.9)
        rows = VGroup()
        top = res["ear"] or 1
        for label, value, col in ((f"Stated rate, compounded {m:g}x a year", r, C.BLUE),
                                  ("Effective annual rate", res["ear"], C.GOLD)):
            lab = fit(txt(label, 19, C.FG, bold=True))
            bar = Rectangle(width=max(2.3 * value / top, 0.05), height=0.45, fill_color=col, fill_opacity=1,
                            stroke_width=0)
            val = fit(txt(finance.pct(value, 2), 28, col, bold=True), 1.3)
            rows.add(VGroup(lab, bar, val))
        y = 0.7
        for row in rows:
            row[0].move_to([-1.9 + row[0].width / 2, y, 0])
            row[1].move_to([-1.9 + row[1].width / 2, y - 0.45, 0])
            row[2].next_to(row[1], RIGHT, buff=0.15)
            y -= 1.3
        self.play(Write(eq), run_time=self.rt(0.3, 0.8, 2.0))
        self.play(FadeIn(rows[0][0]), GrowFromEdge(rows[0][1], LEFT), FadeIn(rows[0][2]), run_time=self.rt(0.15, 0.4, 1.0))
        self.play(FadeIn(rows[1][0]), GrowFromEdge(rows[1][1], LEFT), FadeIn(rows[1][2]), run_time=self.rt(0.2, 0.5, 1.2))

    def b_npv(self, s, dur):
        p, res = s["params"], s["result"]
        cfs, pvs = p["cashflows"], res["pvs"]
        n = len(cfs)
        head = fit(txt(f"Cash flows discounted at {finance.pct(p['rate'], 2)}", 20, C.MUTED)).move_to(UP * 3.0)
        scale = 1.1 / (max(abs(c) for c in cfs) or 1)
        base_y, w = -0.1, 3.8 / n
        line = Line([-1.95, base_y, 0], [1.95, base_y, 0], color=C.MUTED, stroke_width=2)
        ghosts, solids, years = VGroup(), VGroup(), VGroup()
        for k, (cf, pv) in enumerate(zip(cfs, pvs)):
            x = -1.9 + w * (k + 0.5)
            for group, v, style in ((ghosts, cf, "ghost"), (solids, pv, "solid")):
                h = max(abs(v) * scale, 0.02)
                col = C.RED if v < 0 else (C.MUTED if style == "ghost" else C.ACCENT)
                b = Rectangle(width=w * 0.62, height=h, fill_color=col, fill_opacity=0.25 if style == "ghost" else 1,
                              stroke_color=col, stroke_width=2 if style == "ghost" else 0)
                b.move_to([x, base_y + (h / 2 if v >= 0 else -h / 2), 0])
                group.add(b)
            years.add(txt(f"Y{k}", 15, C.MUTED).move_to([x, -1.42, 0]))
        leg = fit(txt("outline = cash flow,  solid = value today", 16, C.MUTED)).move_to(DOWN * 1.85)
        npv_col = C.ACCENT if res["npv"] >= 0 else C.RED
        result = self._result("Net present value", finance.money(res["npv"]), npv_col, y=2.15)
        irr = fit(txt(f"IRR: {finance.pct(res['irr'], 1)}", 20, C.FG, bold=True)) if res["irr"] is not None else VGroup()
        irr.next_to(result, DOWN, buff=0.1)
        self.play(FadeIn(head), FadeIn(line), FadeIn(years), FadeIn(leg), run_time=0.4)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN if v >= 0 else UP) for b, v in zip(ghosts, cfs)], lag_ratio=0.2),
                  run_time=self.rt(0.25, 0.8, 2.5))
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN if v >= 0 else UP) for b, v in zip(solids, pvs)], lag_ratio=0.2),
                  run_time=self.rt(0.25, 0.8, 2.5))
        self.play(FadeIn(result, scale=1.1), FadeIn(irr), run_time=0.4)

    def b_bond(self, s, dur):
        p, res = s["params"], s["result"]
        F, c, y0, Y, fq = p["face"], p["coupon_rate"], p["ytm"], p["years"], p["freq"]
        lo_y, hi_y = max(y0 - 0.04, 0.001), y0 + 0.04
        price = lambda yy: finance.bond_price(F, c, yy, Y, fq)
        p_hi, p_lo = price(lo_y), price(hi_y)
        pad = (p_hi - p_lo) * 0.1
        ax = self._plain_axes([lo_y, hi_y, 0.01], [p_lo - pad, p_hi + pad, (p_hi - p_lo) / 4], center=DOWN * 0.45,
                              y_len=2.4)
        curve = ax.plot(price, x_range=[lo_y, hi_y], color=C.ACCENT, stroke_width=5)
        par_y = min(max(F, p_lo - pad), p_hi + pad)
        par = DashedVMobject(Line(ax.c2p(lo_y, par_y), ax.c2p(hi_y, par_y), color=C.MUTED, stroke_width=2),
                             num_dashes=24)
        par_lbl = VGroup()   # the face value is named in the info line; a label on the chart can sit on the curve
        x_lbls = VGroup(txt(finance.pct(lo_y, 1), 15, C.MUTED).next_to(ax.c2p(lo_y, p_lo - pad), DOWN, buff=0.1).align_to(ax, LEFT),
                        txt("yield", 15, C.MUTED).next_to(ax.c2p((lo_y + hi_y) / 2, p_lo - pad), DOWN, buff=0.1),
                        txt(finance.pct(hi_y, 1), 15, C.MUTED).next_to(ax.c2p(hi_y, p_lo - pad), DOWN, buff=0.1).align_to(ax, RIGHT))
        info = fit(txt(f"{finance.pct(c, 2)} coupon, {Y} yrs, yield {finance.pct(y0, 2)}, dashed = face {short_money(F)}",
                       17, C.MUTED)).next_to(ax, UP, buff=0.2)
        dot = Dot(ax.c2p(y0, res["price"]), color=C.GOLD, radius=0.08)
        result = self._result("Bond price", finance.money_cents(res["price"]), y=2.6)
        dur_t = fit(txt(f"Modified duration: {res['mod_duration']:.2f}", 18, C.FG, bold=True)).next_to(result, DOWN, buff=0.1)
        self.play(FadeIn(ax), FadeIn(x_lbls), FadeIn(info), FadeIn(par), FadeIn(par_lbl), run_time=0.4)
        self.play(Create(curve), run_time=self.rt(0.35, 1.0, 3.0))
        up_dot = Dot(ax.c2p(y0 + 0.01, res["price_up"]), color=C.RED, radius=0.07)
        up_t = fit(txt(f"Yield +1 point: {finance.money_cents(res['price_up'])} "
                       f"({finance.pct(res['price_change'], 1)})", 18, C.RED, bold=True)).next_to(dur_t, DOWN, buff=0.1)
        self.play(FadeIn(dot, scale=2), FadeIn(result), run_time=0.4)
        self.play(FadeIn(dur_t), run_time=0.3)
        self.play(FadeIn(up_dot, scale=2), FadeIn(up_t), run_time=0.3)

    def b_capm(self, s, dur):
        p, res = s["params"], s["result"]
        rf, b, rm, er = p["rf"], p["beta"], p["market_return"], res["expected_return"]
        bmin, bmax = min(0.0, b - 0.3), max(2.0, b + 0.4)   # a negative beta still lands on the chart
        ys = [rf + bmin * (rm - rf), rf + bmax * (rm - rf), er, 0]
        lo, hi = min(ys), max(ys)
        pad = (hi - lo) * 0.12 or 0.01
        ax = self._plain_axes([bmin, bmax, 0.5], [lo - pad, hi + pad, (hi - lo + 2 * pad) / 4], center=DOWN * 0.45,
                              y_len=2.4)
        sml = Line(ax.c2p(bmin, rf + bmin * (rm - rf)), ax.c2p(bmax, rf + bmax * (rm - rf)), color=C.ACCENT,
                   stroke_width=5)
        mkt = Dot(ax.c2p(1, rm), color=C.BLUE, radius=0.07)
        mkt_l = txt("market", 15, C.BLUE).next_to(mkt, DOWN + RIGHT, buff=0.05)
        stock = Dot(ax.c2p(b, er), color=C.GOLD, radius=0.09)
        x_lbls = VGroup(txt(f"beta {bmin:g}", 15, C.MUTED).next_to(ax.c2p(bmin, lo - pad), DOWN, buff=0.1).align_to(ax, LEFT),
                        txt(f"beta {bmax:g}", 15, C.MUTED).next_to(ax.c2p(bmax, lo - pad), DOWN, buff=0.1).align_to(ax, RIGHT))
        eq = fit(MathTex(f"{rf * 100:g}\\% + {b:g} \\times ({rm * 100:g}\\% - {rf * 100:g}\\%)", font_size=40,
                         color=C.FG)).next_to(ax, UP, buff=0.2)
        result = self._result(f"Expected return, beta {b:g}", finance.pct(er, 2), y=2.55)
        self.play(FadeIn(ax), FadeIn(x_lbls), Write(eq), run_time=self.rt(0.25, 0.6, 1.5))
        self.play(Create(sml), FadeIn(mkt), FadeIn(mkt_l), run_time=self.rt(0.25, 0.6, 1.8))
        self.play(FadeIn(stock, scale=2), FadeIn(result), run_time=0.4)

    def b_portfolio(self, s, dur):
        p, res = s["params"], s["result"]
        args = (p["return_1"], p["return_2"], p["risk_1"], p["risk_2"], p["correlation"])
        pts = [finance.portfolio_risk(*args, w / 50) for w in range(51)]
        xs, ys = [sd for _, sd in pts], [r for r, _ in pts]
        xlo, xhi = 0, max(xs) * 1.15
        ylo, yhi = min(ys + [0]), max(ys) * 1.2 if max(ys) > 0 else 0.01
        ax = self._plain_axes([xlo, xhi, xhi / 4], [ylo, yhi, (yhi - ylo) / 4], center=DOWN * 0.45, y_len=2.4)
        curve = VGroup(*[Line(ax.c2p(xs[k], ys[k]), ax.c2p(xs[k + 1], ys[k + 1]), color=C.ACCENT, stroke_width=5)
                         for k in range(50)])
        a, b = ax.c2p(p["risk_1"], p["return_1"]), ax.c2p(p["risk_2"], p["return_2"])
        straight = DashedVMobject(Line(b, a, color=C.MUTED, stroke_width=2), num_dashes=20)
        dots = VGroup(Dot(a, color=C.BLUE, radius=0.07), Dot(b, color=C.BLUE, radius=0.07))
        labels = VGroup(*[txt(lab, 15, C.BLUE).next_to(pt, RIGHT if pt[0] < 0.6 else LEFT, buff=0.08)
                          for lab, pt in ((p["label_1"], a), (p["label_2"], b))])   # labels stay inside the frame
        me = Dot(ax.c2p(res["port_risk"], res["port_return"]), color=C.GOLD, radius=0.09)
        x_lbls = VGroup(txt("risk 0", 15, C.MUTED).next_to(ax.c2p(0, ylo), DOWN, buff=0.1).align_to(ax, LEFT),
                        txt(finance.pct(xhi, 0), 15, C.MUTED).next_to(ax.c2p(xhi, ylo), DOWN, buff=0.1).align_to(ax, RIGHT))
        info = fit(txt(f"{finance.pct(p['weight_1'], 0)} {p['label_1']}, correlation {p['correlation']:g}", 18,
                       C.MUTED)).next_to(ax, UP, buff=0.2)
        result = self._result(f"Risk {finance.pct(res['port_risk'], 1)}, not {finance.pct(res['avg_risk'], 1)}",
                              f"{finance.pct(res['port_return'], 2)} return", y=2.55)
        self.play(FadeIn(ax), FadeIn(x_lbls), FadeIn(info), FadeIn(dots), FadeIn(labels), run_time=0.4)
        self.play(Create(straight), run_time=self.rt(0.15, 0.4, 1.0))
        self.play(Create(curve), run_time=self.rt(0.3, 0.8, 2.5))
        self.play(FadeIn(me, scale=2), FadeIn(result), run_time=0.4)

    def b_wacc(self, s, dur):
        p, res = s["params"], s["result"]
        rows = VGroup()
        for label, weight, cost, col in (("Equity", res["equity_weight"], p["cost_equity"], C.BLUE),
                                         ("Debt, after tax", res["debt_weight"], res["after_tax_debt"], C.ACCENT)):
            lab = fit(txt(f"{label}: {finance.pct(weight, 0)} of funding", 20, C.FG, bold=True))
            bar = Rectangle(width=max(3.6 * weight, 0.05), height=0.45, fill_color=col, fill_opacity=1, stroke_width=0)
            val = fit(txt(f"costs {finance.pct(cost, 2)}", 22, col, bold=True))
            rows.add(VGroup(lab, bar, val))
        y = 1.5
        for row in rows:
            row[0].move_to([-1.9 + row[0].width / 2, y, 0])
            row[1].move_to([-1.9 + row[1].width / 2, y - 0.45, 0])
            row[2].next_to(row[1], DOWN, buff=0.1).align_to(row[1], LEFT)
            y -= 1.45
        note = fit(txt(f"debt {finance.pct(p['cost_debt'], 2)} x (1 - {finance.pct(p['tax_rate'], 0)} tax)", 17,
                       C.MUTED)).move_to(DOWN * 1.55)
        result = self._result("WACC", finance.pct(res["wacc"], 2), y=2.65)
        self.play(*[FadeIn(r[0]) for r in rows], run_time=0.4)
        self.play(*[GrowFromEdge(r[1], LEFT) for r in rows], *[FadeIn(r[2]) for r in rows], FadeIn(note),
                  run_time=self.rt(0.3, 0.8, 2.5))
        self.play(FadeIn(result, scale=1.1), run_time=0.4)

    def b_ddm(self, s, dur):
        p, res = s["params"], s["result"]
        D1, r, g = res["next_dividend"], p["required_return"], p["growth_rate"]
        eq = fit(MathTex(r"V_0 = \frac{D_1}{r - g} = \frac{" + f"{D1:.2f}" + "}{" + f"{r:g} - {g:g}" + "}",
                         font_size=50, color=C.FG)).move_to(UP * 2.05)
        result = fit(txt(finance.money_cents(res["value"]), 50, C.GOLD, bold=True)).next_to(eq, DOWN, buff=0.3)
        cases = [(f"growth {finance.pct(g - 0.01, 2)}", res["value_low"]), (f"growth {finance.pct(g, 2)}", res["value"]),
                 (f"growth {finance.pct(g + 0.01, 2)}", res["value_high"])]
        cases = [(lab, v) for lab, v in cases if v is not None and v > 0]
        top = max(v for _, v in cases)
        rows = VGroup()
        for lab, v in cases:
            col = C.GOLD if v == res["value"] else C.BLUE
            rows.add(VGroup(fit(txt(lab, 17, C.MUTED), 1.5),
                            Rectangle(width=max(1.25 * v / top, 0.05), height=0.35, fill_color=col, fill_opacity=1,
                                      stroke_width=0),
                            txt(finance.money_cents(v), 19, col, bold=True)))
        y = -0.05
        for row in rows:
            row[0].move_to([-1.95 + row[0].width / 2, y, 0])
            row[1].move_to([-0.5 + row[1].width / 2, y, 0])
            row[2].next_to(row[1], RIGHT, buff=0.1)
            if row[2].get_right()[0] > 2.15:   # a very large share value: shrink it rather than run off the edge
                row[2].scale_to_fit_width(max(2.15 - row[1].get_right()[0] - 0.1, 0.4)).next_to(row[1], RIGHT, buff=0.1)
            y -= 0.6
        cap = fit(txt("small change in growth, big change in value", 16, C.MUTED)).next_to(rows, UP, buff=0.2)
        self.play(Write(eq), run_time=self.rt(0.3, 0.8, 2.0))
        self.play(FadeIn(result, scale=1.1), run_time=0.4)
        self.play(FadeIn(cap), *[FadeIn(r[0]) for r in rows], *[GrowFromEdge(r[1], LEFT) for r in rows],
                  *[FadeIn(r[2]) for r in rows], run_time=self.rt(0.3, 0.6, 2.0))

    def b_option(self, s, dur):
        p, res = s["params"], s["result"]
        K, prem, kind, pos = p["strike"], p["premium"], p["kind"], p["position"]
        lo, hi = K * 0.6, K * 1.4
        prof = lambda S: finance.option_profit(kind, pos, K, prem, S)
        vals = [prof(lo), prof(hi), prof(K), 0.0]   # always show the zero-profit line
        ylo, yhi = min(vals), max(vals)
        pad = (yhi - ylo) * 0.12 or 1
        ax = self._plain_axes([lo, hi, (hi - lo) / 4], [ylo - pad, yhi + pad, (yhi - ylo + 2 * pad) / 4],
                              center=DOWN * 0.45, y_len=2.4)
        zero = Line(ax.c2p(lo, 0), ax.c2p(hi, 0), color=C.MUTED, stroke_width=2)
        path = VGroup(Line(ax.c2p(lo, prof(lo)), ax.c2p(K, prof(K)), color=C.ACCENT, stroke_width=5),
                      Line(ax.c2p(K, prof(K)), ax.c2p(hi, prof(hi)), color=C.ACCENT, stroke_width=5))
        be = Dot(ax.c2p(res["breakeven"], 0), color=C.GOLD, radius=0.08) if lo <= res["breakeven"] <= hi else VGroup()
        x_lbls = VGroup(txt(short_money(lo), 15, C.MUTED).next_to(ax.c2p(lo, ylo - pad), DOWN, buff=0.1).align_to(ax, LEFT),
                        txt("price at expiry", 15, C.MUTED).next_to(ax.c2p(K, ylo - pad), DOWN, buff=0.1),
                        txt(short_money(hi), 15, C.MUTED).next_to(ax.c2p(hi, ylo - pad), DOWN, buff=0.1).align_to(ax, RIGHT))
        info = fit(txt(f"{pos.title()} {kind}: strike {short_money(K)}, premium {short_money(prem)}", 18,
                       C.MUTED)).next_to(ax, UP, buff=0.2)
        result = self._result("Breakeven", short_money(res["breakeven"]), y=2.55)
        self.play(FadeIn(ax), FadeIn(zero), FadeIn(x_lbls), FadeIn(info), run_time=0.4)
        self.play(Create(path), run_time=self.rt(0.35, 1.0, 2.5), rate_func=linear)
        self.play(FadeIn(be, scale=2), FadeIn(result), run_time=0.4)

    # ---------------- real data ----------------
    def _footer(self, src):
        return fit(txt(src, 14, C.MUTED), 4.1).move_to(UP * 2.52)

    def b_fred_chart(self, s, dur):
        d = s["data"]
        vals = d["values"]
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.12 or 1
        lo = min(lo - pad, 0) if d["unit"] == "%" and lo < pad * 3 else lo - pad
        ax = Axes(x_range=[0, len(vals) - 1, max((len(vals) - 1) / 4, 1)], y_range=[lo, hi + pad, (hi + pad - lo) / 4],
                  x_length=3.8, y_length=3.0, tips=False,
                  axis_config={"color": C.MUTED, "stroke_width": 2, "include_ticks": False}).move_to(DOWN * 0.2)
        title = fit(txt(d["label"], 22, C.FG, bold=True)).move_to(UP * 2.85)
        line = ax.plot_line_graph(list(range(len(vals))), vals, line_color=C.ACCENT, add_vertex_dots=False,
                                  stroke_width=5)
        if d["unit"] == "%":
            fmt = lambda v: f"{v:.1f}%"
        elif d["unit"] == "$":
            fmt = short_money
        else:
            fmt = lambda v: f"{v:,.0f}"
        dot = Dot(ax.c2p(len(vals) - 1, vals[-1]), color=C.GOLD, radius=0.07)
        latest = txt(fmt(vals[-1]), 30, C.GOLD, bold=True).next_to(dot, UP, buff=0.12)
        latest.shift(LEFT * max(latest.get_right()[0] - 2.1, 0))  # keep inside the frame
        # start value sits in the axis-label row ("2016: 1.5%"), where the line can never cross it
        start_lbl = txt(f"{d['dates'][0][:4]}: {fmt(vals[0])}", 16, C.MUTED)
        start_lbl.next_to(ax.c2p(0, lo), DOWN, buff=0.12).align_to(ax, LEFT)
        end_lbl = txt(d["dates"][-1][:4], 16, C.MUTED).next_to(ax.c2p(len(vals) - 1, lo), DOWN, buff=0.12)
        yrs = VGroup(start_lbl, end_lbl)
        self.play(FadeIn(title), FadeIn(ax), FadeIn(yrs), FadeIn(self._footer(d["source"])), run_time=0.4)
        self.play(Create(line), run_time=self.rt(0.55, 1.2, 5.0), rate_func=linear)
        self.play(FadeIn(dot, scale=2), FadeIn(latest), run_time=0.35)

    def b_sec_chart(self, s, dur):
        d = s["data"]
        vals = d["values"]
        top, bot = max(max(vals), 0), min(min(vals), 0)
        span = (top - bot) or 1
        H = 2.6
        base_y = -1.3 + H * (-bot / span)
        title = fit(txt(d["label"], 22, C.FG, bold=True)).move_to(UP * 2.85)
        n = len(vals)
        w = 3.8 / n
        bars, labels, years = VGroup(), VGroup(), VGroup()
        for k, v in enumerate(vals):
            h = max(H * abs(v) / span, 0.02)
            x = -1.9 + w * (k + 0.5)
            col = C.ACCENT if v >= 0 else C.RED
            b = Rectangle(width=w * 0.7, height=h, fill_color=col, fill_opacity=1, stroke_width=0)
            b.move_to([x, base_y + (h / 2 if v >= 0 else -h / 2), 0])
            bars.add(b)
            label = f"{v:.1f}%" if d.get("unit") == "%" else finance.money_short(v)
            labels.add(fit(txt(label, 17, C.FG, bold=True), w * 0.85)
                       .next_to(b, UP if v >= 0 else DOWN, buff=0.08))
            years.add(txt(d["labels"][k], 15, C.MUTED).move_to([x, -1.8, 0]))
        axis = Line([-1.95, base_y, 0], [1.95, base_y, 0], color=C.MUTED, stroke_width=2)
        self.play(FadeIn(title), FadeIn(axis), FadeIn(years), FadeIn(self._footer(d["source"])), run_time=0.4)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN if v >= 0 else UP) for b, v in zip(bars, vals)],
                              lag_ratio=0.25), run_time=self.rt(0.4, 1.0, 3.5))
        self.play(FadeIn(labels), run_time=0.4)

    def b_company_compare(self, s, dur):
        d = s["data"]
        vals = d["values"]
        pct_unit = d.get("unit") == "%"
        top = max(abs(v) for v in vals) or 1
        title = fit(txt(d["label"], 24, C.FG, bold=True)).move_to(UP * 2.85)
        sub = txt("each company's latest fiscal year", 16, C.MUTED).next_to(title, DOWN, buff=0.12)
        colors = [C.BLUE, C.GOLD, C.ACCENT]
        rows = VGroup()
        for k, (name, v, y) in enumerate(zip(d["names"], vals, d["years"])):
            head = VGroup(txt(name, 22, C.FG, bold=True), txt(f"FY{str(y)[2:]}", 16, C.MUTED)).arrange(RIGHT, buff=0.2)
            fit(head, 3.9)
            col = C.RED if v < 0 else colors[k % 3]
            bar = Rectangle(width=max(2.3 * abs(v) / top, 0.05), height=0.5, fill_color=col, fill_opacity=1,
                            stroke_width=0)
            val = fit(txt(f"{v:.1f}%" if pct_unit else finance.money_short(v), 26, col, bold=True), 1.4)
            rows.add(VGroup(head, bar, val))
        y = 1.55
        for row in rows:
            row[0].move_to([-1.9 + row[0].width / 2, y, 0])
            row[1].move_to([-1.9 + row[1].width / 2, y - 0.5, 0])
            row[2].next_to(row[1], RIGHT, buff=0.15)
            y -= 1.3
        self.play(FadeIn(title), FadeIn(sub), FadeIn(self._footer(d["source"]).next_to(sub, DOWN, buff=0.1)),
                  *[FadeIn(r[0]) for r in rows], run_time=0.4)
        self.play(LaggedStart(*[GrowFromEdge(r[1], LEFT) for r in rows], lag_ratio=0.35),
                  run_time=self.rt(0.35, 0.8, 2.5))
        self.play(*[FadeIn(r[2], shift=LEFT * 0.1) for r in rows], run_time=0.4)


def render(spec: dict, dur: float, out_dir: Path, idx: int) -> Path:
    settings = {
        "media_dir": str(out_dir / "manim"),
        "output_file": f"scene_{idx:02d}",
        "pixel_width": C.WIDTH, "pixel_height": C.HEIGHT, "frame_rate": C.FPS,
        "frame_height": 8.0, "frame_width": 4.5,
        "background_color": C.BG,
        "disable_caching": True, "verbosity": "ERROR", "progress_bar": "none",
        "write_to_movie": True, "preview": False,
    }
    with tempconfig(settings):
        try:
            sc = SpecScene(spec, dur)
            sc.render()
        except Exception as e:
            print(f"[scenes] WARNING scene {idx} ({spec.get('type')}) failed to draw: {e}; using a text card")
            spec["render_error"] = f"{type(e).__name__}: {e}"[:300]   # saved to plan.json so it can't go unnoticed
            fb = {"type": "point", "title": spec.get("title", ""),
                  "text": spec.get("title") or " ".join(spec.get("narration", "").split()[:8])}
            sc = SpecScene(fb, dur)
            sc.render()
        return Path(sc.renderer.file_writer.movie_file_path)
