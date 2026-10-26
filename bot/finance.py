"""All on-screen and spoken numbers come from here, never from the LLM.
The LLM only chooses inputs (principal, rate, years...)."""
import math

from . import config


# ---------- formatting ----------
def money(v: float, spoken: bool = False) -> str:
    c = config.CURRENCY
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e12:
        s = f"{_trim(f'{a / 1e12:.1f}')} trillion" if spoken else f"{a / 1e12:.2f}T"
    elif a >= 1e9:
        s = f"{_trim(f'{a / 1e9:.1f}')} billion" if spoken else f"{a / 1e9:.1f}B"
    elif a >= 1e6:
        s = f"{_trim(f'{a / 1e6:.2f}')} million" if spoken else f"{a / 1e6:.2f}M"
    elif a >= 100 or a == int(a):
        s = f"{a:,.0f}"
    else:
        s = f"{a:,.2f}"
    return f"{sign}{c}{s}"


def money_short(v: float) -> str:
    """Compact label for tight spaces (bar tops): 3 significant figures, e.g. $394B, $39.4B, $500M."""
    a, sign, c = abs(v), "-" if v < 0 else "", config.CURRENCY
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            x = a / div
            digits = 0 if x >= 100 else 1 if x >= 10 else 2
            return f"{sign}{c}{_trim(f'{x:.{digits}f}')}{suf}"
    return f"{sign}{c}{a:,.0f}"


def _trim(s: str) -> str:
    """Drop trailing zeros only after a decimal point (so 50 stays 50)."""
    return s.rstrip("0").rstrip(".") if "." in s else s


def pct(r: float, decimals: int = 1) -> str:
    return f"{_trim(f'{r * 100:.{decimals}f}')}%"


def times(x: float) -> str:
    """Spoken multiple, e.g. 2.15 -> '2.1 times'; small ones keep two decimals (1.34, not 1.3) so a 1.338x result
    can't be mistaken for simple interest's 1.3x."""
    return f"{_trim(f'{x:.2f}' if x < 2 else f'{x:.1f}')} times"


def years_str(y: float) -> str:
    return f"{_trim(f'{y:.1f}')}"


# ---------- calculators ----------
def growth_value(principal, rate, years_elapsed, monthly=0.0, n=None):
    """Future value. A lump sum compounds once a year, so it matches FV = PV(1 + r)^n exactly; with monthly
    contributions it compounds monthly, with the contributions at the end of each month."""
    n = n or (12 if monthly else 1)
    t = max(years_elapsed, 0.0)
    if rate == 0:
        return principal + monthly * 12 * t
    i = rate / n
    fv_p = principal * (1 + i) ** (n * t)
    per_period = monthly * 12 / n
    fv_c = per_period * (((1 + i) ** (n * t) - 1) / i)
    return fv_p + fv_c


def simple_value(principal, rate, years, monthly=0.0):
    """Simple interest: interest only on what was put in, never on earlier interest (contributions at month ends)."""
    months = int(round(years * 12))
    return principal * (1 + rate * years) + sum(monthly * (1 + rate * (years - k / 12)) for k in range(1, months + 1))


def growth(principal, rate, years, monthly=0.0, n=None):
    final = growth_value(principal, rate, years, monthly, n)
    contributed = principal + monthly * 12 * years
    simple = simple_value(principal, rate, years, monthly)
    return {"final": final, "contributed": contributed, "earned": final - contributed,
            "multiple": final / contributed if contributed else float("nan"),
            "simple_final": simple, "compound_extra": final - simple}


def loan(principal, annual_rate, years):
    n = int(round(years * 12))
    i = annual_rate / 12
    pay = principal / n if i == 0 else principal * i / (1 - (1 + i) ** -n)
    total = pay * n
    return {"payment": pay, "total_paid": total, "interest": total - principal}


def rule72(rate):
    approx = 72 / (rate * 100)
    exact = math.log(2) / math.log(1 + rate)
    return {"approx": approx, "exact": exact}


def real_return(principal, nominal_rate, inflation_rate, years):
    """Annual compounding. Real rate by the exact Fisher relation, not the 'nominal minus inflation' shortcut."""
    nominal_final = principal * (1 + nominal_rate) ** years
    real_final = nominal_final / (1 + inflation_rate) ** years
    real_rate = (1 + nominal_rate) / (1 + inflation_rate) - 1
    return {"nominal_final": nominal_final, "real_final": real_final, "real_rate": real_rate,
            "buying_power_lost": nominal_final - real_final}


def present_value(amount, rate, years):
    """What a future amount is worth today, discounting once a year."""
    pv = amount / (1 + rate) ** years
    return {"present_value": pv, "discount_share": 1 - pv / amount}


def inflation(amount, rate, years):
    real = amount / (1 + rate) ** years
    return {"real_value": real, "lost": amount - real, "lost_pct": 1 - real / amount}


def ear(stated_rate, periods):
    """Effective annual rate from a stated (nominal) annual rate compounded `periods` times a year."""
    return {"ear": (1 + stated_rate / periods) ** periods - 1}


def npv(rate, cashflows):
    """cashflows[0] happens today (usually negative), cashflows[t] at the end of year t."""
    pvs = [cf / (1 + rate) ** t for t, cf in enumerate(cashflows)]
    return {"npv": sum(pvs), "pvs": pvs, "irr": irr(cashflows),
            "outlay": -cashflows[0], "pv_inflows": sum(pvs[1:])}


def irr(cashflows):
    """The rate that makes NPV zero (bisection); None when the cash flows never change sign."""
    f = lambda r: sum(cf / (1 + r) ** t for t, cf in enumerate(cashflows))
    lo, hi = -0.99, 10.0
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def bond_price(face, coupon_rate, ytm, years, freq=1):
    n, c, y = int(round(years * freq)), face * coupon_rate / freq, ytm / freq
    return sum(c / (1 + y) ** t for t in range(1, n + 1)) + face / (1 + y) ** n


def bond(face, coupon_rate, ytm, years, freq=1):
    """Price, current yield, Macaulay and modified duration, and the price after a 1-point rise in yield."""
    n, c, y = int(round(years * freq)), face * coupon_rate / freq, ytm / freq
    flows = [(t, c + (face if t == n else 0)) for t in range(1, n + 1)]
    price = sum(cf / (1 + y) ** t for t, cf in flows)
    mac = sum(t * cf / (1 + y) ** t for t, cf in flows) / price / freq
    up = bond_price(face, coupon_rate, ytm + 0.01, years, freq)
    status = "a premium" if price > face * 1.0005 else "a discount" if price < face * 0.9995 else "par"
    return {"price": price, "current_yield": face * coupon_rate / price, "mac_duration": mac,
            "mod_duration": mac / (1 + y), "price_up": up, "price_change": up / price - 1, "status": status}


def capm(rf, beta, market_return):
    return {"expected_return": rf + beta * (market_return - rf), "market_premium": market_return - rf,
            "risk_premium": beta * (market_return - rf)}


def portfolio_risk(r1, r2, sd1, sd2, corr, w1):
    w2 = 1 - w1
    var = (w1 * sd1) ** 2 + (w2 * sd2) ** 2 + 2 * w1 * w2 * corr * sd1 * sd2
    return w1 * r1 + w2 * r2, math.sqrt(max(var, 0.0))


def portfolio(r1, r2, sd1, sd2, corr, w1):
    """Two-asset portfolio: return, risk, and how much risk diversification removes vs the weighted average."""
    ret, sd = portfolio_risk(r1, r2, sd1, sd2, corr, w1)
    avg = w1 * sd1 + (1 - w1) * sd2
    return {"port_return": ret, "port_risk": sd, "avg_risk": avg, "risk_saved": avg - sd}


def wacc(equity_value, debt_value, cost_equity, cost_debt, tax_rate):
    total = equity_value + debt_value
    we, wd = equity_value / total, debt_value / total
    after_tax = cost_debt * (1 - tax_rate)
    return {"wacc": we * cost_equity + wd * after_tax, "equity_weight": we, "debt_weight": wd,
            "after_tax_debt": after_tax}


def ddm(dividend, required_return, growth_rate):
    """Gordon growth model. `dividend` is the one just paid (D0); value = D1 / (r - g).
    Also the value with growth one point lower and higher, to show how sensitive the model is."""
    gg = lambda g: dividend * (1 + g) / (required_return - g) if required_return > g else None
    return {"value": gg(growth_rate), "next_dividend": dividend * (1 + growth_rate),
            "value_low": gg(growth_rate - 0.01), "value_high": gg(growth_rate + 0.01)}


def option_profit(kind, position, strike, premium, price):
    payoff = max(price - strike, 0) if kind == "call" else max(strike - price, 0)
    return (payoff - premium) * (1 if position == "long" else -1)


def option(kind, position, strike, premium, price_at=None):
    """Profit at expiry for a long or short call or put (premium included)."""
    if kind == "call":
        breakeven = strike + premium
        long_loss, long_gain = premium, None   # None = unlimited
    else:
        breakeven = strike - premium
        long_loss, long_gain = premium, strike - premium
    max_loss, max_gain = (long_loss, long_gain) if position == "long" else (long_gain, long_loss)
    out = {"breakeven": breakeven, "max_loss": max_loss, "max_gain": max_gain}
    if price_at is not None:
        out["profit_at"] = option_profit(kind, position, strike, premium, price_at)
    return out


def money_cents(v: float) -> str:
    """Prices quoted to the cent, e.g. bond and share values: $926.40."""
    return f"{'-' if v < 0 else ''}{config.CURRENCY}{abs(v):,.2f}"


def num(x: float, decimals: int = 2) -> str:
    return _trim(f"{x:.{decimals}f}")


# ---------- placeholder values exposed to narration / on-screen text ----------
def spoken_values(kind: str, res: dict, params: dict) -> dict:
    v = {}
    # inputs, so the narration can never disagree with the chart
    if "principal" in params:
        v["principal"] = money(params["principal"], True)
    if "amount" in params:
        v["amount"] = money(params["amount"], True)
    if "monthly" in params:
        v["monthly"] = money(params["monthly"], True)
    if "rate" in params:
        v["rate"] = pct(params["rate"], 2)
    if "years" in params:
        v["years"] = years_str(params["years"])

    if "nominal_rate" in params:
        v["nominal_rate"] = pct(params["nominal_rate"], 2)
    if "inflation" in params:
        v["inflation"] = pct(params["inflation"], 2)

    if kind == "growth":
        v.update(final=money(res["final"], True), contributed=money(res["contributed"], True),
                 earned=money(res["earned"], True), simple_final=money(res["simple_final"], True),
                 compound_extra=money(res["compound_extra"], True))
        if res["contributed"]:
            v["multiple"] = times(res["multiple"])
    elif kind == "present_value":
        v.update(present_value=money(res["present_value"], True), discount_share=pct(res["discount_share"], 0))
    elif kind == "real_return":
        v.update(nominal_final=money(res["nominal_final"], True), real_final=money(res["real_final"], True),
                 real_rate=pct(res["real_rate"], 2), buying_power_lost=money(res["buying_power_lost"], True))
    elif kind == "compare_growth":
        finals = [it["final"] for it in res["items"]]
        for i, it in enumerate(res["items"], 1):
            v[f"final_{i}"] = money(it["final"], True)
            v[f"earned_{i}"] = money(it["earned"], True)
            if it["contributed"]:
                v[f"multiple_{i}"] = times(it["multiple"])
        v["gap"] = money(res["gap"], True)
        if min(finals) > 0:
            v["ratio"] = times(max(finals) / min(finals))
    elif kind == "loan":
        v.update(payment=money(res["payment"], True), total_paid=money(res["total_paid"], True),
                 interest=money(res["interest"], True))
        v["interest_share"] = pct(res["interest"] / res["total_paid"], 0)
    elif kind == "rule72":
        a = res["approx"]
        v.update(years_to_double=f"{a:.0f}" if abs(a - round(a)) < 0.05 else f"{a:.1f}",
                 exact_years=f"{res['exact']:.1f}")
    elif kind == "inflation":
        v.update(real_value=money(res["real_value"], True), lost_pct=pct(res["lost_pct"], 0))
    elif kind == "ear":
        v.update(stated_rate=pct(params["stated_rate"], 2), periods=f"{params['periods']:g}",
                 ear=pct(res["ear"], 2))
    elif kind == "npv":
        v.update(npv=money(res["npv"], True), outlay=money(res["outlay"], True),
                 pv_inflows=money(res["pv_inflows"], True))
        if res["irr"] is not None:
            v["irr"] = pct(res["irr"], 1)
    elif kind == "bond":
        v.update(face=money(params["face"], True), coupon_rate=pct(params["coupon_rate"], 2),
                 ytm=pct(params["ytm"], 2), price=money_cents(res["price"]),
                 current_yield=pct(res["current_yield"], 2), mac_duration=num(res["mac_duration"]),
                 mod_duration=num(res["mod_duration"]), price_up=money_cents(res["price_up"]),
                 price_change=pct(abs(res["price_change"]), 1), status=res["status"])
    elif kind == "capm":
        v.update(rf=pct(params["rf"], 2), beta=num(params["beta"]), market_return=pct(params["market_return"], 2),
                 expected_return=pct(res["expected_return"], 2), market_premium=pct(res["market_premium"], 2),
                 risk_premium=pct(res["risk_premium"], 2))
    elif kind == "portfolio":
        v.update(weight_1=pct(params["weight_1"], 0), weight_2=pct(1 - params["weight_1"], 0),
                 correlation=num(params["correlation"]), port_return=pct(res["port_return"], 2),
                 port_risk=pct(res["port_risk"], 1), avg_risk=pct(res["avg_risk"], 1),
                 risk_saved=pct(res["risk_saved"], 1))
    elif kind == "wacc":
        v.update(wacc=pct(res["wacc"], 2), equity_weight=pct(res["equity_weight"], 0),
                 debt_weight=pct(res["debt_weight"], 0), after_tax_debt=pct(res["after_tax_debt"], 2),
                 cost_equity=pct(params["cost_equity"], 2), cost_debt=pct(params["cost_debt"], 2),
                 tax_rate=pct(params["tax_rate"], 0))
    elif kind == "ddm":
        v.update(dividend=money_cents(params["dividend"]), required_return=pct(params["required_return"], 2),
                 growth_rate=pct(params["growth_rate"], 2), value=money_cents(res["value"]),
                 next_dividend=money_cents(res["next_dividend"]))
        for k in ("value_low", "value_high"):
            if res[k] is not None:
                v[k] = money_cents(res[k])
    elif kind == "option":
        v.update(strike=money(params["strike"], True), premium=money(params["premium"], True),
                 breakeven=money(res["breakeven"], True),
                 max_loss="unlimited" if res["max_loss"] is None else money(res["max_loss"], True),
                 max_gain="unlimited" if res["max_gain"] is None else money(res["max_gain"], True))
        if "profit_at" in res:
            v.update(price_at=money(params["price_at"], True), profit_at=money(res["profit_at"], True))
    return v
