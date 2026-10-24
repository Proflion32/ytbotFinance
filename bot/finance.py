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
    """Spoken multiple, e.g. 2.15 -> '2.2 times'."""
    return f"{_trim(f'{x:.1f}')} times"


def years_str(y: float) -> str:
    return f"{_trim(f'{y:.1f}')}"


# ---------- calculators ----------
def growth_value(principal, rate, years_elapsed, monthly=0.0, n=12):
    """Future value with monthly compounding plus end-of-month contributions."""
    t = max(years_elapsed, 0.0)
    if rate == 0:
        return principal + monthly * 12 * t
    i = rate / n
    fv_p = principal * (1 + i) ** (n * t)
    per_period = monthly * 12 / n
    fv_c = per_period * (((1 + i) ** (n * t) - 1) / i)
    return fv_p + fv_c


def growth(principal, rate, years, monthly=0.0, n=12):
    final = growth_value(principal, rate, years, monthly, n)
    contributed = principal + monthly * 12 * years
    return {"final": final, "contributed": contributed, "earned": final - contributed,
            "multiple": final / contributed if contributed else float("nan")}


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
                 earned=money(res["earned"], True))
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
    return v
