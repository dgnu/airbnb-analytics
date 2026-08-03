"""Builds report.html - a single self-contained interactive report for the
rental property - from the canonical tables in data/.

Reads data/bookings.csv, data/nights.csv, data/fees.csv, data/validation.json
(produced by etl.py). No network needed to build or view.

Metric definitions (strict - see README):
  Occupancy = occupied nights / available nights, future nights excluded.
  ADR       = accommodation revenue of occupied nights / occupied nights
              (occupied nights only; cancellations excluded).
  RevPAR    = accommodation revenue / ALL available nights (incl. vacancy).
  Profit    = accommodation revenue - commission - commission IVA
              - cleaning shortfall - quarterly fees - fixed costs - manual.
"""

from __future__ import annotations

import calendar
import json
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.offline

import costs

DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(DASHBOARD_DIR, "data")
OUT_PATH = os.path.join(DASHBOARD_DIR, "report.html")


def _property_label() -> str:
    """'Name, Location' for the report heading; location is optional."""
    loc = costs.PROPERTY_LOCATION.strip()
    return f"{costs.PROPERTY_NAME}, {loc}" if loc else costs.PROPERTY_NAME

# ---------------------------------------------------------------- palette ---
# Validated with the dataviz palette validator (light surface #fcfcfb).
C_BOOKING = "#2a78d6"   # blue
C_AIRBNB = "#e34948"    # red
PLATFORM_COLORS = {"Booking": C_BOOKING, "Airbnb": C_AIRBNB}
C_LINE = "#2a78d6"
C_MEDIAN = "#0d366b"
# ordinal blue ramp for business-year overlays (oldest -> newest = light -> dark)
BY_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
COST_COLORS = {  # fixed categorical order
    "Commission": "#2a78d6", "Commission IVA": "#86b6ef",
    "Cleaning shortfall": "#1baf7a", "Quarterly fee": "#eda100",
    "Fixed costs": "#4a3aa7", "Manual expenses": "#e34948",
}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, SURFACE, PAGE = "#e1e0d9", "#fcfcfb", "#f9f9f7"
GOOD, BAD = "#006300", "#d03b3b"

MONTH_ORDER = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2]  # business year Mar->Feb
MONTH_ABBR = {i: calendar.month_abbr[i] for i in range(1, 13)}


def eur(x, dec=0):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"€{x:,.{dec}f}"


def base_layout(title, height=420, **kw):
    lay = dict(
        title=dict(text=title, font=dict(size=15, color=INK), x=0.01, xanchor="left"),
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif',
                  size=12, color=INK2),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        height=height, margin=dict(l=55, r=20, t=50, b=40),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="#c3c2b7",
                   tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="#c3c2b7",
                   tickfont=dict(color=MUTED)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right",
                    font=dict(color=INK2)),
        hoverlabel=dict(font=dict(family="system-ui, sans-serif", size=12)),
    )
    lay.update(kw)
    return go.Layout(lay)


def fig_html(fig):
    return plotly.offline.plot(fig, include_plotlyjs=False, output_type="div",
                               config={"responsive": True, "displayModeBar": False})


def business_year(ts):
    """Business year starts in March (operations began 2024-03-17)."""
    y = ts.year - (1 if ts.month < 3 else 0)
    return y


def by_label(y):
    return f"{y}/{(y + 1) % 100:02d}"


# ================================================================ load data --
def load():
    bookings = pd.read_csv(os.path.join(DATA_DIR, "bookings.csv"),
                           parse_dates=["checkin", "checkout"])
    nights = pd.read_csv(os.path.join(DATA_DIR, "nights.csv"), parse_dates=["date"])
    fees = pd.read_csv(os.path.join(DATA_DIR, "fees.csv"), parse_dates=["month"])
    with open(os.path.join(DATA_DIR, "validation.json")) as fh:
        val = json.load(fh)
    today = pd.Timestamp(val["run_date"])
    return bookings, nights, fees, val, today


# ============================================================ monthly frame --
def monthly_frame(bookings, nights, fees, today):
    """One row per calendar month with every metric. Historical months only
    (available nights counted up to yesterday); cancellation revenue is
    attributed to its Entrada month and excluded from ADR."""
    hist = nights[~nights["is_future"]].copy()
    hist["month"] = hist["date"].dt.to_period("M").dt.to_timestamp()

    g = hist.groupby("month")
    m = pd.DataFrame({
        "available": g.size(),
        "occupied": g["occupied"].sum(),
        "acc_rev_nights": g["nightly_accommodation_revenue"].sum(),
        "gross_rev_nights": g["nightly_gross_revenue"].sum(),
    })

    clx = bookings[bookings["is_cancellation"]].copy()
    clx["month"] = clx["checkin"].dt.to_period("M").dt.to_timestamp()
    m["clx_acc"] = clx.groupby("month")["accommodation_revenue"].sum()
    m["clx_gross"] = clx.groupby("month")["gross_revenue"].sum()
    m[["clx_acc", "clx_gross"]] = m[["clx_acc", "clx_gross"]].fillna(0)

    m["acc_revenue"] = m["acc_rev_nights"] + m["clx_acc"]      # incl. cancellations
    m["gross_revenue"] = m["gross_rev_nights"] + m["clx_gross"]
    m["occupancy"] = m["occupied"] / m["available"]
    m["adr"] = (m["acc_rev_nights"] / m["occupied"]).where(m["occupied"] > 0)
    m["revpar"] = m["acc_revenue"] / m["available"]

    # costs -------------------------------------------------------------
    stays = bookings[~bookings["is_cancellation"]].copy()
    stays["co_month"] = stays["checkout"].dt.to_period("M").dt.to_timestamp()
    per_stay = stays[stays["checkout"] < today].groupby("co_month")
    # shortfall = paid (fee + 21% IVA) - collected (fee) = the IVA, 10.50/stay
    m["cleaning_shortfall"] = per_stay["cleaning_iva"].sum()
    m["cleaning_collected"] = per_stay["cleaning_fee"].sum()
    m[["cleaning_shortfall", "cleaning_collected"]] = \
        m[["cleaning_shortfall", "cleaning_collected"]].fillna(0)

    m["commission"] = m["acc_revenue"] * 0.20
    m["commission_iva"] = m["commission"] * 0.21

    fee_m = fees.set_index("month")
    m["quarterly_fee"] = (fee_m["amount"] + fee_m["iva"]).groupby(level=0).sum()
    m["quarterly_fee"] = m["quarterly_fee"].fillna(0)

    m["fixed"] = costs.FIXED_PER_MONTH * m["available"] / [
        calendar.monthrange(ts.year, ts.month)[1] for ts in m.index]

    manual = pd.Series(0.0, index=m.index)
    for d, amount, _cat, _desc in costs.MANUAL_EXPENSES:
        key = pd.Timestamp(d.year, d.month, 1)
        if key in manual.index:
            manual[key] += amount
    m["manual"] = manual

    m["profit"] = (m["acc_revenue"] - m["commission"] - m["commission_iva"]
                   - m["cleaning_shortfall"] - m["quarterly_fee"] - m["fixed"] - m["manual"])
    m["by"] = [business_year(ts) for ts in m.index]
    return m.reset_index()


# ============================================================ window KPIs ---
def window_metrics(bookings, nights, fees, start, end, today):
    """All KPI metrics over [start, end) - end clamped to today."""
    end = min(end, today)
    start = max(start, nights["date"].min())
    n = nights[(nights["date"] >= start) & (nights["date"] < end) & ~nights["is_future"]]
    if len(n) == 0:
        return None
    occ = n[n["occupied"]]
    bkg = bookings[(bookings["checkin"] >= start) & (bookings["checkin"] < end)]
    stays = bkg[~bkg["is_cancellation"]]
    clx = bkg[bkg["is_cancellation"]]

    acc_rev = occ["nightly_accommodation_revenue"].sum() + clx["accommodation_revenue"].sum()
    gross = occ["nightly_gross_revenue"].sum() + clx["gross_revenue"].sum()
    checkouts = bookings[(~bookings["is_cancellation"])
                         & (bookings["checkout"] >= start) & (bookings["checkout"] < end)]
    fee_win = fees[(fees["month"] >= start) & (fees["month"] < end)]
    n_days = len(n)
    fixed = costs.FIXED_PER_MONTH * 12 / 365 * n_days
    manual = sum(a for d, a, _c, _x in costs.MANUAL_EXPENSES
                 if start <= pd.Timestamp(d) < end)
    commission = acc_rev * 0.20
    profit = (acc_rev - commission - commission * 0.21
              - checkouts["cleaning_iva"].sum()
              - (fee_win["amount"] + fee_win["iva"]).sum() - fixed - manual)
    return {
        "revenue": acc_rev, "gross": gross, "profit": profit,
        "occupancy": occ.shape[0] / n_days,
        "adr": occ["nightly_accommodation_revenue"].sum() / len(occ) if len(occ) else np.nan,
        "revpar": acc_rev / n_days,
        "nights_sold": len(occ), "bookings": len(stays),
        "alos": stays["nights"].mean() if len(stays) else np.nan,
        "avg_pax": stays["pax"].mean() if len(stays) else np.nan,
    }


# ================================================================ sections ---
def kpi_header(bookings, nights, fees, today):
    t12_now = window_metrics(bookings, nights, fees, today - timedelta(days=365), today, today)
    t12_prev = window_metrics(bookings, nights, fees,
                              today - timedelta(days=730), today - timedelta(days=365), today)
    cur_by = business_year(today)
    by_start = pd.Timestamp(cur_by, 3, 1)
    elapsed = today - by_start
    bytd_now = window_metrics(bookings, nights, fees, by_start, today, today)
    bytd_prev = window_metrics(bookings, nights, fees,
                               by_start - pd.DateOffset(years=1),
                               by_start - pd.DateOffset(years=1) + elapsed, today)

    defs = [
        ("Accommodation revenue", "revenue", lambda v: eur(v)),
        ("Owner profit", "profit", lambda v: eur(v)),
        ("Occupancy", "occupancy", lambda v: f"{v:.0%}"),
        ("ADR", "adr", lambda v: eur(v)),
        ("RevPAR", "revpar", lambda v: eur(v)),
        ("Nights sold", "nights_sold", lambda v: f"{v:,.0f}"),
        ("Bookings", "bookings", lambda v: f"{v:,.0f}"),
        ("Avg length of stay", "alos", lambda v: f"{v:.1f} n"),
        ("Avg guests", "avg_pax", lambda v: f"{v:.1f}"),
    ]

    def tiles(now, prev, label, sublabel):
        cells = []
        for name, key, fmt in defs:
            v = now[key] if now else np.nan
            delta = ""
            if now and prev and prev.get(key) and not np.isnan(prev[key]) and prev[key] != 0:
                pct = (now[key] - prev[key]) / abs(prev[key])
                cls = "up" if pct >= 0 else "down"
                delta = f'<span class="delta {cls}">{pct:+.0%} vs prior</span>'
            cells.append(f'<div class="tile"><div class="tile-name">{name}</div>'
                         f'<div class="tile-value">{fmt(v)}</div>{delta}</div>')
        return (f'<div class="kpi-group"><h3>{label}</h3>'
                f'<p class="kpi-sub">{sublabel}</p>'
                f'<div class="tiles">{"".join(cells)}</div></div>')

    html = tiles(t12_now, t12_prev, "Trailing 12 months",
                 f"{(today - timedelta(days=365)).date()} → {(today - timedelta(days=1)).date()}, "
                 "vs the 12 months before")
    html += tiles(bytd_now, bytd_prev, f"Business year to date ({by_label(cur_by)})",
                  f"business year runs Mar→Feb; {by_start.date()} → "
                  f"{(today - timedelta(days=1)).date()}, vs same span of {by_label(cur_by - 1)}")
    return html


def monthly_series_figs(m):
    """Chronological small-multiples + YoY overlay per metric."""
    metrics = [
        ("acc_revenue", "Accommodation revenue / month", "€%{y:,.0f}", None),
        ("profit", "Owner profit / month", "€%{y:,.0f}", None),
        ("occupancy", "Occupancy / month", "%{y:.0%}", ".0%"),
        ("adr", "ADR / month (occupied nights only)", "€%{y:,.0f}", None),
        ("revpar", "RevPAR / month", "€%{y:,.0f}", None),
    ]
    html = ""
    years = sorted(m["by"].unique())
    ramp = BY_RAMP[-len(years):] if len(years) <= len(BY_RAMP) else BY_RAMP * 3
    for key, title, hov, tickfmt in metrics:
        fig = go.Figure(layout=base_layout(title, height=300))
        for i, y in enumerate(years):
            sub = m[m["by"] == y].copy()
            sub["mo_idx"] = sub["month"].dt.month.map(lambda mm: MONTH_ORDER.index(mm))
            sub = sub.sort_values("mo_idx")
            fig.add_trace(go.Scatter(
                x=sub["mo_idx"], y=sub[key], mode="lines+markers",
                name=by_label(y), line=dict(color=ramp[i], width=2),
                marker=dict(size=7),
                customdata=sub["month"].dt.strftime("%b %Y"),
                hovertemplate=f"%{{customdata}}: {hov}<extra>{by_label(y)}</extra>"))
        fig.update_xaxes(tickvals=list(range(12)),
                         ticktext=[MONTH_ABBR[mm] for mm in MONTH_ORDER])
        if tickfmt:
            fig.update_yaxes(tickformat=tickfmt, rangemode="tozero")
        else:
            fig.update_yaxes(tickprefix="€", rangemode="tozero")
        html += f'<div class="chart half">{fig_html(fig)}</div>'
    return html


def price_analysis_figs(bookings, nights, today):
    hist_occ = nights[nights["occupied"] & ~nights["is_future"]].copy()
    html = ""

    # --- nightly realized price scatter + 14-day rolling median -----------
    fig = go.Figure(layout=base_layout(
        "Realized nightly price (accommodation-only, per occupied night)", height=460))
    # seasonal windows shading (only informative bands, drawn first)
    d0, d1 = nights["date"].min(), nights["date"].max()
    easter = {2024: date(2024, 3, 31), 2025: date(2025, 4, 20), 2026: date(2026, 4, 5)}
    for y in range(d0.year, d1.year + 1):
        bands = [(date(y, 12, 20), date(y + 1, 1, 6), "Christmas/NYE"),
                 (date(y, 7, 1), date(y, 8, 31), "Summer peak")]
        if y in easter:
            e = easter[y]
            bands.append((e - timedelta(days=7), e + timedelta(days=1), "Semana Santa"))
        for b0, b1, name in bands:
            if pd.Timestamp(b1) < d0 or pd.Timestamp(b0) > d1:
                continue
            fig.add_vrect(x0=b0, x1=b1, fillcolor="#eda100", opacity=0.07, line_width=0)
            fig.add_annotation(x=pd.Timestamp(b0) + (pd.Timestamp(b1) - pd.Timestamp(b0)) / 2,
                               y=1.0, yref="paper", text=name, showarrow=False,
                               font=dict(size=9, color=MUTED), yanchor="bottom")
    for plat, col in PLATFORM_COLORS.items():
        sub = hist_occ[hist_occ["platform"] == plat]
        fig.add_trace(go.Scatter(
            x=sub["date"], y=sub["nightly_accommodation_revenue"], mode="markers",
            name=plat, marker=dict(size=5, color=col, opacity=0.55),
            customdata=sub["guest_name"],
            hovertemplate="%{x|%d %b %Y}: €%{y:,.0f}/night<br>%{customdata}<extra>" + plat + "</extra>"))
    other = hist_occ[~hist_occ["platform"].isin(PLATFORM_COLORS)]
    if len(other):
        fig.add_trace(go.Scatter(x=other["date"], y=other["nightly_accommodation_revenue"],
                                 mode="markers", name="Other", marker=dict(size=5, color=MUTED)))
    daily = hist_occ.set_index("date")["nightly_accommodation_revenue"] \
        .reindex(pd.date_range(d0, min(d1, today - timedelta(days=1))))
    roll = daily.rolling(15, center=True, min_periods=4).median()
    fig.add_trace(go.Scatter(x=roll.index, y=roll, mode="lines", name="14-day rolling median",
                             line=dict(color=C_MEDIAN, width=2.5),
                             hovertemplate="%{x|%d %b %Y}: €%{y:,.0f} median<extra></extra>"))
    fig.update_yaxes(tickprefix="€", rangemode="tozero")
    html += f'<div class="chart">{fig_html(fig)}</div>'

    # --- weekly and monthly ADR bars --------------------------------------
    for freq, title, h in [("W-MON", "Weekly ADR", 300), ("MS", "Monthly ADR", 300)]:
        g = hist_occ.set_index("date")["nightly_accommodation_revenue"].resample(freq)
        adr = g.mean()
        cnt = g.count()
        fig = go.Figure(layout=base_layout(f"{title} (accommodation-only, occupied nights)", height=h))
        fig.add_trace(go.Bar(x=adr.index, y=adr.values, marker=dict(color=C_LINE),
                             customdata=cnt.values,
                             hovertemplate="%{x|%d %b %Y}: €%{y:,.0f} ADR over "
                                           "%{customdata} nights<extra></extra>"))
        fig.update_yaxes(tickprefix="€")
        fig.update_traces(marker_line_width=0)
        html += f'<div class="chart half">{fig_html(fig)}</div>'

    # --- seasonality: month-of-year & day-of-week -------------------------
    hist = nights[~nights["is_future"]]
    for grouper, labels, name in [
        (lambda d: d.dt.month, [MONTH_ABBR[mm] for mm in MONTH_ORDER], "month of year"),
        (lambda d: d.dt.dayofweek, list(calendar.day_abbr), "day of week"),
    ]:
        keys = MONTH_ORDER if name == "month of year" else list(range(7))
        occ_g = hist.groupby(grouper(hist["date"]))
        adr = (occ_g["nightly_accommodation_revenue"].sum()
               / occ_g["occupied"].sum()).reindex(keys)
        occup = (occ_g["occupied"].sum() / occ_g.size()).reindex(keys)
        f1 = go.Figure(layout=base_layout(f"ADR by {name} (all years pooled)", height=280))
        f1.add_trace(go.Bar(x=labels, y=adr.values, marker=dict(color=C_LINE),
                            hovertemplate="%{x}: €%{y:,.0f} ADR<extra></extra>"))
        f1.update_yaxes(tickprefix="€")
        f2 = go.Figure(layout=base_layout(f"Occupancy by {name} (all years pooled)", height=280))
        f2.add_trace(go.Bar(x=labels, y=occup.values, marker=dict(color="#1baf7a"),
                            hovertemplate="%{x}: %{y:.0%} occupied<extra></extra>"))
        f2.update_yaxes(tickformat=".0%", range=[0, 1])
        html += f'<div class="chart half">{fig_html(f1)}</div>'
        html += f'<div class="chart half">{fig_html(f2)}</div>'
    return html


def calendar_heatmap(nights, today):
    n = nights.copy()
    n["year"] = n["date"].dt.year
    n["doy"] = n["date"].dt.dayofyear
    # 0 vacant(past) / 1 occupied(past) / 2 booked(future) / 3 vacant(future)
    n["state"] = np.select(
        [(~n["is_future"]) & n["occupied"], n["is_future"] & n["occupied"], n["is_future"]],
        [1, 2, 3], default=0)
    years = sorted(n["year"].unique())
    z = np.full((len(years), 366), np.nan)
    text = np.full((len(years), 366), "", dtype=object)
    state_names = ["vacant", "occupied", "booked (future)", "open (future)"]
    for r in n.itertuples():
        i, j = years.index(r.year), r.doy - 1
        z[i, j] = r.state
        guest = f"<br>{r.guest_name}" if isinstance(r.guest_name, str) and r.occupied else ""
        text[i, j] = f"{r.date:%a %d %b %Y}: {state_names[int(r.state)]}{guest}"
    colorscale = [  # discrete: vacant gray, occupied dark blue, future-booked light blue, open near-white
        [0.0, "#e1e0d9"], [0.25, "#e1e0d9"], [0.25, "#1c5cab"], [0.5, "#1c5cab"],
        [0.5, "#86b6ef"], [0.75, "#86b6ef"], [0.75, "#f4f3ef"], [1.0, "#f4f3ef"]]
    fig = go.Figure(layout=base_layout(
        "Occupancy calendar — every night, occupied vs vacant", height=90 + 52 * len(years)))
    fig.add_trace(go.Heatmap(
        z=z, y=[str(y) for y in years], zmin=-0.5, zmax=3.5,
        colorscale=colorscale, showscale=False, xgap=0, ygap=3,
        text=text, hovertemplate="%{text}<extra></extra>"))
    month_starts = [date(2025, mm, 1).timetuple().tm_yday for mm in range(1, 13)]
    fig.update_xaxes(tickvals=month_starts, ticktext=list(calendar.month_abbr)[1:],
                     showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    legend = ('<div class="hm-legend">'
              '<span><i style="background:#1c5cab"></i>occupied</span>'
              '<span><i style="background:#e1e0d9"></i>vacant</span>'
              '<span><i style="background:#86b6ef"></i>booked (future)</span>'
              '<span><i style="background:#f4f3ef;border:1px solid #e1e0d9"></i>open (future)</span>'
              '</div>')
    return f'<div class="chart">{fig_html(fig)}{legend}</div>'


def gap_analysis(nights):
    """Vacant runs bounded by occupied nights on both sides."""
    occ = nights.sort_values("date")["occupied"].to_numpy()
    runs, i = [], 0
    while i < len(occ):
        if not occ[i]:
            j = i
            while j < len(occ) and not occ[j]:
                j += 1
            if i > 0 and j < len(occ):  # bounded on both sides
                runs.append(j - i)
            i = j
        else:
            i += 1
    runs = pd.Series(runs, dtype=int)
    dist = runs.value_counts().sort_index()
    fig = go.Figure(layout=base_layout(
        f"Vacant gaps between bookings — {len(runs)} gaps, {runs.sum()} nights total",
        height=320))
    fig.add_trace(go.Bar(x=dist.index, y=dist.values, marker=dict(color="#eda100"),
                         hovertemplate="%{y} gaps of %{x} night(s)<extra></extra>"))
    fig.update_xaxes(title_text="gap length (nights)", dtick=1)
    fig.update_yaxes(title_text="number of gaps", dtick=5)
    short = int(runs[runs <= 3].sum())
    note = (f'<p class="note">{(runs <= 3).sum()} of {len(runs)} gaps are 1–3 nights '
            f'({short} nights lost to short "orphan" gaps). Short gaps are usually a '
            f'min-stay / gap-pricing problem rather than a demand problem — actionable '
            f'via platform gap-night discounts or min-stay rules.</p>')
    return f'<div class="chart">{fig_html(fig)}</div>{note}'


def cost_profit_section(m, bookings, nights, fees, today):
    html = ""
    # --- stacked monthly costs -------------------------------------------
    fig = go.Figure(layout=base_layout("Monthly operating costs (stacked)", height=380,
                                       barmode="stack"))
    series = [("Commission", "commission"), ("Commission IVA", "commission_iva"),
              ("Cleaning shortfall", "cleaning_shortfall"), ("Quarterly fee", "quarterly_fee"),
              ("Fixed costs", "fixed"), ("Manual expenses", "manual")]
    for name, key in series:
        fig.add_trace(go.Bar(x=m["month"], y=m[key], name=name,
                             marker=dict(color=COST_COLORS[name], line_width=0),
                             hovertemplate="%{x|%b %Y}: €%{y:,.0f}<extra>" + name + "</extra>"))
    fig.update_yaxes(tickprefix="€")
    html += f'<div class="chart">{fig_html(fig)}</div>'

    # --- waterfall, trailing 12 months -------------------------------------
    start = today - timedelta(days=365)
    n = nights[(nights["date"] >= start) & (nights["date"] < today) & ~nights["is_future"]]
    occ = n[n["occupied"]]
    bkg = bookings[(bookings["checkin"] >= start) & (bookings["checkin"] < today)]
    clx = bkg[bkg["is_cancellation"]]
    gross = occ["nightly_gross_revenue"].sum() + clx["gross_revenue"].sum()
    acc = occ["nightly_accommodation_revenue"].sum() + clx["accommodation_revenue"].sum()
    cleaning_collected = gross - acc
    commission = acc * 0.20
    comm_iva = commission * 0.21
    checkouts = bookings[(~bookings["is_cancellation"])
                         & (bookings["checkout"] >= start) & (bookings["checkout"] < today)]
    cleaning_paid = (checkouts["cleaning_fee"] + checkouts["cleaning_iva"]).sum()
    fee_win = fees[(fees["month"] >= start) & (fees["month"] < today)]
    q_fees = (fee_win["amount"] + fee_win["iva"]).sum()
    fixed = costs.FIXED_PER_MONTH * 12 / 365 * len(n)
    manual = sum(a for d, a, _c, _x in costs.MANUAL_EXPENSES if start <= pd.Timestamp(d) < today)
    profit = gross - commission - comm_iva - cleaning_paid - q_fees - fixed - manual

    fig = go.Figure(layout=base_layout(
        "Where every euro goes — trailing 12 months, gross revenue → owner profit",
        height=420))
    fig.add_trace(go.Waterfall(
        x=["Gross revenue<br>(incl. cleaning fees)", "Commission (20%)", "IVA on commission",
           "Cleaning paid<br>(incl. IVA)", "Quarterly fees", "Fixed costs<br>(wifi/insurance/comunidad)",
           "Manual expenses", "Owner profit"],
        y=[gross, -commission, -comm_iva, -cleaning_paid, -q_fees, -fixed, -manual, profit],
        measure=["absolute", "relative", "relative", "relative", "relative",
                 "relative", "relative", "total"],
        text=[eur(v) for v in [gross, -commission, -comm_iva, -cleaning_paid,
                               -q_fees, -fixed, -manual, profit]],
        textposition="outside",
        connector=dict(line=dict(color=GRID)),
        increasing=dict(marker=dict(color=C_LINE)),
        decreasing=dict(marker=dict(color="#e34948")),
        totals=dict(marker=dict(color="#008300")),
        hovertemplate="%{x}: €%{y:,.0f}<extra></extra>"))
    fig.update_yaxes(tickprefix="€")
    note = (f'<p class="note">Cleaning is a pass-through that runs slightly negative: '
            f'€50 collected per stay, €60.50 paid (fee + 21% IVA) — a €10.50/stay shortfall '
            f'(€{cleaning_collected:,.0f} collected vs €{cleaning_paid:,.0f} paid in this window).</p>')
    html += f'<div class="chart">{fig_html(fig)}</div>{note}'

    # --- annual P&L table per business year ---------------------------------
    rows = []
    for y in sorted(m["by"].unique()):
        s = m[m["by"] == y]
        rows.append({
            "Business year": by_label(y),
            "Gross revenue": s["gross_revenue"].sum(),
            "Cleaning collected": s["cleaning_collected"].sum(),
            "Accommodation revenue": s["acc_revenue"].sum(),
            "Commission": -s["commission"].sum(),
            "Commission IVA": -s["commission_iva"].sum(),
            "Cleaning shortfall": -s["cleaning_shortfall"].sum(),
            "Quarterly fees": -s["quarterly_fee"].sum(),
            "Fixed costs": -s["fixed"].sum(),
            "Manual expenses": -s["manual"].sum(),
            "Owner profit": s["profit"].sum(),
            "Nights sold": int(s["occupied"].sum()),
            "Occupancy": s["occupied"].sum() / s["available"].sum(),
            "ADR": s["acc_rev_nights"].sum() / s["occupied"].sum(),
            "RevPAR": s["acc_revenue"].sum() / s["available"].sum(),
        })
    tbl = "<table class='pnl'><tr><th></th>"
    tbl += "".join(f"<th>{r['Business year']}</th>" for r in rows) + "</tr>"
    for name in ["Gross revenue", "Cleaning collected", "Accommodation revenue",
                 "Commission", "Commission IVA", "Cleaning shortfall", "Quarterly fees",
                 "Fixed costs", "Manual expenses", "Owner profit", "Nights sold",
                 "Occupancy", "ADR", "RevPAR"]:
        cells = ""
        for r in rows:
            v = r[name]
            if name == "Occupancy":
                cells += f"<td>{v:.0%}</td>"
            elif name == "Nights sold":
                cells += f"<td>{v:,}</td>"
            else:
                cells += f"<td>{eur(v)}</td>"
        cls = " class='total'" if name == "Owner profit" else ""
        tbl += f"<tr{cls}><td>{name}</td>{cells}</tr>"
    tbl += "</table>"
    note2 = ('<p class="note">Business years run March→February (operations started '
             '2024-03-17, so 2024/25 misses the first half of March; the current year is '
             'partial). Renovation capex is excluded from this operating P&amp;L'
             + (f' — set against it, total profit to date would be measured against '
                f'€{costs.RENOVATION_CAPEX:,.0f} invested.' if costs.RENOVATION_CAPEX else '.')
             + '</p>')
    html += f'<div class="tablewrap">{tbl}</div>{note2}'
    return html


def behaviour_section(bookings, nights, m):
    html = ""
    hist_occ = nights[nights["occupied"] & ~nights["is_future"]].copy()
    hist_occ["month"] = hist_occ["date"].dt.to_period("M").dt.to_timestamp()
    stays = bookings[~bookings["is_cancellation"]]

    # --- platform mix over time (share of nights / of revenue) -------------
    for value, title in [(None, "Platform share of nights per month"),
                         ("nightly_accommodation_revenue", "Platform share of revenue per month")]:
        if value:
            piv = hist_occ.pivot_table(index="month", columns="platform",
                                       values=value, aggfunc="sum").fillna(0)
        else:
            piv = hist_occ.pivot_table(index="month", columns="platform",
                                       values="date", aggfunc="count").fillna(0)
        share = piv.div(piv.sum(axis=1), axis=0)
        fig = go.Figure(layout=base_layout(title, height=300, barmode="stack"))
        for plat in share.columns:
            fig.add_trace(go.Bar(x=share.index, y=share[plat], name=plat,
                                 marker=dict(color=PLATFORM_COLORS.get(plat, MUTED), line_width=0),
                                 hovertemplate="%{x|%b %Y}: %{y:.0%}<extra>" + str(plat) + "</extra>"))
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        html += f'<div class="chart half">{fig_html(fig)}</div>'

    # --- ADR by platform per business year ---------------------------------
    hist_occ["by"] = [business_year(ts) for ts in hist_occ["date"]]
    g = hist_occ.groupby(["by", "platform"])["nightly_accommodation_revenue"].agg(["sum", "count"])
    g["adr"] = g["sum"] / g["count"]
    fig = go.Figure(layout=base_layout("ADR by platform and business year", height=320,
                                       barmode="group"))
    for plat in sorted(hist_occ["platform"].dropna().unique()):
        sub = g.xs(plat, level="platform")
        fig.add_trace(go.Bar(x=[by_label(y) for y in sub.index], y=sub["adr"], name=plat,
                             marker=dict(color=PLATFORM_COLORS.get(plat, MUTED)),
                             customdata=sub["count"],
                             hovertemplate="%{x}: €%{y:,.0f} ADR over %{customdata} "
                                           "nights<extra>" + str(plat) + "</extra>"))
    fig.update_yaxes(tickprefix="€")
    html += f'<div class="chart half">{fig_html(fig)}</div>'

    # --- length of stay ------------------------------------------------------
    los = stays.groupby("nights").agg(n=("booking_id", "count"))
    # ADR per LOS bucket: total accommodation revenue / total nights in bucket
    los["adr"] = (stays.groupby("nights")["accommodation_revenue"].sum()
                  / stays.groupby("nights")["nights"].sum())
    f1 = go.Figure(layout=base_layout("Length-of-stay distribution (bookings)", height=300))
    f1.add_trace(go.Bar(x=los.index, y=los["n"], marker=dict(color=C_LINE),
                        hovertemplate="%{y} bookings of %{x} nights<extra></extra>"))
    f1.update_xaxes(title_text="nights", dtick=2)
    f2 = go.Figure(layout=base_layout("ADR vs length of stay — do long stays discount?", height=300))
    f2.add_trace(go.Scatter(x=stays["nights"], y=stays["price_per_night"], mode="markers",
                            name="bookings",
                            marker=dict(size=8, color=[PLATFORM_COLORS.get(p, MUTED)
                                                       for p in stays["platform"]], opacity=0.6),
                            customdata=stays["guest_name"],
                            hovertemplate="%{x} nights @ €%{y:,.0f}/night<br>"
                                          "%{customdata}<extra></extra>"))
    f2.add_trace(go.Scatter(x=los.index, y=los["adr"], mode="lines+markers", name="ADR at this LOS",
                            line=dict(color=C_MEDIAN, width=2), marker=dict(size=6),
                            hovertemplate="%{x} nights: €%{y:,.0f} ADR<extra></extra>"))
    f2.update_xaxes(title_text="nights", dtick=1)
    f2.update_yaxes(tickprefix="€", rangemode="tozero")
    html += f'<div class="chart half">{fig_html(f1)}</div><div class="chart half">{fig_html(f2)}</div>'

    # --- pax -----------------------------------------------------------------
    pax = stays.dropna(subset=["pax"]).copy()
    pax["pax"] = pax["pax"].astype(int)
    g = pax.groupby("pax").agg(n=("booking_id", "count"),
                               acc=("accommodation_revenue", "sum"),
                               nts=("nights", "sum"))
    g["adr"] = g["acc"] / g["nts"]
    g["per_guest_night"] = g["adr"] / g.index
    f1 = go.Figure(layout=base_layout("Bookings by party size", height=300))
    f1.add_trace(go.Bar(x=g.index, y=g["n"], marker=dict(color=C_LINE),
                        hovertemplate="%{y} bookings with %{x} guests<extra></extra>"))
    f1.update_xaxes(title_text="guests", dtick=1)
    f2 = go.Figure(layout=base_layout("Rate by party size (per night / per guest-night)", height=300))
    f2.add_trace(go.Bar(x=g.index, y=g["adr"], name="ADR",
                        marker=dict(color=C_LINE),
                        hovertemplate="%{x} guests: €%{y:,.0f}/night<extra>ADR</extra>"))
    f2.add_trace(go.Bar(x=g.index, y=g["per_guest_night"], name="per guest-night",
                        marker=dict(color="#1baf7a"),
                        hovertemplate="%{x} guests: €%{y:,.0f}/guest/night<extra></extra>"))
    f2.update_layout(barmode="group")
    f2.update_xaxes(title_text="guests", dtick=1)
    f2.update_yaxes(tickprefix="€")
    html += f'<div class="chart half">{fig_html(f1)}</div><div class="chart half">{fig_html(f2)}</div>'
    return html


def forward_section(bookings, nights, m, today):
    fut = nights[nights["is_future"]]
    if len(fut) == 0 or fut["occupied"].sum() == 0:
        last = nights["date"].max().date()
        return (f'<p class="note">No future bookings on the books as of {today.date()} '
                f'(the reservation data currently ends {last}). This pane fills in '
                f'automatically once files with future check-ins are added.</p>')
    fm = fut.copy()
    fm["month"] = fm["date"].dt.to_period("M").dt.to_timestamp()
    rows = []
    for month, sub in fm.groupby("month"):
        days_in_month = calendar.monthrange(month.year, month.month)[1]
        booked = nights[(nights["date"].dt.to_period("M").dt.to_timestamp() == month)
                        & nights["occupied"]]
        occ_otb = len(booked) / days_in_month
        adr_otb = (booked["nightly_accommodation_revenue"].mean()
                   if len(booked) else np.nan)
        ly = m[m["month"] == month - pd.DateOffset(years=1)]
        rows.append({"month": month, "occ_otb": occ_otb, "adr_otb": adr_otb,
                     "occ_ly": ly["occupancy"].iloc[0] if len(ly) else np.nan,
                     "adr_ly": ly["adr"].iloc[0] if len(ly) else np.nan})
    p = pd.DataFrame(rows)
    f1 = go.Figure(layout=base_layout("Occupancy on the books vs same month last year (final)",
                                      height=320, barmode="group"))
    f1.add_trace(go.Bar(x=p["month"], y=p["occ_otb"], name="on the books",
                        marker=dict(color=C_LINE),
                        hovertemplate="%{x|%b %Y}: %{y:.0%} booked<extra></extra>"))
    f1.add_trace(go.Bar(x=p["month"], y=p["occ_ly"], name="last year final",
                        marker=dict(color="#86b6ef"),
                        hovertemplate="%{x|%b %Y}: %{y:.0%} final LY<extra></extra>"))
    f1.update_yaxes(tickformat=".0%", range=[0, 1])
    f2 = go.Figure(layout=base_layout("ADR on the books vs same month last year (final)",
                                      height=320, barmode="group"))
    f2.add_trace(go.Bar(x=p["month"], y=p["adr_otb"], name="on the books",
                        marker=dict(color=C_LINE),
                        hovertemplate="%{x|%b %Y}: €%{y:,.0f}<extra></extra>"))
    f2.add_trace(go.Bar(x=p["month"], y=p["adr_ly"], name="last year final",
                        marker=dict(color="#86b6ef"),
                        hovertemplate="%{x|%b %Y}: €%{y:,.0f} final LY<extra></extra>"))
    f2.update_yaxes(tickprefix="€")
    return (f'<div class="chart half">{fig_html(f1)}</div>'
            f'<div class="chart half">{fig_html(f2)}</div>')


def appendix(val):
    def table(rows, cols):
        if not rows:
            return "<p class='note'>none</p>"
        h = "<table class='pnl'><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"
        for r in rows:
            h += "<tr>" + "".join(f"<td>{r.get(c, '')}</td>" for c in cols) + "</tr>"
        return h + "</table>"

    files = [{"file": k, "bookings": v["bookings"], "fees": v["fees"]}
             for k, v in val["files_parsed"].items()]
    warn_html = ("<ul>" + "".join(f"<li>{w}</li>" for w in val["warnings"]) + "</ul>"
                 if val["warnings"] else "<p class='note'>no warnings — all checks passed</p>")
    return f"""
    <details><summary>Rows parsed per source file ({len(files)} files,
      {val['n_bookings']} bookings)</summary>
      <div class="tablewrap">{table(files, ['file', 'bookings', 'fees'])}</div></details>
    <details><summary>Cancellations found ({val['n_cancellations']})</summary>
      <div class="tablewrap">{table(val['cancellations'],
                                    ['booking_id', 'guest', 'revenue', 'source_file'])}</div></details>
    <details><summary>Cross-month stays ({len(val['cross_month_bookings'])})</summary>
      <div class="tablewrap">{table(val['cross_month_bookings'],
                                    ['booking_id', 'checkin', 'checkout', 'source_file'])}</div></details>
    <details><summary>Gestor invoice cross-check
      ({sum(1 for r in val['gestor_crosscheck'] if r['status'] == 'OK')}/{len(val['gestor_crosscheck'])} OK)</summary>
      <div class="tablewrap">{table(val['gestor_crosscheck'],
                                    ['invoice', 'source_file', 'invoice_importe',
                                     'bookings_commission', 'status'])}</div></details>
    <details><summary>Validation warnings ({len(val['warnings'])})</summary>{warn_html}</details>
    """


# ==================================================================== main ---
CSS = f"""
body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0;
       background: {PAGE}; color: {INK}; }}
.wrap {{ max-width: 1240px; margin: 0 auto; padding: 24px 20px 80px; }}
h1 {{ font-size: 26px; margin: 8px 0 2px; }}
h2 {{ font-size: 19px; margin: 44px 0 4px; border-top: 1px solid {GRID}; padding-top: 28px; }}
h3 {{ font-size: 15px; margin: 18px 0 2px; }}
.sub {{ color: {INK2}; margin: 0 0 18px; font-size: 14px; }}
.note {{ color: {INK2}; font-size: 13px; max-width: 860px; }}
.kpi-sub {{ color: {MUTED}; font-size: 12px; margin: 2px 0 10px; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px; }}
.tile {{ background: {SURFACE}; border: 1px solid rgba(11,11,11,0.10); border-radius: 8px;
        padding: 10px 12px; }}
.tile-name {{ font-size: 11px; color: {MUTED}; }}
.tile-value {{ font-size: 22px; font-weight: 650; margin: 2px 0; }}
.delta {{ font-size: 11px; font-variant-numeric: tabular-nums; }}
.delta.up {{ color: {GOOD}; }} .delta.down {{ color: {BAD}; }}
.charts {{ display: flex; flex-wrap: wrap; gap: 14px; }}
.chart {{ background: {SURFACE}; border: 1px solid rgba(11,11,11,0.10); border-radius: 8px;
         padding: 6px; flex: 1 1 100%; min-width: 0; }}
.chart.half {{ flex: 1 1 46%; min-width: 380px; }}
.tablewrap {{ overflow-x: auto; background: {SURFACE}; border: 1px solid rgba(11,11,11,0.10);
             border-radius: 8px; padding: 8px; margin-top: 10px; }}
table.pnl {{ border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums;
            width: 100%; }}
table.pnl th, table.pnl td {{ padding: 5px 12px; text-align: right; border-bottom: 1px solid {GRID}; }}
table.pnl td:first-child, table.pnl th:first-child {{ text-align: left; }}
table.pnl tr.total td {{ font-weight: 700; border-top: 2px solid {INK2}; }}
details {{ margin: 10px 0; }} summary {{ cursor: pointer; color: {INK2}; font-size: 14px; }}
.hm-legend {{ display: flex; gap: 18px; padding: 4px 12px 8px; font-size: 12px; color: {INK2}; }}
.hm-legend i {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px;
               margin-right: 5px; vertical-align: -1px; }}
"""


def build_report():
    bookings, nights, fees, val, today = load()
    m = monthly_frame(bookings, nights, fees, today)
    # KPI comparison windows stop at the last night in the data, not at
    # wall-clock today - otherwise a not-yet-added month reads as a slump
    asof = min(today, nights["date"].max() + pd.Timedelta(days=1))
    print(f"Building report (data {nights['date'].min().date()} → "
          f"{nights['date'].max().date()}, as of {asof.date()})")

    lag_note = ""
    if asof < today:
        lag_note = (f" Reservation data ends {nights['date'].max().date()}, so all "
                    f"windows (and their year-ago comparisons) are cut off there.")
    sections = []
    sections.append(("Headline", "kpi",
                     "Revenue figures are accommodation-only (cleaning excluded) unless "
                     "labelled gross. All historical metrics use nights up to yesterday only."
                     + lag_note,
                     kpi_header(bookings, nights, fees, asof)))
    sections.append((
        "Monthly performance, year over year", "monthly",
        "Each chart plots month-of-year (Mar→Feb business years) with one line per year, "
        "so seasonality and growth separate. Hover for exact values.",
        f'<div class="charts">{monthly_series_figs(m)}</div>'))
    sections.append((
        "Price analysis", "price",
        "Realized nightly prices (accommodation-only) at three resolutions. The rolling "
        "median tracks the trend without letting a few expensive holiday nights smear it; "
        "shaded bands mark known high-price windows.",
        f'<div class="charts">{price_analysis_figs(bookings, nights, today)}</div>'))
    sections.append((
        "Occupancy structure", "occupancy",
        "Not just the rate — where the vacant nights actually sit.",
        f'<div class="charts">{calendar_heatmap(nights, today)}</div>{gap_analysis(nights)}'))
    sections.append((
        "Costs & profit", "costs",
        "Profit = accommodation revenue − commission (20%) − IVA (21% of commission) − "
        "cleaning shortfall (€10.50/stay) − quarterly gestor fee − fixed costs − manual "
        "expenses. Fixed costs are set in costs.py.",
        f'<div class="charts">{cost_profit_section(m, bookings, nights, fees, asof)}</div>'))
    sections.append((
        "Booking behaviour", "behaviour",
        "Platform mix, length of stay and party size — who books, and at what rate.",
        f'<div class="charts">{behaviour_section(bookings, nights, m)}</div>'))
    sections.append((
        "On the books — future months", "forward",
        "Bookings already secured for future dates, compared with the same month last "
        "year's final numbers (pace).",
        f'<div class="charts">{forward_section(bookings, nights, m, today)}</div>'))
    sections.append((
        "Data quality appendix", "appendix", "", appendix(val)))

    body = ""
    for title, sid, sub, content in sections:
        subp = f'<p class="sub">{sub}</p>' if sub else ""
        body += f'<section id="{sid}"><h2>{title}</h2>{subp}{content}</section>'

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{costs.PROPERTY_NAME} — rental report</title>
<style>{CSS}</style>
<script>{plotly.offline.get_plotlyjs()}</script>
</head><body><div class="wrap">
<h1>{_property_label()} — rental report</h1>
<p class="sub">Generated {date.today()} from {len(val['files_parsed'])} reservation files ·
data {nights['date'].min().date()} → {nights['date'].max().date()} ·
{val['n_bookings']} bookings · private report</p>
{body}
</div></body></html>"""

    with open(OUT_PATH, "w") as fh:
        fh.write(html)
    print(f"  wrote {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1e6:.1f} MB)")


if __name__ == "__main__":
    build_report()
