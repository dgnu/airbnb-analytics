"""ETL for the rental analytics pipeline.

Parses every monthly reservation file in "Archived Files/Control Reservas/"
into two canonical tables saved under data/:

  bookings.csv - one row per booking
  nights.csv   - one row per calendar night (occupied and vacant)
  fees.csv     - the quarterly M.Trimestral filing fees

plus data/validation.json with everything the report's data-quality
appendix needs. Importable as a module; `python etl.py` runs it standalone.

Key rules (see README):
  * a sheet row is a booking iff `Entrada` is a date
  * the source filename is bookkeeping only - all time attribution comes
    from Entrada/Salida; a night belongs to the calendar date it is slept
  * a stay occupies dates [checkin, checkout) - checkout day is not a night
  * "CLX" in the guest name = cancellation with retained payout: revenue
    yes, nights no, excluded from every per-night price metric
"""

from __future__ import annotations

import glob
import json
import os
import re
import unicodedata
from datetime import date

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# Where the source documents live. The real books are private and stay out of
# this repo, so the root is resolved in order of specificity:
#   1. $RENTAL_DATA_ROOT    explicit override, wins over everything
#   2. the parent directory the real deployment: code sitting next to
#                           "Archived Files/"
#   3. bundled sample_data/ synthetic books, so a fresh clone runs as-is
# A candidate counts only if it really holds "Archived Files/Control Reservas".
RESERVAS_SUBDIR = os.path.join("Archived Files", "Control Reservas")
GESTOR_SUBDIR = os.path.join("Archived Files", "Facturas Gestor")


def _resolve_data_root() -> str:
    env = os.environ.get("RENTAL_DATA_ROOT")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    parent = os.path.dirname(PROJECT_DIR)
    if os.path.isdir(os.path.join(parent, RESERVAS_SUBDIR)):
        return parent
    return os.path.join(PROJECT_DIR, "sample_data")


DATA_ROOT = _resolve_data_root()
RESERVAS_DIR = os.path.join(DATA_ROOT, RESERVAS_SUBDIR)
GESTOR_DIR = os.path.join(DATA_ROOT, GESTOR_SUBDIR)
USING_SAMPLE_DATA = os.path.basename(DATA_ROOT) == "sample_data"

SHEET = "Hoja1"
EXPECTED_COLUMNS = [
    "Entrada", "Salida", "Nombre", "Pax", "Plataforma P2P", "Neto",
    "Limpieza", "Total sin limpieza ni P2P", "Comisión", "Liquidar",
    "Días", "Base", "IVA", "Base Limpieza", "IVA.1",
]

QUARTERLY_FEE = 20.0       # M.Trimestral: gestor's quarterly tax-filing fee
QUARTERLY_FEE_IVA = 4.20


class Warnings:
    """Collects validation warnings and prints them as they occur."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, msg: str) -> None:
        self.items.append(msg)
        print(f"  WARNING: {msg}")


def _slug(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-") or "guest"


def parse_reservation_file(path: str, warn: Warnings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one monthly file -> (booking rows, fee rows). Never raises for
    bad content: problems become warnings and the offending rows are skipped."""
    fname = os.path.basename(path)
    raw = pd.read_excel(path, sheet_name=SHEET)
    missing = [c for c in EXPECTED_COLUMNS if c not in raw.columns]
    if missing:
        warn.add(f"{fname}: missing expected columns {missing} - file skipped")
        return pd.DataFrame(), pd.DataFrame()

    entrada = pd.to_datetime(raw["Entrada"], errors="coerce")
    is_booking = entrada.notna()

    bookings = []
    for idx, row in raw[is_booking].iterrows():
        try:
            checkin = pd.Timestamp(row["Entrada"]).normalize()
            checkout = pd.Timestamp(row["Salida"]).normalize()
            name = str(row["Nombre"]).strip()
            is_clx = "CLX" in name.upper()
            nights = (checkout - checkin).days
            if nights < 0 or (nights == 0 and not is_clx):
                warn.add(f"{fname} row {idx + 2}: invalid date span "
                         f"{checkin.date()} -> {checkout.date()} - row skipped")
                continue
            dias = row["Días"]
            if pd.notna(dias) and int(dias) != nights:
                warn.add(f"{fname} row {idx + 2} ({name}): Días={int(dias)} but "
                         f"date span is {nights} nights - trusting the dates")
            accommodation = float(row["Total sin limpieza ni P2P"])
            bookings.append({
                "checkin": checkin,
                "checkout": checkout,
                "guest_name": name,
                "pax": float(row["Pax"]) if pd.notna(row["Pax"]) else np.nan,
                "platform": str(row["Plataforma P2P"]).strip(),
                "nights": nights,
                "gross_revenue": float(row["Neto"]),
                "cleaning_fee": float(row["Limpieza"]),
                "accommodation_revenue": accommodation,
                "commission": float(row["Comisión"]),
                "commission_iva": float(row["IVA"]),
                "cleaning_iva": float(row["IVA.1"]) if pd.notna(row["IVA.1"]) else 0.0,
                "owner_payout": float(row["Liquidar"]),
                "is_cancellation": is_clx,
                "booked_on": pd.NaT,  # future: booking-made date for pricing model
                "source_file": fname,
            })
        except (ValueError, TypeError, KeyError) as exc:
            warn.add(f"{fname} row {idx + 2}: could not parse ({exc}) - row skipped")

    # M.Trimestral rows: gestor's quarterly filing fee, not a booking
    fees = []
    nombre = raw["Nombre"].astype(str).str.strip()
    for idx, row in raw[~is_booking & (nombre == "M.Trimestral")].iterrows():
        yymm = os.path.splitext(fname)[0]
        year, month = 2000 + int(yymm[:2]), int(yymm[2:])
        fees.append({
            "source_file": fname,
            "period": f"{year}Q{(month - 1) // 3 + 1}",
            # the fee belongs to the quarter of the filing month; stamp it on
            # that quarter's last month for monthly attribution
            "month": pd.Timestamp(year, ((month - 1) // 3) * 3 + 3, 1),
            "amount": float(row["Comisión"]) if pd.notna(row["Comisión"]) else QUARTERLY_FEE,
            "iva": float(row["IVA"]) if pd.notna(row["IVA"]) else QUARTERLY_FEE_IVA,
        })

    return pd.DataFrame(bookings), pd.DataFrame(fees)


def build_bookings(warn: Warnings) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Glob the reservations folder and build the canonical bookings + fees
    tables. Returns (bookings, fees, per-file row counts)."""
    paths = sorted(glob.glob(os.path.join(RESERVAS_DIR, "*.xlsx")))
    paths = [p for p in paths if not os.path.basename(p).startswith("~$")]
    if not paths:
        raise SystemExit(f"No reservation files found in {RESERVAS_DIR}")

    all_bookings, all_fees, file_counts = [], [], {}
    for path in paths:
        fname = os.path.basename(path)
        try:
            b, f = parse_reservation_file(path, warn)
        except Exception as exc:  # a truly unreadable file must not kill the run
            warn.add(f"{fname}: failed to read ({exc}) - file skipped")
            continue
        file_counts[fname] = {"bookings": len(b), "fees": len(f)}
        if len(b):
            all_bookings.append(b)
        if len(f):
            all_fees.append(f)

    bookings = pd.concat(all_bookings, ignore_index=True)
    fees = (pd.concat(all_fees, ignore_index=True)
            if all_fees else pd.DataFrame(columns=["source_file", "period", "month", "amount", "iva"]))

    # dedupe: the same stay could plausibly appear in two adjacent monthly files
    dupes = bookings.duplicated(subset=["checkin", "checkout", "guest_name"], keep="first")
    for _, row in bookings[dupes].iterrows():
        warn.add(f"duplicate booking dropped: {row['guest_name']} "
                 f"{row['checkin'].date()} -> {row['checkout'].date()} (in {row['source_file']})")
    bookings = bookings[~dupes].reset_index(drop=True)

    bookings = bookings.sort_values(["checkin", "checkout", "guest_name"]).reset_index(drop=True)
    bookings["booking_id"] = [
        f"{r.checkin:%Y%m%d}-{_slug(r.guest_name)}" for r in bookings.itertuples()
    ]
    bookings["price_per_night"] = np.where(
        bookings["is_cancellation"] | (bookings["nights"] == 0),
        np.nan,
        bookings["accommodation_revenue"] / bookings["nights"].replace(0, np.nan),
    )

    cols = ["booking_id", "checkin", "checkout", "guest_name", "pax", "platform",
            "nights", "gross_revenue", "cleaning_fee", "accommodation_revenue",
            "commission", "commission_iva", "cleaning_iva", "owner_payout",
            "price_per_night", "is_cancellation", "booked_on", "source_file"]
    return bookings[cols], fees, file_counts


def build_nights(bookings: pd.DataFrame, today: date) -> pd.DataFrame:
    """Explode bookings to one row per calendar night, including vacant nights.
    Night N covers date N to N+1; a stay occupies [checkin, checkout)."""
    stays = bookings[~bookings["is_cancellation"] & (bookings["nights"] > 0)]
    parts = []
    for r in stays.itertuples():
        dates = pd.date_range(r.checkin, r.checkout - pd.Timedelta(days=1))
        parts.append(pd.DataFrame({
            "date": dates,
            "occupied": True,
            "booking_id": r.booking_id,
            "guest_name": r.guest_name,
            "platform": r.platform,
            "pax": r.pax,
            "nightly_accommodation_revenue": r.accommodation_revenue / r.nights,
            "nightly_gross_revenue": r.gross_revenue / r.nights,
        }))
    occupied = pd.concat(parts, ignore_index=True)

    full = pd.DataFrame({"date": pd.date_range(bookings["checkin"].min(),
                                               bookings["checkout"].max() - pd.Timedelta(days=1))})
    nights = full.merge(occupied, on="date", how="left")
    nights["occupied"] = nights["occupied"].notna() & nights["occupied"].astype(object).eq(True)
    nights["is_future"] = nights["date"] >= pd.Timestamp(today)
    return nights


def validate(bookings: pd.DataFrame, nights: pd.DataFrame, warn: Warnings) -> None:
    # overlapping bookings = double-booked nights = data-entry error
    dup_nights = nights[nights["occupied"]]["date"]
    overlap = dup_nights[dup_nights.duplicated()].unique()
    if len(overlap):
        for r in bookings.itertuples():
            if r.is_cancellation:
                continue
            span = pd.date_range(r.checkin, r.checkout - pd.Timedelta(days=1))
            if len(set(span) & set(pd.DatetimeIndex(overlap))):
                warn.add(f"OVERLAP: {r.booking_id} ({r.source_file}) shares nights "
                         f"with another booking - double-booked dates: "
                         f"{[str(d.date()) for d in pd.DatetimeIndex(overlap)[:5]]}")

    # commission = 20% of accommodation revenue, IVA = 21% of commission
    exp_comm = bookings["accommodation_revenue"] * 0.20
    bad = bookings[(bookings["commission"] - exp_comm).abs() > 0.01]
    for r in bad.itertuples():
        warn.add(f"{r.booking_id}: commission {r.commission:.2f} != 20% of "
                 f"accommodation ({r.accommodation_revenue * 0.2:.2f})")
    exp_iva = bookings["commission"] * 0.21
    bad = bookings[(bookings["commission_iva"] - exp_iva).abs() > 0.01]
    for r in bad.itertuples():
        warn.add(f"{r.booking_id}: commission IVA {r.commission_iva:.2f} != 21% "
                 f"of commission ({r.commission * 0.21:.2f})")

    # the nightly explosion must conserve money (cancellations carry no nights)
    stays = bookings[~bookings["is_cancellation"]]
    diff = abs(nights["nightly_accommodation_revenue"].sum() - stays["accommodation_revenue"].sum())
    if diff > 0.01:
        warn.add(f"nightly explosion does not conserve revenue (diff EUR {diff:.2f})")


def crosscheck_gestor_invoices(bookings: pd.DataFrame, fees: pd.DataFrame,
                               warn: Warnings) -> list[dict]:
    """Optional cross-check: per source file, sum of commissions (bookings +
    quarterly fee) should equal the gestor invoice's Importe. WARN-only."""
    results = []
    comm_by_file = bookings.groupby("source_file")["commission"].sum()
    fee_by_file = fees.groupby("source_file")["amount"].sum() if len(fees) else pd.Series(dtype=float)

    for path in sorted(glob.glob(os.path.join(GESTOR_DIR, "*.xls*"))):
        fname = os.path.basename(path)
        m = re.search(r"(\d{4})", fname)
        if not m or "limpiezas" in fname.lower():
            continue  # supplemental invoices are out of scope for this check
        source = f"{m.group(1)}.xlsx"
        expected = float(comm_by_file.get(source, 0) + fee_by_file.get(source, 0))
        try:
            sheet = pd.read_excel(path, header=None)
        except Exception as exc:
            warn.add(f"gestor invoice {fname}: unreadable ({exc})")
            continue
        importe = None
        mask = sheet.astype(str).apply(lambda c: c.str.contains("Facturas del mes", na=False))
        hits = list(zip(*np.where(mask)))
        if hits:
            row = sheet.iloc[hits[0][0]]
            numerics = [v for v in row if isinstance(v, (int, float)) and pd.notna(v)]
            if numerics:
                importe = float(numerics[-1])
        status = "no bookings" if expected == 0 else "OK"
        if importe is None:
            status = "invoice total not found"
            warn.add(f"gestor invoice {fname}: could not locate commission total")
        elif abs(importe - expected) > 0.05:
            status = "MISMATCH"
            warn.add(f"gestor invoice {fname}: Importe {importe:.2f} != commissions "
                     f"in {source} ({expected:.2f})")
        results.append({"invoice": fname, "source_file": source,
                        "invoice_importe": importe, "bookings_commission": round(expected, 2),
                        "status": status})
    return results


def run_etl(today: date | None = None) -> dict:
    today = today or date.today()
    warn = Warnings()
    print(f"ETL running (today = {today})")
    print(f"  source: {DATA_ROOT}" + ("  [SYNTHETIC SAMPLE DATA]" if USING_SAMPLE_DATA else ""))

    bookings, fees, file_counts = build_bookings(warn)
    nights = build_nights(bookings, today)
    validate(bookings, nights, warn)
    crosscheck = crosscheck_gestor_invoices(bookings, fees, warn)

    cross_month = bookings[
        (~bookings["is_cancellation"])
        & (bookings["checkin"].dt.to_period("M")
           != (bookings["checkout"] - pd.Timedelta(days=1)).dt.to_period("M"))
    ]

    os.makedirs(DATA_DIR, exist_ok=True)
    bookings.to_csv(os.path.join(DATA_DIR, "bookings.csv"), index=False)
    nights.to_csv(os.path.join(DATA_DIR, "nights.csv"), index=False)
    fees.to_csv(os.path.join(DATA_DIR, "fees.csv"), index=False)

    summary = {
        "run_date": str(today),
        "files_parsed": file_counts,
        "n_bookings": int(len(bookings)),
        "n_cancellations": int(bookings["is_cancellation"].sum()),
        "cancellations": [
            {"booking_id": r.booking_id, "guest": r.guest_name,
             "revenue": r.gross_revenue, "source_file": r.source_file}
            for r in bookings[bookings["is_cancellation"]].itertuples()
        ],
        "cross_month_bookings": [
            {"booking_id": r.booking_id, "checkin": str(r.checkin.date()),
             "checkout": str(r.checkout.date()), "source_file": r.source_file}
            for r in cross_month.itertuples()
        ],
        "gestor_crosscheck": crosscheck,
        "warnings": warn.items,
    }
    with open(os.path.join(DATA_DIR, "validation.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    n_hist = int((~nights["is_future"]).sum())
    n_occ_hist = int(nights.loc[~nights["is_future"], "occupied"].sum())
    print(f"  {len(file_counts)} files -> {len(bookings)} bookings "
          f"({summary['n_cancellations']} cancellations), {len(fees)} quarterly fees")
    print(f"  nights table: {len(nights)} nights "
          f"({n_hist} historical, {n_occ_hist} occupied historical)")
    print(f"  gestor cross-check: "
          f"{sum(1 for r in crosscheck if r['status'] == 'OK')}/{len(crosscheck)} OK")
    print(f"  {len(warn.items)} warning(s)")
    return summary


if __name__ == "__main__":
    run_etl()
