"""Generate synthetic books so a fresh clone of this repo runs end to end.

The real reservation files are private. This writes look-alike ones into
sample_data/ using the same schema, the same quirks (cross-month stays, CLX
cancellations, quarterly M.Trimestral rows) and matching gestor invoices, so
every code path in etl.py — including the invoice cross-check — is exercised.

Numbers are invented. Guest names come from a fixed fictional list.

    python tools/make_sample_data.py
"""

from __future__ import annotations

import os
import random
from datetime import date, timedelta

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESERVAS = os.path.join(ROOT, "sample_data", "Archived Files", "Control Reservas")
GESTOR = os.path.join(ROOT, "sample_data", "Archived Files", "Facturas Gestor")

COLUMNS = [
    "Entrada", "Salida", "Nombre", "Pax", "Plataforma P2P", "Neto",
    "Limpieza", "Total sin limpieza ni P2P", "Comisión", "Liquidar",
    "Días", "Base", "IVA", "Base Limpieza", "IVA.1",
]

# Business year runs March -> February; operations start mid-March 2024.
FIRST_MONTH = (2024, 3)
N_MONTHS = 24
START_DAY = 17  # first month opens mid-month, like the real book

COMMISSION_RATE = 0.20
IVA_RATE = 0.21
CLEANING_FEE = 60.0

PLATFORMS = ["Airbnb", "Booking.com"]
NAMES = [
    "Marta Ruiz", "James Whitfield", "Sophie Laurent", "Klaus Berger",
    "Elena Moreau", "Tom Hargreaves", "Aisha Karim", "Niels Jansen",
    "Paula Esteban", "Gio Ferrara", "Hannah Olsen", "Ravi Menon",
    "Clara Bianchi", "Owen Pritchard", "Ines Almeida", "Lars Nyberg",
]

# Nightly rate and how full the month runs, by calendar month (1-12).
SEASON = {
    1: (62, 0.45), 2: (65, 0.50), 3: (72, 0.60), 4: (85, 0.72),
    5: (95, 0.78), 6: (118, 0.88), 7: (145, 0.94), 8: (158, 0.96),
    9: (112, 0.85), 10: (88, 0.72), 11: (68, 0.55), 12: (78, 0.62),
}


def month_seq() -> list[tuple[int, int]]:
    out, (y, m) = [], FIRST_MONTH
    for _ in range(N_MONTHS):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def days_in_month(y: int, m: int) -> int:
    nxt = date(y + 1, 1, 1) if m == 12 else date(y, m + 1, 1)
    return (nxt - date(y, m, 1)).days


def make_row(checkin: date, checkout: date, name: str, rng: random.Random,
             is_clx: bool = False) -> dict:
    nights = (checkout - checkin).days
    rate, _ = SEASON[checkin.month]
    rate = round(rate * rng.uniform(0.88, 1.14), 2)
    accommodation = round(rate * max(nights, 1), 2)
    cleaning = 0.0 if is_clx else CLEANING_FEE
    commission = round(accommodation * COMMISSION_RATE, 2)
    commission_iva = round(commission * IVA_RATE, 2)
    cleaning_base = round(cleaning / (1 + IVA_RATE), 2)
    cleaning_iva = round(cleaning - cleaning_base, 2)
    neto = round(accommodation + cleaning, 2)
    liquidar = round(neto - commission - commission_iva - cleaning, 2)
    return {
        "Entrada": pd.Timestamp(checkin),
        "Salida": pd.Timestamp(checkout),
        "Nombre": f"{name} CLX" if is_clx else name,
        "Pax": rng.choice([2, 2, 3, 4]),
        "Plataforma P2P": rng.choice(PLATFORMS),
        "Neto": neto,
        "Limpieza": cleaning,
        "Total sin limpieza ni P2P": accommodation,
        "Comisión": commission,
        "Liquidar": liquidar,
        "Días": nights,
        "Base": commission,
        "IVA": commission_iva,
        "Base Limpieza": cleaning_base,
        "IVA.1": cleaning_iva,
    }


def build_timeline(rng: random.Random) -> dict[str, list[dict]]:
    """Lay non-overlapping stays across the whole span, then file each one
    under its check-in month. Stays run over month ends, exactly like the real
    book — which is why night attribution comes from the dates, not the
    filename. The cursor is continuous so no two stays share a night."""
    months = month_seq()
    y0, m0 = months[0]
    yN, mN = months[-1]
    cursor = date(y0, m0, START_DAY)
    end = date(yN, mN, days_in_month(yN, mN))

    by_file: dict[str, list[dict]] = {}
    while cursor <= end:
        stay = rng.choice([2, 3, 3, 4, 5, 7])
        checkout = cursor + timedelta(days=stay)
        row = make_row(cursor, checkout, rng.choice(NAMES), rng)
        by_file.setdefault(f"{cursor.year % 100:02d}{cursor.month:02d}", []).append(row)

        # Gap sized to hit the season's occupancy: fill = stay / (stay + gap).
        _, fill = SEASON[cursor.month]
        gap = max(0, round(stay * (1 - fill) / fill * rng.uniform(0.5, 1.6)))
        cursor = checkout + timedelta(days=gap)

    # A couple of cancellations with retained payout (zero nights, so they can
    # never collide with a real stay).
    for yymm in rng.sample(sorted(by_file), 2):
        y, m = 2000 + int(yymm[:2]), int(yymm[2:])
        d = date(y, m, rng.randint(1, 28))
        by_file[yymm].append(make_row(d, d, rng.choice(NAMES), rng, is_clx=True))

    for rows in by_file.values():
        rows.sort(key=lambda r: r["Entrada"])
    return by_file


def write_invoice(path: str, total: float, label: str) -> None:
    """Minimal gestor invoice: etl.py finds the row containing 'Facturas del
    mes' and takes the last numeric on it as the commission total."""
    sheet = pd.DataFrame([
        ["GESTORIA EJEMPLO S.L.", "", ""],
        ["Factura simulada - datos ficticios", "", ""],
        [f"Periodo {label}", "", ""],
        ["", "", ""],
        ["Facturas del mes", "", round(total, 2)],
    ])
    sheet.to_excel(path, header=False, index=False)


def main() -> None:
    os.makedirs(RESERVAS, exist_ok=True)
    os.makedirs(GESTOR, exist_ok=True)
    rng = random.Random(20240317)  # deterministic: same books every run
    timeline = build_timeline(rng)

    for (y, m) in month_seq():
        yymm = f"{y % 100:02d}{m:02d}"
        rows = timeline.get(yymm, [])

        # Quarterly tax filing fee, booked in the month the gestor files it.
        fee_rows = []
        if m in (1, 4, 7, 10):
            fee_rows.append({c: None for c in COLUMNS} | {
                "Nombre": "M.Trimestral", "Comisión": 20.0, "IVA": 4.20})

        df = pd.DataFrame(rows + fee_rows, columns=COLUMNS)
        df.to_excel(os.path.join(RESERVAS, f"{yymm}.xlsx"),
                    sheet_name="Hoja1", index=False)

        commission_total = df["Comisión"].fillna(0).sum()
        write_invoice(os.path.join(GESTOR, f"Factura {yymm}.xlsx"),
                      commission_total, f"{m:02d}/{y}")

    print(f"wrote {N_MONTHS} reservation files -> {RESERVAS}")
    print(f"wrote {N_MONTHS} gestor invoices   -> {GESTOR}")


if __name__ == "__main__":
    main()
