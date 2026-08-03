"""Property identity, fixed operating costs and manual expenses.

>>> UPDATE THESE WHEN CONTRACTS CHANGE <<<
These numbers are not in any source file — they are maintained by hand here.
All amounts in EUR.
"""

from datetime import date

# --- Property ---------------------------------------------------------------
# Shown in the report title and heading. Set these to your own property.
PROPERTY_NAME = "Santa Clara"
PROPERTY_LOCATION = "Torremolinos"  # optional; dropped from the heading if blank

# --- Recurring fixed costs -------------------------------------------------
WIFI_PER_MONTH = 25.0          # WiFi subscription
INSURANCE_PER_MONTH = 56.0     # home insurance
COMUNIDAD_PER_QUARTER = 931.0  # community fees (comunidad)

# Convenience: total fixed cost expressed per month
FIXED_PER_MONTH = WIFI_PER_MONTH + INSURANCE_PER_MONTH + COMUNIDAD_PER_QUARTER / 3

# --- One-off manual expenses -----------------------------------------------
# Add repair / maintenance / other one-off spends here, one tuple per expense:
#   (date, amount_eur, category, description)
# Example:
#   (date(2025, 8, 14), 120.0, "repair", "Replace bathroom tap"),
# TODO: enter repair invoices from "Archived Files/Facturas/REPAIRS & MAINTENANCE/"
MANUAL_EXPENSES: list[tuple[date, float, str, str]] = [
]

# --- Renovation capex (optional) --------------------------------------------
# The initial renovation ("Obra") is capital expenditure and is deliberately
# kept OUT of the operating P&L. If you want the report to show a
# "return on total investment" figure, enter the renovation total here.
# Invoices live in "Archived Files/Facturas/Obra/".
RENOVATION_CAPEX: float | None = None  # e.g. 25000.0
