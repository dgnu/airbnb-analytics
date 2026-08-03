"""One command: ETL -> validation -> report.

From this folder:

    .venv/bin/python run.py
"""

import etl
import report

if __name__ == "__main__":
    etl.run_etl()
    report.build_report()
    print("Done. Open report.html in a browser.")
