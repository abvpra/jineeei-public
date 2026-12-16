"""Tests that read a Research tab through the API first store the study the way the job runner does (`jineeei study-run`)."""

from jineeei.research import data
from jineeei.web import studies


def store(conn, kind, market, **params):
    """Compute (float-numeric read connection, like the runner) and store one study run; returns its outcome."""
    rconn = data.research_connection(conn.test_url)
    try:
        return studies.run_and_store(rconn, conn, kind, market, params)
    finally:
        rconn.close()
