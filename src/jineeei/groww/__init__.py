"""Groww Trade API (India), read-only: holdings and order/trade history (Phase 1), live prices (Phase 2, off by default).

Nothing here places, changes or cancels an order. The client only knows a fixed list of read endpoints
(client.READ_ENDPOINTS); anything else is refused before a request is made, and tests/test_groww.py fails if
an order endpoint or an order method name appears anywhere under src/.
"""
