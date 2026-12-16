"""The "Jineeei trades" AI manager, TASK 2: the security layer around an AI that proposes PAPER orders.

Nothing here places an order with a broker, now or ever: the modules of this package must not import a broker client
(tests/test_manager_no_broker.py). The model reaches the system through three MCP tools only (mcp_server.py), which call the local API
(api.py) with a one-time run token (tokens.py). Every order is validated on the server (manager_guard.py) and stored, accepted or rejected."""
