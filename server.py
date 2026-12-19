"""Local development server for the Bike Sharing Demand Prediction web app."""

from __future__ import annotations

import os

from api.index import app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"Starting Bike Sharing Demand Prediction web app at http://localhost:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
