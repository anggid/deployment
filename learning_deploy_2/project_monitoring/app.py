import subprocess
import threading
import time
import webbrowser

import uvicorn

from predictor import app


def start_prometheus():

    subprocess.Popen(
        [
            "prometheus",
            "--config.file=prometheus.yml"
        ]
    )


def start_grafana():

    subprocess.Popen(
        [
            "grafana",
            "server",
            "--homepath",
            "/opt/homebrew/share/grafana"
        ]
    )


if __name__ == "__main__":

    print("Starting Prometheus...")

    threading.Thread(
        target=start_prometheus,
        daemon=True
    ).start()

    time.sleep(3)

    print("Starting Grafana...")

    threading.Thread(
        target=start_grafana,
        daemon=True
    ).start()

    time.sleep(5)

    webbrowser.open(
        "http://localhost:3000"
    )

    print("Starting API...")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )