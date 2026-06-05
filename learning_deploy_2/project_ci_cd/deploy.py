"""
Atomically deploy staged model files (ending with .new) to final paths and restart the app.

Usage:
  python deploy.py --dir ../ --restart-cmd "pkill -f 'app.py' && python project_monitoring/app.py &"

If restart fails, the script still attempts to perform atomic replace.
"""

import os
import argparse
import subprocess
import sys


def atomic_replace(src, dst):
    # Ensure src exists
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    # Attempt atomic replace
    try:
        os.replace(src, dst)
    except Exception as e:
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="../", help="Directory where staged files (.new) are located")
    parser.add_argument("--restart-cmd", default=None, help="Optional shell command to restart app after deploy")
    args = parser.parse_args()

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), args.dir))
    mapping = [
        (os.path.join(base_dir, "lstm_sales_prediction_model.keras.new"), os.path.join(base_dir, "lstm_sales_prediction_model.keras")),
        (os.path.join(base_dir, "scaler.joblib.new"), os.path.join(base_dir, "scaler.joblib")),
        (os.path.join(base_dir, "baseline_hist.npy.new"), os.path.join(base_dir, "baseline_hist.npy")),
        (os.path.join(base_dir, "baseline_bins.npy.new"), os.path.join(base_dir, "baseline_bins.npy")),
    ]

    replaced = []
    for src, dst in mapping:
        if os.path.exists(src):
            print(f"Replacing {dst} with {src}")
            try:
                atomic_replace(src, dst)
                replaced.append(dst)
            except Exception as e:
                print("Failed to replace", src, "->", dst, e)
        else:
            print("Staged file not found, skipping:", src)

    if args.restart_cmd:
        # Try to restart the app via provided command
        try:
            print("Restarting app with:", args.restart_cmd)
            subprocess.run(args.restart_cmd, shell=True, check=True)
        except Exception as e:
            print("Restart command failed:", e)

    if replaced:
        print("Deploy completed. Replaced:", replaced)
    else:
        print("Nothing replaced.")


if __name__ == "__main__":
    main()
