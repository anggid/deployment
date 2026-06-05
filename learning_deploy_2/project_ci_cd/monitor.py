import os
import sys
import subprocess
import argparse
import numpy as np
import pandas as pd

from utils import compute_psi, compute_kl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/input/sales.csv")
    parser.add_argument("--output-dir", default="../")
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--kl-threshold", type=float, default=0.5)
    parser.add_argument("--deploy", action="store_true", help="If set, run deploy after successful retrain")
    parser.add_argument("--restart-cmd", default=None, help="Optional shell command to restart the app after deploy")
    args = parser.parse_args()

    data_path = args.data
    if not os.path.exists(data_path):
        print("Data file not found:", data_path)
        sys.exit(1)

    df = pd.read_csv(data_path)
    if "sales" in df.columns:
        sales = df["sales"].astype(float).values
    else:
        numeric = df.select_dtypes(include=["number"]).columns
        if len(numeric) == 0:
            print("No numeric column found in CSV")
            sys.exit(1)
        sales = df[numeric[0]].astype(float).values

    hist_path = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), args.output_dir)), "baseline_hist.npy")
    bins_path = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), args.output_dir)), "baseline_bins.npy")

    retrain = False

    if not (os.path.exists(hist_path) and os.path.exists(bins_path)):
        print("Baseline not found — will trigger training")
        retrain = True
    else:
        baseline_hist = np.load(hist_path)
        baseline_bins = np.load(bins_path)
        bin_centers = (baseline_bins[:-1] + baseline_bins[1:]) / 2.0
        baseline_samples = np.random.choice(bin_centers, size=1000, p=baseline_hist / baseline_hist.sum())

        recent = sales[-1000:] if len(sales) >= 1000 else sales

        psi = compute_psi(baseline_samples, recent)
        kl = compute_kl(baseline_samples, recent)

        print(f"PSI={psi:.4f}, KL={kl:.4f}")

        if psi >= args.psi_threshold or kl >= args.kl_threshold:
            print("Drift detected: thresholds exceeded")
            retrain = True
        else:
            print("No significant drift detected")

    if retrain:
        print("Starting retraining...")
        train_cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "train.py"), "--data", data_path, "--output-dir", args.output_dir]
        proc = subprocess.run(train_cmd)
        if proc.returncode == 0:
            print("Retrain finished successfully")
            if args.deploy:
                deploy_cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "deploy.py"), "--dir", args.output_dir]
                if args.restart_cmd:
                    deploy_cmd += ["--restart-cmd", args.restart_cmd]
                print("Running deploy:", " ".join(deploy_cmd))
                r = subprocess.run(deploy_cmd)
                if r.returncode != 0:
                    print("Deploy failed with code", r.returncode)
                    sys.exit(r.returncode)
        else:
            print("Retrain failed with code", proc.returncode)
            sys.exit(proc.returncode)


if __name__ == "__main__":
    main()