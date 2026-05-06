"""NeuroInsight - Advanced Medical Imaging Tool
Single entry point to launch the application.
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()


def _find_brats_root(base_path):
    """
    Walk the KaggleHub download tree to find the directory containing BraTS
    subject folders. Extracts any .tar files encountered along the way.
    """
    import glob
    import tarfile

    def _has_subjects(path):
        return bool(glob.glob(os.path.join(path, "BraTS2021_*" + os.sep)) or
                    [d for d in os.listdir(path)
                     if os.path.isdir(os.path.join(path, d)) and d.startswith("BraTS2021_")])

    # Extract any tar files in base_path if subjects not already present
    if not _has_subjects(base_path):
        # Prefer the main training data tar
        tars = sorted(glob.glob(os.path.join(base_path, "*.tar")))
        main = [t for t in tars if "Training_Data" in t]
        for tar_path in (main or tars):
            print(f"Extracting {os.path.basename(tar_path)} ...")
            with tarfile.open(tar_path) as tf:
                tf.extractall(base_path)
            if _has_subjects(base_path):
                break

    # Now search for the subject directory
    for root, dirs, _ in os.walk(base_path):
        if _has_subjects(root):
            return root

    return base_path  # fallback


def main():
    parser = argparse.ArgumentParser(description="NeuroInsight - Radiology Assistant")
    sub = parser.add_subparsers(dest="command", help="Command to run")

    serve_parser = sub.add_parser("serve", help="Start the web application")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=5000)
    serve_parser.add_argument("--debug", action="store_true")

    train_parser = sub.add_parser("train", help="Train U-Net on BraTS data")
    train_parser.add_argument("--data-dir", default=None, help="Path to BraTS dataset (omit to auto-download via KaggleHub)")
    train_parser.add_argument("--download", action="store_true", help="Download BraTS 2021 dataset via KaggleHub")
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--lr", type=float, default=1e-4)
    train_parser.add_argument("--max-subjects", type=int, default=50, help="Max subjects to load (default 50)")

    fl_server_parser = sub.add_parser("fl-server", help="Start Federated Learning server")
    fl_server_parser.add_argument("--rounds", type=int, default=10)
    fl_server_parser.add_argument("--min-clients", type=int, default=2)

    fl_client_parser = sub.add_parser("fl-client", help="Start Federated Learning client")
    fl_client_parser.add_argument("--data-dir", required=True, help="Path to local scan data")
    fl_client_parser.add_argument("--server", default="127.0.0.1:8080", help="FL server address")

    args = parser.parse_args()

    if args.command == "serve":
        from backend.app import create_app
        app = create_app()
        app.run(host=args.host, port=args.port, debug=args.debug)

    elif args.command == "train":
        data_dir = args.data_dir

        if args.download or data_dir is None:
            try:
                import kagglehub
            except ImportError:
                print("kagglehub not installed. Run: pip install kagglehub")
                sys.exit(1)
            print("Downloading BraTS 2021 dataset via KaggleHub...")
            print("(Requires Kaggle API credentials — see https://www.kaggle.com/settings/account)")
            kaggle_path = kagglehub.dataset_download("dschettler8845/brats-2021-task1")
            print(f"Dataset cached at: {kaggle_path}")
            # Find the subdirectory that contains subject folders
            data_dir = _find_brats_root(kaggle_path)
            print(f"Using data directory: {data_dir}")

        if data_dir is None:
            print("Error: provide --data-dir or use --download to fetch automatically.")
            sys.exit(1)

        from backend.segmentation.train import run_training
        run_training(
            data_dir=data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_subjects=args.max_subjects,
        )

    elif args.command == "fl-server":
        from backend.federated.fl_server import start_server
        start_server(num_rounds=args.rounds, min_clients=args.min_clients)

    elif args.command == "fl-client":
        from backend.federated.fl_client import start_client
        start_client(data_dir=args.data_dir, server_address=args.server)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()