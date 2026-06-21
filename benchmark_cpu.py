from __future__ import annotations

import argparse
import time

import torch

from predict import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Measure model-only CPU inference speed.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    image_size = int(checkpoint["image_size"])
    batch = torch.randn(args.batch_size, 3, image_size, image_size)
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(batch)
        start = time.perf_counter()
        for _ in range(args.batches):
            model(batch)
        elapsed = time.perf_counter() - start
    images = args.batch_size * args.batches
    print(f"Threads: {torch.get_num_threads()}")
    print(f"Images: {images}")
    print(f"Elapsed: {elapsed:.4f} s")
    print(f"Throughput: {images / elapsed:.2f} images/s")
    print(f"Model-only latency: {1000 * elapsed / images:.3f} ms/image")


if __name__ == "__main__":
    main()
