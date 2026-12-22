"""Train a small image model and time the loader against the GPU.

Each step records three times: how long the batch waited on disk, how long the
GPU spent on that batch, and how long the step took end to end. A checkpoint
is written on a timer. Pass --resume to continue from the last one.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class DiskImages(Dataset):
    def __init__(self, root: Path, slow_load: float):
        self.paths = sorted(root.glob("*.png"))
        if not self.paths:
            raise SystemExit(f"no images in {root}")
        self.slow_load = slow_load

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        if self.slow_load:
            time.sleep(self.slow_load)
        path = self.paths[index]
        image = Image.open(path).convert("RGB")
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(
            image.height, image.width, 3
        )
        tensor = pixels.permute(2, 0, 1).to(dtype=torch.float32).div_(255)
        label = int(path.stem.rsplit("_", 1)[-1])
        return tensor, label


def ensure_images(root: Path, count: int, size: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    existing = list(root.glob("*.png"))
    if len(existing) >= count:
        return
    generator = torch.Generator().manual_seed(7)
    for index in range(count):
        label = index % 10
        pixels = torch.rand(size, size, 3, generator=generator)
        pixels[index % size, :, label % 3] = 1
        image = Image.fromarray((pixels * 255).to(torch.uint8).numpy(), mode="RGB")
        image.save(root / f"img_{index:04d}_{label}.png")


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images).flatten(1))


def save_checkpoint(path: Path, step: int, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
        path,
    )


def load_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> int:
    if not path.exists():
        return 0
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob["model"])
    optimizer.load_state_dict(blob["optimizer"])
    return int(blob["step"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Time a GPU training step against its data loader.")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--images", type=int, default=256)
    parser.add_argument("--slow-load", type=float, default=0.0, help="Extra seconds of disk wait per image.")
    parser.add_argument("--checkpoint-seconds", type=float, default=30)
    parser.add_argument("--crash-at", type=int, default=0, help="Exit after this step, once the checkpoint is written.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "bench")
    args = parser.parse_args()

    device = pick_device()
    data_dir = ROOT / "data" / "images"
    ensure_images(data_dir, args.images, args.image_size)

    dataset = DiskImages(data_dir, args.slow_load)
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    model = Net().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    checkpoint = args.run_dir / "checkpoint.pt"
    start = load_checkpoint(checkpoint, model, optimizer, device) if args.resume else 0
    args.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.run_dir / "steps.jsonl"

    print(f"device {device.type}  resume_at {start}  steps {args.steps}  workers {args.workers}")
    if start >= args.steps:
        print("already finished")
        return

    model.train()
    step = start
    last_checkpoint = time.perf_counter()
    loop_started = time.perf_counter()
    data = iter(loader)

    while step < args.steps:
        try:
            images, labels = next(data)
        except StopIteration:
            data = iter(loader)
            images, labels = next(data)
        have_batch = time.perf_counter()
        data_s = have_batch - loop_started

        images = images.to(device)
        labels = labels.to(device)
        sync(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        sync(device)
        finished = time.perf_counter()
        gpu_s = finished - have_batch
        step_s = data_s + gpu_s
        step += 1

        row = {
            "step": step,
            "loss": round(float(loss.detach()), 4),
            "data_s": round(data_s, 4),
            "gpu_s": round(gpu_s, 4),
            "step_s": round(step_s, 4),
            "device": device.type,
        }
        with log_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(
            f"step {step:4d}  loss {row['loss']:.3f}  "
            f"data {data_s:.3f}s  gpu {gpu_s:.3f}s  step {step_s:.3f}s"
        )

        if finished - last_checkpoint >= args.checkpoint_seconds:
            save_checkpoint(checkpoint, step, model, optimizer)
            last_checkpoint = time.perf_counter()
            print(f"checkpoint {checkpoint} at step {step}")

        if args.crash_at and step >= args.crash_at and step == args.crash_at:
            save_checkpoint(checkpoint, step, model, optimizer)
            print(f"crashing on purpose at step {step}")
            raise SystemExit(2)

        loop_started = time.perf_counter()

    save_checkpoint(checkpoint, step, model, optimizer)
    print(f"done at step {step}")


if __name__ == "__main__":
    main()
