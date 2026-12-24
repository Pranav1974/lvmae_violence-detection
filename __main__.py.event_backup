"""Train, adapt, predict and evaluate with python -m detection."""

import argparse
import json
import math
from pathlib import Path


def fraction(value):
    result = float(value)
    if not 0 < result <= 1:
        raise argparse.ArgumentTypeError("Expected a fraction in (0, 1]")
    return result


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def train(args, dataset, device):
    import torch
    from data.event_span_masking import event_span_masking, tau_schedule
    from detection.model import TemporalDetector, load_mae, mil_loss, reconstruct, windows

    mae = load_mae(args.mae).to(device) if args.mae else None
    if args.event_masking and mae is None:
        raise ValueError("--event-masking requires --mae with a compatible LV-MAE checkpoint")

    config = dict(input_dim=dataset[0][1].shape[-1], hidden=args.hidden,
                  reconstruction=args.reconstruction, head=args.head)
    model = TemporalDetector(
        **config, mae=mae, train_mae=args.event_masking
    ).to(device)

    parameter_groups = [{"params": model.head.parameters(), "lr": args.lr}]
    if args.event_masking:
        parameter_groups.append({"params": model.mae.parameters(), "lr": args.mae_lr})
    optimizer = torch.optim.AdamW(parameter_groups)

    for epoch in range(args.epochs):
        model.train()
        total, total_mil, total_recon = 0.0, 0.0, 0.0
        mask_batches = 0
        tau = tau_schedule(epoch, args.epochs)

        for index in torch.randperm(len(dataset)).tolist():
            _, embeddings, times, label = dataset[index]
            embeddings_device = embeddings.to(device)
            logits = model(embeddings_device)
            detection_loss = mil_loss(
                logits, label, times, args.top_fraction, args.smoothness
            )
            loss = detection_loss
            reconstruction_loss = embeddings_device.new_zeros(())

            if args.event_masking:
                masked_losses = []
                capacity = model.mae.num_patches
                for start, end, _, _ in windows(len(embeddings), capacity, 0):
                    x_cpu = embeddings[start:end]
                    if len(x_cpu) < 2:
                        continue
                    # This is the original repository's Event-Span Masking sampler.
                    # It executes inside every detector-training iteration.
                    packed = event_span_masking(
                        x_cpu, args.mask_ratio, tau=tau
                    )
                    error, hidden = reconstruct(
                        model.mae, x_cpu.to(device), packed
                    )
                    if hidden.any():
                        masked_losses.append(error[hidden].mean())

                if not masked_losses:
                    raise ValueError(
                        "Event-Span Masking produced no valid masked windows; "
                        "check video lengths and LV-MAE num_patches."
                    )
                reconstruction_loss = torch.stack(masked_losses).mean()
                loss = detection_loss + args.reconstruction_weight * reconstruction_loss
                mask_batches += 1

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total += loss.item()
            total_mil += detection_loss.item()
            total_recon += reconstruction_loss.item()

        model.eval()
        correct = 0
        with torch.no_grad():
            for index in range(len(dataset)):
                _, embeddings, times, label = dataset[index]
                logits = model(embeddings.to(device))
                score = torch.sigmoid(logits).max().item()
                prediction = int(score >= 0.5)
                correct += int(prediction == int(label))

        accuracy = 100.0 * correct / len(dataset)
        log = (
            f"epoch={epoch + 1} "
            f"training_loss={total / len(dataset):.6f} "
            f"mil_loss={total_mil / len(dataset):.6f} "
            f"training_accuracy={accuracy:.2f}%"
        )
        if args.event_masking:
            log += (
                f" event_span_masking=ON"
                f" tau={tau:.4f}"
                f" masked_reconstruction_loss={total_recon / max(mask_batches, 1):.6f}"
            )
        print(log, flush=True)

    backbone = {"args": vars(mae.args), "model": mae.state_dict()} if mae is not None else None
    torch.save({
        "config": config,
        "head": model.head.state_dict(),
        "backbone": backbone,
        "training": {
            "event_span_masking": bool(args.event_masking),
            "mask_ratio": args.mask_ratio if args.event_masking else None,
            "reconstruction_weight": args.reconstruction_weight if args.event_masking else None,
        },
    }, args.output)


def adapt(args, dataset, device):
    import torch
    from data.event_span_masking import _pack, event_span_masking, tau_schedule
    from detection.model import load_mae, reconstruct, windows

    mae = load_mae(args.mae).to(device).train()
    if mae.num_patches < 2:
        raise ValueError("Masked adaptation requires capacity for two or more segments")
    optimizer = torch.optim.AdamW(mae.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        total, count = 0.0, 0
        tau = tau_schedule(epoch, args.epochs)
        for index in torch.randperm(len(dataset)).tolist():
            _, embeddings, _, _ = dataset[index]
            for start, end, _, _ in windows(len(embeddings), mae.num_patches, 0):
                x = embeddings[start:end]
                if len(x) < 2:
                    continue
                if args.masking == "event":
                    packed = event_span_masking(x, args.mask_ratio, tau=tau)
                else:
                    order = torch.randperm(len(x))
                    kept = max(1, int(len(x) * (1 - args.mask_ratio)))
                    packed = _pack(x, order[:kept].sort().values, order[kept:].sort().values)
                error, hidden = reconstruct(mae, x.to(device), packed)
                loss = error[hidden].mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
                count += 1
        if not count:
            raise ValueError("Adaptation needs at least one multi-segment video")
        print(f"epoch={epoch + 1} masking={args.masking} reconstruction_loss={total / count:.6f}", flush=True)
    torch.save({"args": vars(mae.args), "model": mae.state_dict()}, args.output)


def predict(args, dataset, device):
    import torch
    from detection.evaluation import decode
    from detection.model import TemporalDetector, build_mae

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    mae = build_mae(checkpoint["backbone"]) if checkpoint["backbone"] is not None else None
    model = TemporalDetector(**checkpoint["config"], mae=mae).to(device).eval()
    model.head.load_state_dict(checkpoint["head"])
    with Path(args.output).open("w", encoding="utf-8") as output, torch.no_grad():
        for name, embeddings, times, label in dataset:
            scores = model(embeddings.to(device)).sigmoid().tolist()
            if not all(math.isfinite(score) for score in scores):
                raise ValueError(f"{name}: nonfinite predictions")
            segments = [
                {"start": start, "end": end, "score": score}
                for (start, end), score in zip(times, scores)
            ]
            predicted_label = int(max(scores, default=0.0) >= args.threshold)
            record = dict(
                video=name,
                label=label,
                predicted_label=predicted_label,
                segments=segments,
                events=decode(times, scores, args.threshold),
            )
            output.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "adapt", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--embedding-root")
        command.add_argument("--output", required=True)
        command.add_argument("--device", default="cpu")
        if name != "predict":
            command.add_argument("--epochs", type=positive_int, default=10)
            command.add_argument("--lr", type=float, default=1e-3 if name == "train" else 1e-5)
            command.add_argument("--mae", required=name == "adapt")
            command.add_argument("--seed", type=int, default=0)
        if name == "train":
            command.add_argument("--head", choices=("linear", "tcn"), default="tcn")
            command.add_argument("--hidden", type=positive_int, default=128)
            command.add_argument("--reconstruction", action="store_true")
            command.add_argument("--event-masking", action="store_true",
                                 help="Run original Event-Span Masking reconstruction jointly with detector training")
            command.add_argument("--mask-ratio", type=fraction, default=0.5)
            command.add_argument("--reconstruction-weight", type=float, default=1.0)
            command.add_argument("--mae-lr", type=float, default=1e-5)
            command.add_argument("--top-fraction", type=fraction, default=0.1)
            command.add_argument("--smoothness", type=float, default=0.01)
        elif name == "adapt":
            command.add_argument("--masking", choices=("event", "uniform"), required=True)
            command.add_argument("--mask-ratio", type=fraction, default=0.5)
        else:
            command.add_argument("--checkpoint", required=True)
            command.add_argument("--threshold", type=fraction, default=0.5)
    command = commands.add_parser("evaluate")
    command.add_argument("--predictions", required=True)
    command.add_argument("--annotations", required=True)
    command.add_argument("--timebase", required=True)
    command.add_argument("--inclusive-end", action="store_true")
    args = parser.parse_args()

    if args.command == "evaluate":
        from detection.evaluation import evaluate, read_annotations, read_timebase

        records = [json.loads(line) for line in Path(args.predictions).read_text(encoding="utf-8").splitlines()]
        if not records or len({record["video"] for record in records}) != len(records):
            parser.error("Expected nonempty predictions with unique video IDs")
        metrics = evaluate(records, read_annotations(args.annotations), read_timebase(args.timebase),
                           inclusive_end=args.inclusive_end)
        print(json.dumps(metrics, indent=2))
        return

    import torch
    from detection.data import VideoDataset

    if args.command != "predict":
        if not 0 < args.lr < float("inf"):
            parser.error("--lr must be finite and positive")
        torch.manual_seed(args.seed)
    if args.command == "train":
        if not 0 <= args.smoothness < float("inf"):
            parser.error("--smoothness must be finite and nonnegative")
        if args.event_masking and not args.mae:
            parser.error("--event-masking requires --mae")
        if not 0 < args.mae_lr < float("inf"):
            parser.error("--mae-lr must be finite and positive")
        if not 0 < args.reconstruction_weight < float("inf"):
            parser.error("--reconstruction-weight must be finite and positive")
        if args.mask_ratio == 1:
            parser.error("--mask-ratio must be below 1")
    if args.command == "adapt" and args.mask_ratio == 1:
        parser.error("--mask-ratio must be below 1")
    dataset = VideoDataset(args.manifest, args.embedding_root)
    device = torch.device(args.device)
    {"train": train, "adapt": adapt, "predict": predict}[args.command](args, dataset, device)


if __name__ == "__main__":
    main()
