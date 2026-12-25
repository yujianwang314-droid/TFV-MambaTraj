"""Train the original AND model on JAAD using observed RGB and bounding boxes."""
import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import yaml
from torch.utils.data import DataLoader
from yacs.config import CfgNode

from configs import cfg as default_cfg
from Model.utils.reproducibility import configure_training, seed_worker
import Model.modeling.bitrap_np as implementation
from experiments.raw_an_gain.model import ANGainTrajectory
from experiments.raw_an_gain.data import ANGainJAAD
from experiments.raw_an_gain.loss import cvae_loss


def load_config(args):
    options = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config = default_cfg.clone()
    config.merge_from_other_cfg(CfgNode(options["model"]))
    config.DATASET.ROOT = str(Path(args.data_root).resolve())
    config.DATASET.ATTRIBUTES_PATH = str(
        Path(args.attributes).resolve() if args.attributes else
        Path(config.DATASET.ROOT) / "data_cache" / "jaad_database.pkl"
    )
    options["image_root"] = str(Path(args.image_root).resolve())
    options.update(recipe="AND", variant="rgb", raw_pixel_store="")
    if args.micro_batch is not None:
        options["batch_size"] = args.micro_batch
    if args.epochs is not None:
        options["epochs"] = args.epochs
    if not 0 < options["batch_size"] <= options["effective_batch"]:
        raise ValueError("Micro-batch must be positive and at most effective_batch.")
    return options, config


def make_loader(dataset, options, batch_size, seed, training):
    workers = options["workers"]
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=training,
        generator=torch.Generator().manual_seed(seed + (10001 if training else 20001)),
        num_workers=workers, pin_memory=True, worker_init_fn=seed_worker,
        persistent_workers=workers > 0,
    )


def context_inputs(batch, device):
    keys = ("scene_rgb", "ped_attribute", "scene_attribute", "attribute_mask")
    return {key: batch[key].to(device, non_blocking=True) for key in keys}


@torch.no_grad()
def validation_mse(model, loader, device, micro_batch):
    """Prior-only validation, selecting one complete trajectory per sample."""
    model.eval()
    total, count = 0.0, 0
    for group in loader:
        for start in range(0, len(group["input_x"]), micro_batch):
            batch = {key: value[start:start+micro_batch] for key, value in group.items()}
            history = batch["input_x"].to(device)
            target = batch["target_y"].to(device)
            _, prediction, _, _, _ = model(history, **context_inputs(batch, device))
            # Convert normalized center/size errors to pixel corner errors.
            scale = prediction.new_tensor([1920., 1080., 1920., 1080.])
            delta = (prediction - target[:, :, None]) * scale
            corners = torch.cat((delta[..., :2] - delta[..., 2:] / 2,
                                 delta[..., :2] + delta[..., 2:] / 2), dim=-1)
            error = corners.square().mean(dim=(1, 3)).min(dim=1).values
            total += error.double().sum().item()
            count += len(history)
    if not count:
        raise ValueError("Empty validation dataset.")
    return total / count


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training configuration.")
    device = torch.device("cuda", args.gpu)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    configure_training(args.seed, "strict")
    options, config = load_config(args)
    implementation.cvae_loss = cvae_loss
    model = ANGainTrajectory(config, recipe="AND").to(device)
    train_data = ANGainJAAD(config, options, "train", args.seed)
    val_data = ANGainJAAD(config, options, "val", args.seed)
    if set(train_data.video_ids) & set(val_data.video_ids):
        raise ValueError("Train and validation videos overlap.")
    train_loader = make_loader(train_data, options, options["effective_batch"], args.seed, True)
    val_loader = make_loader(val_data, options, options["batch_size"], args.seed, False)
    main, visual = [], []
    for name, parameter in model.named_parameters():
        (visual if name.startswith("visual.") else main).append(parameter)
    optimizer = torch.optim.Adam([
        {"params": main, "lr": options["learning_rate"]},
        {"params": visual, "lr": options["visual_learning_rate"]},
    ], weight_decay=options["weight_decay"])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, options["milestones"], gamma=options["gamma"])
    output = Path(args.output) / f"AND_seed{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    configure_training(args.seed, "strict")
    best = float("inf")
    for epoch in range(options["epochs"]):
        train_data.epoch.fill_(epoch)
        model.train()
        total, count = 0.0, 0
        for step, group in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            group_size = len(group["input_x"])
            kl_weight = options["kl_max"] / (
                1.0 + math.exp(-(epoch + step / len(train_loader) - 5.0)))
            micro = options["batch_size"]
            for start in range(0, group_size, micro):
                batch = {key: value[start:start+micro] for key, value in group.items()}
                history = batch["input_x"].to(device)
                target = batch["target_y"].to(device)
                _, _, losses, _, _ = model(
                    history, target_y=target, **context_inputs(batch, device))
                loss = losses["loss_goal"] + losses["loss_traj"] + kl_weight * losses["loss_kld"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, step {step}")
                (loss * len(history) / group_size).backward()
                total += loss.detach().item() * len(history)
                count += len(history)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), options["gradient_norm"], error_if_nonfinite=True)
            optimizer.step()
            if step % 25 == 0:
                print(f"Epoch {epoch+1} | batch {step+1}/{len(train_loader)} | loss {total/count:.6f}", flush=True)
        score = validation_mse(model, val_loader, device, options["batch_size"])
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation MSE.")
        if score < best:
            best = score
            torch.save(model.state_dict(), output / "best.pth")
        scheduler.step()
        torch.save(model.state_dict(), output / "last.pth")
        print(f"Epoch {epoch+1} | validation MSE(1.5s) {score:.3f} | best {best:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/and.yml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--attributes", help="Optional locally generated JAAD annotation database")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--output", default="outputs")
    train(parser.parse_args())
