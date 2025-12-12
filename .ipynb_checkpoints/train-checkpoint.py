from pathlib import Path
import numpy as np
import random
import torch
import torch.nn.functional as F
from torch.optim import Adam, SGD, AdamW
from utils import (
    load_config,
    get_model_path,
    get_conf_name,
    print_config,
)
from models import *
from forward import ForwardSchedule, ForwardProcess
from torch.optim import lr_scheduler
from dataloader import get_dataloaders
from torch.utils.tensorboard import SummaryWriter
import sys, os
from log import get_logger
from argument import get_argparser, sync_config
import warnings
from ema_pytorch import EMA

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------
# Diffusion Loss
# ---------------------------------------------------------------
def p_losses(
    forward_process,
    denoise_model,
    x_start,
    g,
    t,
    cfg,
    noise=None,
):
    if noise is None:
        noise = torch.randn_like(x_start)

    x_noisy = forward_process.q_sample(x_start=x_start, t=t, noise=noise)
    predicted_noise = denoise_model(x_noisy, g, t)

    loss = F.mse_loss(predicted_noise, noise)
    return loss, {"l2": loss.item()}


# ---------------------------------------------------------------
# Train Loop
# ---------------------------------------------------------------
def train(
    model,
    dataloader,
    forward_process,
    device,
    optimizer,
    cfg,
    ema=None,
    extra={"skip_steps": 10, "prefix": None},
    logger=None
):
    if ema:
        model = ema.model

    model.train()
    losses = []

    for step, batch in enumerate(dataloader):
        optimizer.zero_grad()

        batch_imgs = batch["image"].to(device)
        batch_msks = batch["mask"].to(device)
        batch_size = batch_imgs.shape[0]

        t = torch.randint(
            1, forward_process.forward_schedule.timesteps,
            (batch_size,), device=device
        ).long()

        loss, losses_dict = p_losses(
            forward_process,
            model,
            x_start=batch_msks,
            g=batch_imgs,
            t=t,
            cfg=cfg
        )
        losses.append((loss.item(), losses_dict, batch_size))

        loss.backward()
        optimizer.step()

        if ema:
            ema.update()

        # periodic print
        if step % extra.get("skip_steps", 10) == 0:
            total_pixels = np.sum([x[-1] for x in losses])

            avg_losses = {}
            for _, d, bs in losses:
                for k, v in d.items():
                    avg_losses[k] = avg_losses.get(k, 0) + v * bs
            for k in avg_losses:
                avg_losses[k] /= total_pixels

            txt = ", ".join([f"{k}: {v:.6f}" for k, v in avg_losses.items()])
            prefix = extra.get("prefix", "")
            if logger:
                logger.info(f"{prefix}, step:{step:03d}/{len(dataloader)}, {txt}")

    return losses, model


# ---------------------------------------------------------------
# Validation Loop
# ---------------------------------------------------------------
@torch.no_grad()
def validate(
    model,
    dataloader,
    forward_process,
    device,
    cfg,
    vl_runs=3,
    logger=None
):
    model.eval()
    losses = []

    for _, batch in enumerate(dataloader):
        batch_imgs = batch["image"].to(device)
        batch_msks = batch["mask"].to(device)
        batch_size = batch_imgs.shape[0]

        all_losses = []
        for _ in range(vl_runs):
            t = torch.randint(
                1, forward_process.forward_schedule.timesteps,
                (batch_size,), device=device
            ).long()

            loss, losses_dict = p_losses(
                forward_process,
                model,
                x_start=batch_msks,
                g=batch_imgs,
                t=t,
                cfg=cfg
            )
            all_losses.append((loss.item(), losses_dict))

        avg_loss = np.mean([l[0] for l in all_losses])
        avg_dict = {k: np.mean([l[1][k] for l in all_losses]) for k in all_losses[0][1]}

        losses.append((avg_loss, avg_dict, batch_size))

    return losses


# ---------------------------------------------------------------
# Setup Config
# ---------------------------------------------------------------
argparser = get_argparser()
args = argparser.parse_args(sys.argv[1:])

config = load_config(args.config_file)
config = sync_config(config, args)

logger = get_logger(
    filename=f"{config['model']['name']}",
    dir=f"logs/{config['dataset']['name']}"
)
print_config(config, logger)

writer = SummaryWriter(
    f'{config["run"]["writer_dir"]}/{config["model"]["name"]}'
)

timesteps = config["diffusion"]["schedule"]["timesteps"]
epochs = config["training"]["epochs"]
input_size = config["dataset"]["input_size"]
batch_size = config["data_loader"]["train"]["batch_size"]

ID = get_conf_name(config)
device = torch.device(config["run"]["device"])

start_epoch = 0
best_vl_loss = np.inf


# ---------------------------------------------------------------
# Seed
# ---------------------------------------------------------------
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_seed()


# ---------------------------------------------------------------
# Init Model
# ---------------------------------------------------------------
Path(config["model"]["save_dir"]).mkdir(parents=True, exist_ok=True)

forward_schedule = ForwardSchedule(**config["diffusion"]["schedule"])
forward_process = ForwardProcess(forward_schedule)

tr_dataloader, vl_dataloader = get_dataloaders(config, ["tr", "vl"])

Net = globals()[config["model"]["class"]]
model = Net(**config["model"]["params"]).to(device)


# Optimizer and Scheduler
opt_cfg = config["training"]["optimizer"]
optimizer = globals()[opt_cfg["name"]](model.parameters(), **opt_cfg["params"])

scheduler = lr_scheduler.ReduceLROnPlateau(
    optimizer, "min", **config["training"]["scheduler"]
)


# EMA
ema = None
if config["training"]["ema"]["use"]:
    ema = EMA(model=model, **config["training"]["ema"]["params"])
    ema.to(device)


# ---------------------------------------------------------------
# Load Checkpoint / Resume Training
# ---------------------------------------------------------------
continue_training = config["run"]["continue_training"]
use_init_weights = config["training"]["intial_weights"]["use"]

if continue_training or use_init_weights:
    model_path = (
        get_model_path(name=ID, dir=config["model"]["save_dir"])
        if continue_training else config["training"]["intial_weights"]["file_path"]
    )

    if os.path.isfile(model_path):
        checkpoint = torch.load(model_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])

        if continue_training:
            optimizer.load_state_dict(checkpoint["optimizer"])
            if ema:
                ema.load_state_dict(checkpoint["ema"])
            best_vl_loss = checkpoint["vl_loss"]
            start_epoch = checkpoint["epoch"] + 1


# ---------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------
for epoch in range(start_epoch, epochs):

    tr_losses, model = train(
        model,
        tr_dataloader,
        forward_process,
        device,
        optimizer,
        cfg=config,
        ema=ema,
        extra={"skip_steps": 10, "prefix": f"ep:{epoch+1}/{epochs}"},
        logger=logger
    )

    vl_losses = validate(
        ema.ema_model if ema else model,
        vl_dataloader,
        forward_process,
        device,
        cfg=config,
        vl_runs=3,
        logger=logger
    )

    tr_loss = np.mean([l[0] for l in tr_losses])
    vl_loss = np.mean([l[0] for l in vl_losses])

    writer.add_scalars(
        f"Loss/train vs validation/{config['training']['loss_name']}",
        {"Train": tr_loss, "Validation": vl_loss},
        epoch,
    )

    # record individual loss items
    keys = tr_losses[0][1].keys()

    tr_loss_dict = {k: np.mean([d[1][k] for d in tr_losses]) for k in keys}
    vl_loss_dict = {k: np.mean([d[1][k] for d in vl_losses]) for k in keys}

    for ln in keys:
        writer.add_scalars(
            f"Losses/{ln.upper()}",
            {"train": tr_loss_dict[ln], "validation": vl_loss_dict[ln]},
            epoch,
        )

    # save best model
    if vl_loss < best_vl_loss:
        best_vl_loss = vl_loss
        checkpoint = {
            "model": model.state_dict(),
            "epoch": epoch,
            "epochs": epochs,
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict() if ema else None,
            "vl_loss": vl_loss,
        }
        torch.save(
            checkpoint,
            get_model_path(name=ID, dir=config["model"]["save_dir"])
        )

    # always save latest
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "epochs": epochs,
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict() if ema else None,
            "vl_loss": vl_loss,
        },
        get_model_path(name=f"{ID}_latest", dir=config["model"]["save_dir"])
    )

writer.close()

