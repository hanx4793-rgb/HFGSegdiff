# import os
# import sys
# import glob
# import json
# import shutil
# import warnings
# from pathlib import Path

# import torch
# import numpy as np
# import torchvision
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# from PIL import Image

# from models import *
# from utils import (
#     load_config,
#     save_sampling_results_as_imgs,
#     get_model_path,
#     get_conf_name,
#     print_config,
#     draw_boundary,
#     mean_of_list_of_tensors,
# )
# from forward import ForwardSchedule

# import torchmetrics
# from torch.utils.tensorboard import SummaryWriter
# from log import get_logger
# from argument import get_argparser, sync_config
# from dataloader import get_dataloaders

# warnings.filterwarnings("ignore")


# # -----------------------------------------------------------
# # Diffusion reverse
# # -----------------------------------------------------------

# @torch.no_grad()
# def p_sample(forward_schedule, model, images, x, t, t_index):
#     exs = forward_schedule.extract(t, x.shape)

#     betas_t = exs["betas"]
#     sqrt_one_minus_alphas_cumprod_t = exs["sqrt_one_minus_alphas_cumprod"]
#     sqrt_recip_alphas_t = exs["sqrt_recip_alphas"]

#     predicted_noise = model(x, images, t)

#     model_mean = sqrt_recip_alphas_t * (
#         x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
#     )

#     if t_index == 0:
#         return model_mean

#     noise = torch.randn_like(x)
#     return model_mean + torch.sqrt(exs["posterior_variance"]) * noise


# @torch.no_grad()
# def p_sample_loop(forward_schedule, model, images, out_channels, desc=""):
#     timesteps = forward_schedule.timesteps
#     device = next(model.parameters()).device

#     b = images.shape[0]
#     shape = (b, out_channels, images.shape[2], images.shape[3])
#     x = torch.randn(shape, device=device)

#     result = []
#     for i in tqdm(
#         reversed(range(timesteps)),
#         desc=desc or "sampling",
#         total=timesteps,
#         leave=False,
#     ):
#         x = p_sample(
#             forward_schedule,
#             model,
#             images,
#             x,
#             torch.full((b,), i, device=device, dtype=torch.long),
#             i,
#         )
#         result.append(x.detach().cpu())

#     return result


# @torch.no_grad()
# def sample(forward_schedule, model, images, out_channels=2, desc=None):
#     return p_sample_loop(forward_schedule, model, images, out_channels, desc)


# # -----------------------------------------------------------
# # Metrics
# # -----------------------------------------------------------

# def get_binary_metrics(device):
#     metrics = torchmetrics.MetricCollection(
#         [
#             torchmetrics.Precision(task="binary"),
#             torchmetrics.Recall(task="binary"),
#             torchmetrics.Dice(multiclass=False),
#             torchmetrics.JaccardIndex(task="binary"),
#         ]
#     )
#     return metrics.to(device)


# # -----------------------------------------------------------
# # Custom saving (Only pd.png)
# # -----------------------------------------------------------

# def save_pred_only(preds, batch_ids, result_dir):
#     """
#     Save ONLY pd.png for each image. No gt, no im, no db, no intermediate timesteps.
#     """

#     result_dir = Path(result_dir)
#     result_dir.mkdir(parents=True, exist_ok=True)

#     for pred, sid in zip(preds, batch_ids):

#         # --- force sid to string ---
#         if isinstance(sid, (list, tuple)):
#             sid = sid[0]
#         if isinstance(sid, torch.Tensor):
#             sid = sid.item()
#         sid = str(sid)

#         save_path = result_dir / sid
#         save_path.mkdir(parents=True, exist_ok=True)

#         torchvision.utils.save_image(pred[0], save_path / "pd.png")


# # -----------------------------------------------------------
# # Main script
# # -----------------------------------------------------------

# argparser = get_argparser()
# args = argparser.parse_args(sys.argv[1:])

# config = load_config(args.config_file)
# config = sync_config(config, args)

# logger = get_logger(
#     filename=f"{config['model']['name']}_test",
#     dir=f"logs/{config['dataset']['name']}",
# )
# print_config(config, logger)

# # setup
# writer = SummaryWriter(f'{config["run"]["writer_dir"]}/{config["model"]["name"]}')
# device = torch.device(config["run"]["device"])
# timesteps = config["diffusion"]["schedule"]["timesteps"]
# ensemble = config["testing"]["ensemble"]
# INPUT_SIZE = config["dataset"]["input_size"]

# ID = get_conf_name(config)
# Path(config["model"]["save_dir"]).mkdir(parents=True, exist_ok=True)

# # result directory
# if config["testing"]["result_imgs"]["save"]:
#     result_dir = Path(config["testing"]["result_imgs"]["dir"]) / ID
#     if result_dir.exists():
#         shutil.rmtree(result_dir)
#     result_dir.mkdir(parents=True, exist_ok=True)
# else:
#     result_dir = None


# # dataloader & model
# forward_schedule = ForwardSchedule(**config["diffusion"]["schedule"])
# te_dataloader = get_dataloaders(config, "te")

# Net = globals()[config["model"]["class"]]
# model = Net(**config["model"]["params"]).to(device)


# # EMA load
# from ema_pytorch import EMA
# if config["training"]["ema"]["use"]:
#     ema = EMA(model=model, **config["training"]["ema"]["params"]).to(device)
# else:
#     ema = None


# # load checkpoint
# if config["testing"]["model_weigths"]["overload"]:
#     best_model_path = config["testing"]["model_weigths"]["file_path"]
# else:
#     best_model_path = get_model_path(name=ID, dir=config["model"]["save_dir"])

# checkpoint = torch.load(best_model_path, map_location="cpu")

# if ema:
#     ema.load_state_dict(checkpoint["ema"])
#     model = ema.ema_model
# else:
#     model.load_state_dict(checkpoint["model"])

# model.to(device).eval()
# torch.cuda.empty_cache()

# # metrics
# test_metrics = get_binary_metrics(device)


# # -----------------------------------------------------------
# # Testing loop
# # -----------------------------------------------------------

# for step, batch in tqdm(
#     enumerate(te_dataloader),
#     desc=f"Testing {config['model']['name']}",
#     total=len(te_dataloader),
# ):

#     batch_imgs = batch["image"].to(device)
#     batch_msks = batch["mask"].to(device)
#     batch_ids = batch["id"]

#     samples_list = []

#     # ensemble sampling
#     for en in range(ensemble):
#         samples = sample(
#             forward_schedule,
#             model,
#             images=batch_imgs,
#             out_channels=batch_msks.shape[1],
#             desc=f"ensemble {en+1}/{ensemble}",
#         )

#         samples_list.append(samples[-1][:, :1].to(device))  # only final step

#     preds = mean_of_list_of_tensors(samples_list)

#     # binarize for metrics
#     preds_bin = (preds > 0).long()
#     msks_bin = (batch_msks[:, :1] > 0).long()

#     # metrics update
#     test_metrics.update(preds_bin.squeeze(1), msks_bin.squeeze(1))

#     # save prediction only
#     if result_dir is not None:
#         save_pred_only(preds, batch_ids, result_dir)


# # -----------------------------------------------------------
# # Save final metrics
# # -----------------------------------------------------------

# result = test_metrics.compute()
# writer.add_scalars(
#     f"Metrics/test-s{INPUT_SIZE}/{ID}_BV_E{ensemble}",
#     result,
# )
# logger.info(json.dumps({k: v.item() for k, v in result.items()}, indent=4))

# print("✔ Testing finished.")
# print(json.dumps({k: float(v.item()) for k, v in result.items()}, indent=4))
import os
import sys
import json
import shutil
import warnings
from pathlib import Path

import torch
import torchvision
from tqdm import tqdm

from models import *
from utils import (
    load_config,
    get_model_path,
    get_conf_name,
    print_config,
    mean_of_list_of_tensors,
)
from forward import ForwardSchedule
from log import get_logger
from argument import get_argparser, sync_config
from dataloader import get_dataloaders

warnings.filterwarnings("ignore")


# -----------------------------------------------------------
# Diffusion reverse
# -----------------------------------------------------------

@torch.no_grad()
def p_sample(forward_schedule, model, images, x, t, t_index):
    exs = forward_schedule.extract(t, x.shape)

    betas_t = exs["betas"]
    sqrt_one_minus_alphas_cumprod_t = exs["sqrt_one_minus_alphas_cumprod"]
    sqrt_recip_alphas_t = exs["sqrt_recip_alphas"]

    predicted_noise = model(x, images, t)

    model_mean = sqrt_recip_alphas_t * (
        x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
    )

    if t_index == 0:
        return model_mean

    noise = torch.randn_like(x)
    return model_mean + torch.sqrt(exs["posterior_variance"]) * noise


@torch.no_grad()
def p_sample_loop(forward_schedule, model, images, out_channels, desc=""):
    timesteps = forward_schedule.timesteps
    device = next(model.parameters()).device

    b = images.shape[0]
    shape = (b, out_channels, images.shape[2], images.shape[3])
    x = torch.randn(shape, device=device)

    result = []
    for i in tqdm(
        reversed(range(timesteps)),
        desc=desc or "sampling",
        total=timesteps,
        leave=False,
    ):
        x = p_sample(
            forward_schedule,
            model,
            images,
            x,
            torch.full((b,), i, device=device, dtype=torch.long),
            i,
        )
        result.append(x.detach().cpu())

    return result


@torch.no_grad()
def sample(forward_schedule, model, images, out_channels=1, desc=None):
    return p_sample_loop(forward_schedule, model, images, out_channels, desc)


# -----------------------------------------------------------
# Save ONLY final predicted masks into one folder
# -----------------------------------------------------------

def save_pred_only(preds, batch_ids, result_dir):
    """
    Save ONLY predicted mask.
    All masks saved in the same result_dir as <id>.png
    """
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    for pred, sid in zip(preds, batch_ids):

        # ---- convert sid to str safely ----
        if isinstance(sid, (list, tuple)):
            sid = sid[0]
        if isinstance(sid, torch.Tensor):
            sid = sid.item()
        sid = str(sid)

        # final output path: result_dir/id.png
        save_path = result_dir / f"{sid}.png"
        torchvision.utils.save_image(pred[0], save_path)


# -----------------------------------------------------------
# Main script
# -----------------------------------------------------------

argparser = get_argparser()
args = argparser.parse_args(sys.argv[1:])

# load config
config = load_config(args.config_file)
config = sync_config(config, args)

logger = get_logger(
    filename=f"{config['model']['name']}_test",
    dir=f"logs/{config['dataset']['name']}",
)
print_config(config, logger)

device = torch.device(config["run"]["device"])
ensemble = config["testing"]["ensemble"]
timesteps = config["diffusion"]["schedule"]["timesteps"]

# result directory
ID = get_conf_name(config)
if config["testing"]["result_imgs"]["save"]:
    result_dir = Path(config["testing"]["result_imgs"]["dir"]) / ID
    if result_dir.exists():
        shutil.rmtree(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
else:
    result_dir = None


# dataloader
forward_schedule = ForwardSchedule(**config["diffusion"]["schedule"])
te_dataloader = get_dataloaders(config, "te")

# build model
Net = globals()[config["model"]["class"]]
model = Net(**config["model"]["params"]).to(device)


# load EMA or normal weights
from ema_pytorch import EMA
if config["training"]["ema"]["use"]:
    ema = EMA(model=model, **config["training"]["ema"]["params"]).to(device)
else:
    ema = None

if config["testing"]["model_weigths"]["overload"]:
    model_path = config["testing"]["model_weigths"]["file_path"]
else:
    model_path = get_model_path(name=ID, dir=config["model"]["save_dir"])

ckpt = torch.load(model_path, map_location="cpu")

if ema:
    ema.load_state_dict(ckpt["ema"])
    model = ema.ema_model
else:
    model.load_state_dict(ckpt["model"])

model.to(device).eval()
torch.cuda.empty_cache()


# -----------------------------------------------------------
# Testing WITHOUT metrics
# -----------------------------------------------------------

for step, batch in tqdm(
    enumerate(te_dataloader),
    desc=f"Predicting {config['model']['name']}",
    total=len(te_dataloader),
):

    batch_imgs = batch["image"].to(device)
    batch_ids = batch["id"]

    samples_list = []

    # ensemble sampling
    for en in range(ensemble):
        samples = sample(
            forward_schedule,
            model,
            images=batch_imgs,
            out_channels=1,
            desc=f"Ensemble {en+1}/{ensemble}",
        )
        samples_list.append(samples[-1][:, :1].to(device))

    preds = mean_of_list_of_tensors(samples_list)

    # save output
    if result_dir is not None:
        save_pred_only(preds, batch_ids, result_dir)


print("\n✔ Prediction finished. All pd masks saved in:")
print(result_dir)
print()

