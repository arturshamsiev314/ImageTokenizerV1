import os

import safetensors.torch
import torch

def save_checkpoint(model: torch.nn.Module, ema: object | None, optimizer: torch.optim.Optimizer, epoch: int, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)

    model_path = os.path.join(save_dir, 'model.safetensors')
    ema_model_path = os.path.join(save_dir, 'model_ema.safetensors')
    safetensors.torch.save_file(model.state_dict(), model_path)
    if ema is not None:
        safetensors.torch.save_file(ema.shadow, ema_model_path)

    torch.save({
        'optimizer_state_dict': optimizer.state_dict(),
        'model_path': model_path,
        'epoch': epoch,
    }, os.path.join(save_dir, 'optimizer.pt'))


def load_checkpoint(model: torch.nn.Module, ema: object, optimizer: torch.optim.Optimizer, save_dir: str, device: str = "cuda") -> int:
    model_path = os.path.join(save_dir, 'model.safetensors')
    ema_model_path = os.path.join(save_dir, 'model_ema.safetensors')
    optimizer_path = os.path.join(save_dir, 'optimizer.pt')

    saved_optimizer = torch.load(optimizer_path, device)
    model.load_state_dict(safetensors.torch.load_file(model_path, device))
    optimizer.load_state_dict(saved_optimizer['optimizer_state_dict'])
    ema.shadow = safetensors.torch.load_file(ema_model_path, device)

    return saved_optimizer['epoch']
