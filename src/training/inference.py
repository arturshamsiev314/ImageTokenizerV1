import safetensors.torch
import torch
from hydra.utils import instantiate
from matplotlib import pyplot as plt
from omegaconf import DictConfig
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2

from src.data.data_utils import render_brushstroke_tokens, BrushstrokeTokenizer
from src.utils.model import get_device


def run_inference(image_encoder: nn.Module, tokenizer: nn.Module, brushstroke_tokenizer: BrushstrokeTokenizer, cfg: DictConfig) -> None:
    image_encoder_path = f"models/tokenizer_img_encoder_{cfg.training.model_version}/model.safetensors"
    image_tokenizer_path = f"models/tokenizer_auto_{cfg.training.model_version}/model.safetensors"
    safetensors.torch.load_model(image_encoder, image_encoder_path)
    safetensors.torch.load_model(tokenizer, image_tokenizer_path)


    dataset_transforms = v2.Compose([v2.Resize(cfg.canvas_size), v2.ToTensor()])
    validation_dataset = instantiate(cfg.validation_dataset, transform=dataset_transforms)

    sample_images, _ = next(iter(torch.utils.data.DataLoader(dataset=validation_dataset, batch_size=5)))

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_encoder.to(DEVICE)
    tokenizer.to(DEVICE)
    cb = sample_images.to(DEVICE)
    img, _ = reconstruct_image_batch(cb, 120 * 7 - 1, image_encoder, tokenizer, brushstroke_tokenizer)

    plt.imshow(img.cpu().permute(1, 2, 0))
    plt.axis('off')
    plt.show()


def reconstruct_image_batch(source_images: torch.Tensor, num_tokens: int, encoder: nn.Module, predictor: nn.Module, brushstroke_tokenizer: BrushstrokeTokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Function takes batch of images and runs them through encoder+predictor models pipeline to predict token sequence.
    This token sequence is then transformed into brushstrokes that are rendered on canvas to produce reconstructed image.
    :param source_images: Batch of images to reconstruct
    :param num_tokens:
    :param encoder:
    :param predictor:
    :param brushstroke_tokenizer:
    :return: Grid of images (source_images on the upper row and reconstructed images on the lower row), batch of reconstructed images
    """
    encoder.eval()
    predictor.eval()

    image_sep_token = torch.tensor(brushstroke_tokenizer.get_separator_token(), dtype=torch.long, device=get_device(encoder)).reshape(1,
                                                                                                                1).expand(
        source_images.shape[0], -1, )

    with torch.no_grad():
        encoded_images = encoder(source_images)

    temperature = 0.9
    k = 5

    in_tokens = image_sep_token
    while in_tokens.size(1) < num_tokens + 1:
        pred = predictor(encoded_images, in_tokens)  # Returns logits of shape (B, L, C)

        logits = pred[:, -1, :].detach()  # (B, vocab_size)

        # Apply temperature scaling (if temp > 0)
        if temperature > 0:
            scaled_logits = logits / temperature
        else:  # Greedy sampling when temperature <= 0
            next_token = torch.argmax(logits, dim=-1, keepdim=True)

        if temperature > 0:
            # Clamp k to valid range [1, vocab_size]
            k_clamped = max(1, min(k, logits.size(-1)))

            # Create a mask to keep only top-k logits
            topk_vals, topk_indices = torch.topk(scaled_logits, k_clamped, dim=-1)
            filtered_logits = torch.full_like(scaled_logits, float('-inf'))
            filtered_logits.scatter_(dim=-1, index=topk_indices, src=topk_vals)

            # Sample from filtered distribution
            probs = F.softmax(filtered_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        # Append sampled token to input sequence
        in_tokens = torch.cat([in_tokens, next_token], dim=1)
    in_tokens = in_tokens[:, 1:]

    recon_image = render_brushstroke_tokens(in_tokens, brushstroke_tokenizer).to(get_device(encoder))
    sample_row = torch.cat(source_images.unbind(0), dim=2)
    recon_row = torch.cat(recon_image.unbind(0), dim=2)

    encoder.train()
    predictor.train()

    return torch.cat([sample_row, recon_row], dim=1), recon_image
