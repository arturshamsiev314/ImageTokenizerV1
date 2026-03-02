import gc
import logging
import random

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from torchvision.transforms import v2

from src.data.data_utils import generate_canvas_batch, Brushstroke, BrushstrokeTokenizer
from src.model.image_encoder import ImageEncoderVit
from src.model.image_tokenizer import TokenizerModel
from src.training.inference import reconstruct_image_batch
from src.utils.persistent import save_checkpoint, load_checkpoint, checkpoint_exists

log = logging.getLogger(__name__)


def run_training(cfg: DictConfig, canvas_size: int, image_encoder: ImageEncoderVit, tokenizer_model: TokenizerModel, brushstroke_tokenizer: BrushstrokeTokenizer) -> None:
    BATCH_SIZE = cfg.batch_size
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.seed_torch)
    random.seed(cfg.seed_random)

    image_encoder.to(DEVICE)
    tokenizer_model.to(DEVICE)

    image_encoder_optimizer = torch.optim.AdamW(image_encoder.parameters(), lr=cfg.encoder_learning_rate)
    tokenizer_model_optimizer = torch.optim.AdamW(tokenizer_model.parameters(), lr=cfg.tokenizer_learning_rate)

    encoder_dir = f"models/tokenizer_img_encoder_{cfg.model_version}"
    tokenizer_dir = f"models/tokenizer_auto_{cfg.model_version}"

    start_epoch = 0
    if cfg.resume_training and checkpoint_exists(encoder_dir) and checkpoint_exists(tokenizer_dir):
        encoder_epoch = load_checkpoint(image_encoder, image_encoder_optimizer, encoder_dir, device=str(DEVICE))
        tokenizer_epoch = load_checkpoint(tokenizer_model, tokenizer_model_optimizer, tokenizer_dir, device=str(DEVICE))
        start_epoch = max(encoder_epoch, tokenizer_epoch) + 1
        log.info(f"Resumed from checkpoint at epoch {start_epoch - 1}")

    if start_epoch >= cfg.number_epochs:
        log.info(f"Checkpoint epoch {start_epoch - 1} already meets target {cfg.number_epochs} epochs. Nothing to train.")
        return

    log.info(f"Training epochs {start_epoch} to {cfg.number_epochs - 1} on {DEVICE}")

    writer = SummaryWriter(f"runs/vit_tokenizer/{cfg.model_version}")

    dataset_transforms = v2.Compose([v2.Resize(canvas_size), v2.ToTensor()])
    validation_dataset = instantiate(cfg.validation_dataset, transform=dataset_transforms)

    sample_images, _ = next(iter(torch.utils.data.DataLoader(dataset=validation_dataset, batch_size=35)))
    sample_images = sample_images[-5:].to(DEVICE)
    for epoch in tqdm(iterable=range(start_epoch, cfg.number_epochs)):
        num_brushstrokes = random.randint(cfg.min_brushstrokes, cfg.max_brushstrokes)
        epoch_loss = 0.0
        for _ in range(cfg.samples_per_epoch // BATCH_SIZE):
            images, tokens = generate_canvas_batch(BATCH_SIZE, num_brushstrokes, brushstroke_tokenizer)
            images = images.to(DEVICE)
            tokens = tokens.to(DEVICE)

            image_tokens = image_encoder(images)  # (B, iL, C)

            # Separates image tokens from 'text' tokens
            image_sep_token = torch.tensor(brushstroke_tokenizer.get_separator_token(), dtype=torch.long, device=DEVICE)
            image_sep_token = image_sep_token.reshape(1, 1).expand(BATCH_SIZE, -1)

            input_tokens = torch.cat((image_sep_token, tokens[:, :-1]), dim=1)
            predicted_logits = tokenizer_model(image_tokens, input_tokens).transpose(1, 2)

            loss = F.cross_entropy(predicted_logits, tokens)
            epoch_loss += loss.item()

            image_encoder_optimizer.zero_grad()
            tokenizer_model_optimizer.zero_grad()
            loss.backward()
            image_encoder_optimizer.step()
            tokenizer_model_optimizer.step()
        # Validation:
        if cfg.validation:
            val_epoch_loss = 0.0
            for _ in range((cfg.samples_per_epoch // 10) // BATCH_SIZE):
                num_brushstrokes = random.randint(cfg.max_brushstrokes, cfg.max_brushstrokes * 2)
                images, tokens = generate_canvas_batch(BATCH_SIZE, num_brushstrokes, brushstroke_tokenizer)
                images = images.to(DEVICE)
                tokens = tokens.to(DEVICE)
                with (torch.no_grad()):
                    image_tokens = image_encoder(images)  # (B, iL, C)
                    image_sep_token = torch.as_tensor(brushstroke_tokenizer.get_separator_token(), dtype=torch.long, device=DEVICE)
                    image_sep_token = image_sep_token.reshape(1, 1).expand(BATCH_SIZE, -1)
                    input_tokens = torch.cat((image_sep_token, tokens[:, :-1]), dim=1)
                    predicted_logits = tokenizer_model(image_tokens, input_tokens).transpose(1, 2)

                    loss = F.cross_entropy(predicted_logits, tokens)
                    val_epoch_loss += loss.item()
            writer.add_scalar("Validation epoch loss", val_epoch_loss * 10 / cfg.samples_per_epoch, epoch)
        writer.add_scalar("Epoch loss", epoch_loss / cfg.samples_per_epoch, epoch)
        if epoch % cfg.save_every_epoch == 0:
            save_checkpoint(image_encoder, None, image_encoder_optimizer, epoch, encoder_dir)
            save_checkpoint(tokenizer_model, None, tokenizer_model_optimizer, epoch, tokenizer_dir)
            row_compare_img, recon_image = reconstruct_image_batch(sample_images, 120 * 7 - 1, image_encoder, tokenizer_model, brushstroke_tokenizer)
            writer.add_image("Sample", row_compare_img, epoch)
            writer.add_scalar("Validation image (MSE loss)", F.mse_loss(recon_image, sample_images, reduction='sum'), epoch)

        if epoch % 50 == 0:
            torch.cuda.empty_cache()
            gc.collect()
