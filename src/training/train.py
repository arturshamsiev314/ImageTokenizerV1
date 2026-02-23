import gc
import random

import torch
from omegaconf import DictConfig
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from torchvision.transforms import v2

from src.data.data_utils import generate_canvas_batch, Brushstroke, BrushstrokeTokenizer
from src.model.image_encoder import ImageEncoderVit
from src.model.image_tokenizer import TokenizerModel
from src.training.inference import reconstruct_image
from src.utils.persistent import save_checkpoint


def run_training(cfg: DictConfig, canvas_size: int, image_encoder: ImageEncoderVit, tokenizer_model: TokenizerModel, brushstroke_tokenizer: BrushstrokeTokenizer):
    BATCH_SIZE = cfg.batch_size
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.seed_torch)
    random.seed(cfg.seed_random)

    image_encoder.to(DEVICE)
    tokenizer_model.to(DEVICE)

    image_encoder_optimizer = torch.optim.AdamW(image_encoder.parameters(), lr=cfg.encoder_learning_rate)
    tokenizer_model_optimizer = torch.optim.AdamW(tokenizer_model.parameters(), lr=cfg.tokenizer_learning_rate)

    writer = SummaryWriter(f"runs/vit_tokenizer/{cfg.model_version}")
    hat_dataset = ImageFolder(cfg.image_dataset, transform=v2.Compose([
        v2.Resize(canvas_size),
        v2.ToTensor(),
    ]))

    sample_images, _ = next(iter(torch.utils.data.DataLoader(dataset=hat_dataset, batch_size=35)))
    # sample_images, sample_tokens = generate_canvas_batch(4, 5)
    sample_images = sample_images[-5:].to(DEVICE)
    for epoch in tqdm(iterable=range(cfg.number_epochs)):
        num_brushstrokes = random.randint(cfg.min_brushstrokes, cfg.max_brushstrokes)
        epoch_loss = 0.0
        for _ in range(cfg.samples_per_epoch // BATCH_SIZE):
            images, tokens = generate_canvas_batch(BATCH_SIZE, num_brushstrokes, brushstroke_tokenizer)
            images = images.to(DEVICE)
            tokens = tokens.to(DEVICE)

            image_tokens = image_encoder(images)  # (B, iL, C)

            # Separates image tokens from 'text' tokens
            image_sep_token = torch.tensor(brushstroke_tokenizer.get_separator_token(), dtype=torch.long, device=DEVICE).reshape(1, 1).expand(
                BATCH_SIZE, -1, )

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
                    image_sep_token = torch.tensor(brushstroke_tokenizer.get_separator_token(), dtype=torch.long, device=DEVICE).reshape(1, 1
                                                                                                                   ).expand(
                        BATCH_SIZE, -1, )
                    input_tokens = torch.cat((image_sep_token, tokens[:, :-1]), dim=1)
                    predicted_logits = tokenizer_model(image_tokens, input_tokens).transpose(1, 2)

                    loss = F.cross_entropy(predicted_logits, tokens)
                    val_epoch_loss += loss.item()
            writer.add_scalar("Validation epoch loss", val_epoch_loss * 10 / cfg.samples_per_epoch, epoch)
        writer.add_scalar("Epoch loss", epoch_loss / cfg.samples_per_epoch, epoch)
        if epoch % cfg.save_every_epoch == 0:
            save_checkpoint(image_encoder, None, image_encoder_optimizer, epoch, f"models/tokenizer_img_encoder_{cfg.model_version}")
            save_checkpoint(tokenizer_model, None, tokenizer_model_optimizer, epoch, f"models/tokenizer_auto_{cfg.model_version}")
            row_compare_img, recon_image = reconstruct_image(sample_images, 120 * 7 - 1, image_encoder, tokenizer_model, brushstroke_tokenizer)
            writer.add_image("Sample", row_compare_img, epoch)
            writer.add_scalar("Validation image (MSE loss)", F.mse_loss(recon_image, sample_images, reduction='sum'), epoch)

        if epoch % 50 == 0:
            torch.cuda.empty_cache()
            gc.collect()
