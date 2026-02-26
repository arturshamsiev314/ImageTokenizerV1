import hydra

from omegaconf import DictConfig

from src.data.data_utils import Brushstroke, BrushstrokeTokenizer
from src.model.image_encoder import ImageEncoderVit
from src.model.image_tokenizer import TokenizerModel
from src.training.inference import run_inference
from src.training.train import run_training


@hydra.main(config_path="conf", config_name="default", version_base=None)
def main(cfg: DictConfig) -> None:
    brushstroke_tokenizer = BrushstrokeTokenizer(
        canvas_size=cfg.canvas_size,
        max_brush_width=cfg.max_brush_width,
        max_brush_length=cfg.max_brush_length,
        num_brush_angles=cfg.num_brush_angles
    )

    image_encoder = ImageEncoderVit(
        cfg.encoder_model.embedding_dims,
        num_layers=cfg.encoder_model.num_layers,
        dims_per_head=cfg.encoder_model.dims_per_head,
        patch_size=2,
    )
    tokenizer_model = TokenizerModel(
        cfg.tokenizer_model.embedding_dims,
        # additional token that separates image data and brushstroke data
        vocab_length=brushstroke_tokenizer.get_total_number_of_brush_tokens() + 1,
        num_layers=cfg.tokenizer_model.num_layers,
        dims_per_head=cfg.tokenizer_model.dims_per_head,
    )

    if cfg.mode == "training":
        run_training(cfg.training, cfg.canvas_size, image_encoder, tokenizer_model, brushstroke_tokenizer)
    elif cfg.mode == "inference":
        run_inference(
            image_encoder=image_encoder,
            tokenizer=tokenizer_model,
            brushstroke_tokenizer=brushstroke_tokenizer,
            cfg=cfg,
        )
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")


if __name__ == "__main__":
    main()
