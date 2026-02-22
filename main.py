import hydra

from omegaconf import DictConfig

from src.data.data_utils import Brushstroke
from src.model.image_encoder import ImageEncoderVit
from src.model.image_tokenizer import TokenizerModel
from src.training.inference import run_inference
from src.training.train import run_training


@hydra.main(config_path="conf", config_name="default", version_base=None)
def main(cfg: DictConfig) -> None:
    image_encoder = ImageEncoderVit(
        cfg.encoder_model.embedding_dims,
        num_layers=cfg.encoder_model.num_layers,
        patch_size=2,
    )
    tokenizer_model = TokenizerModel(
        cfg.tokenizer_model.embedding_dims,
        vocab_length=Brushstroke.SEPARATOR + 2,
        num_layers=cfg.tokenizer_model.num_layers,
    )

    if cfg.mode == "training":
        run_training(cfg.training, image_encoder, tokenizer_model)
    elif cfg.mode == "inference":
        run_inference(
            image_encoder=image_encoder,
            tokenizer=tokenizer_model,
            cfg=cfg,
        )
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")


if __name__ == "__main__":
    main()
