from typing import Protocol
from src.Model.preprocessor import Preprocessor
import torch
from utils import path_builder
from src.Model.ViT import VisionTransformer


class Classifier(Protocol):
    def predict(self): pass


class ClassifierV1(Classifier):
    def __init__(self, ckpt_path, preprocessor: Preprocessor):
        self.preprocessor = preprocessor
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt = torch.load(path_builder(ckpt_path), map_location=self.device)
        self.model_config = self.ckpt["config"]
        self.model = VisionTransformer(
            img_size=self.model_config["img_size"], patch_size=self.model_config["patch_size"],
            in_channels=self.model_config["in_channels"], embed_dim=self.model_config["embed_dim"],
            num_heads=self.model_config["num_heads"], depth=self.model_config["depth"],
            mlp_dim=self.model_config["mlp_dims"], num_classes=self.model_config["num_classes"],
        ).to(self.device)
        self.model.load_state_dict(self.ckpt["model_state"])

    def predict(self):
        image_tensor = self.preprocessor.preprocess()
        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze_(0)

        with torch.no_grad():
            probs = torch.softmax(self.model(image_tensor.to(self.device)), dim=1)[0]

        return probs.argmax().item(), probs.max().item() * 100


