import torch
from src.Model.preprocessor import PreprocessorV3
from src.Model.equaliser import HistogramEqualisation, ClACHEEqualisation
from src.Model.ViT import VisionTransformer
from utils import path_builder

p = PreprocessorV3(path_builder("Examples/Images/Number_4.jpeg"),ClACHEEqualisation())

image_tensor = p.preprocess(20,28,45,255,erosion_itr=1)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ckpt = torch.load(path_builder("src/Model/checkpoints/ViT_v1_10.pt"), map_location=device)
config = ckpt["config"]

model = VisionTransformer(
    img_size=config["img_size"], patch_size=config["patch_size"],
    in_channels=config["in_channels"], embed_dim=config["embed_dim"],
    num_heads=config["num_heads"], depth=config["depth"],
    mlp_dim=config["mlp_dims"], num_classes=config["num_classes"],
).to(device)

model.load_state_dict(ckpt["model_state"])

if image_tensor.ndim == 3:
    image_tensor = image_tensor.unsqueeze(0)
with torch.no_grad():
    probs = torch.softmax(model(image_tensor.to(device)), dim=1)[0]
    print(f"prediction: {probs.argmax().item()}",
          f"\nconfidence:{probs.max().item()*100:.2f}%")


