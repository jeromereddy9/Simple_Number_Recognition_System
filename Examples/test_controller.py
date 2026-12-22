from src.Controller.controller import get_prediction
from utils import path_builder

image_path = path_builder("Examples/Images/Number_7.png")
ckpt_path = path_builder("src/Model/checkpoints/ViT_v1_10.pt")


prediction = get_prediction(image_path,ckpt_path)
print(prediction)