from pathlib import Path
import torch
from src.Model.ViT import VisionTransformer
from src.Data.Data_Preparation import ImageSet
from torch.utils.data import DataLoader
from utils import path_builder

Path("./checkpoints").mkdir(exist_ok=True)

config = {
    "img_size": 28, "patch_size": 4, "in_channels": 1,
    "embed_dim": 256, "num_heads": 8, "depth": 4, "mlp_dims": 512,
    "num_classes": 10,
    "preprocessor": "v2", "strategy": "CLAHE",
    "clip_limit": 2.0, "tile_grid": (8, 8),
    "polarity": "dark_on_light",
}

train_data =  torch.load(path_builder('src/Data/dataset_cache/mnist_train_clache.pth'),weights_only=False)
test_data =  torch.load(path_builder('src/Data/dataset_cache/mnist_test_clache.pth'),weights_only=False)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VisionTransformer().to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for inputs, labels in loader:
        x, y = inputs.to(device), labels.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return (correct / total)


def train(epoch, checkpoint_path=None,save=False):
    model_info = {}
    print("Training Started...")
    best_val_acc = 0
    for i in range(epoch):
        model.train()
        total_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        eval_acc = evaluate(model, test_loader, device)
        if eval_acc > best_val_acc:
            best_val_acc = eval_acc
            model_info = {
                "model_state": model.state_dict(),
                "config": config,
                "best_val_acc": best_val_acc,
                "epoch": i+1
            }

        print(f"Epoch [{i+1}/{epoch}] | Train loss: {total_loss / len(train_loader):.3f} | val acc: {eval_acc:.3f}")
    if save and checkpoint_path is not None:
        torch.save(model_info,checkpoint_path)
        print("Model saved")

    print("Training Completed.")


model_path = Path("./checkpoints/ViT_v1_100.pt")
train(100,model_path,True)
