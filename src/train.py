import torch
from .model import get_unet, get_loss_function

def train_model(data_dir: str, epochs: int = 50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_unet().to(device)
    loss_function = get_loss_function()
    optimizer = torch.optim.Adam(model.parameters(), 1e-4)
    
    for epoch in range(epochs):
        print(f"--- Epoch {epoch+1}/{epochs} ---")
        model.train()
        epoch_loss = 0
        step = 0

        # for batch_data in train_loader:
        #     step += 1
        #     inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
        #     
        #     optimizer.zero_grad()
        #     outputs = model(inputs)
        #     loss = loss_function(outputs, labels)
        #     loss.backward()
        #     optimizer.step()
        #     
        #     epoch_loss += loss.item()
        
        # print(f"Loss moyenne: {epoch_loss/step}")
        
    print("Entraînement terminé (point de départ).")