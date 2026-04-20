import torch
import torch.nn as nn
import numpy as np

text_data = "Hello world"
chars = sorted(list(set(text_data)))
char_to_int = {c: i for i, c in enumerate(chars)}
int_to_char = {i: c for i, c in enumerate(chars)}
vocab_size = len(chars)

def encode_text(text):
    tensor = torch.zeros(len(text), vocab_size)
    for i, char in enumerate(text):
        tensor[i][char_to_int[char]] = 1
    return tensor

#Neural Network
class TextAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(TextAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

#Params
input_tensor = encode_text(text_data)
model = TextAutoencoder(input_dim=vocab_size, hidden_dim=8) # 8 is our "compressed" size
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


for epoch in range(1000):
    output = model(input_tensor)
    loss = criterion(output, input_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("Epoch: ",epoch,end=" ")
    print("Loss: ",loss.item())
    torch.save(model,'Neural_cmp_mdl.pth')
#Test
with torch.no_grad():
    prediction = model(input_tensor)
    decoded_text = ""
    for vec in prediction:
        char_idx = torch.argmax(vec).item()
        decoded_text += int_to_char[char_idx]

print(f"\nOriginal:  {text_data}")
print("\nRaw encoded data:",model(input_tensor))
print(f"Decoded:   {decoded_text}")
