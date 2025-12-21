import torch
import os
from src.model import MyLLM
from src.utils import get_batch

# -- HYPERPARAMETRES D'ENTRAINEMENT --
batch_size = 32      # Nombre d'exemples par itération
block_size = 128     # Longueur maximale d'une séquence  
max_iters = 8000     # Nombre d'itérations d'entraînement (augmenté pour plus d'apprentissage)
eval_interval = 400  # Fréquence d'évaluation du modèle
learning_rate = 1e-4 # Taux d'apprentissage (réduit pour plus de stabilité)

# Configuration intelligente du device
def get_device():
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"🚀 Utilisation de CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = 'mps'
        print("🍎 Utilisation de MPS (GPU Apple)")
    else:
        device = 'cpu'
        print("💻 Utilisation du CPU (plus lent mais ça marche)")
    return device

device = get_device()

@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_iters=200):
    """Evalue la performance du modèle sur les données d'entraînement et de validation"""
    out = {}
    model.eval()
    for split_name, split_data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split_data, block_size, batch_size, device)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split_name] = losses.mean()
    model.train()
    return out

def train_model(model, data_tensor):
    """Boucle d'entraînement principale"""
    #1. Séparation des données (90% entraînement, 10% validation)
    n = int(0.9 * len(data_tensor))
    train_data = data_tensor[:n]
    val_data = data_tensor[n:]

    #2. Configuration de l'optimiseur (AdamW est le strandard)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"🔥 Début de l'entrainement sur {device}...")

    for iter in range(max_iters):
        # Evaluation périodique
        if iter % eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, eval_iters=50)  # Réduit pour CPU
            print(f"Etape {iter}: loss entraînement {losses['train']:.4f}, loss validation {losses['val']:.4f}")

        # Récupération d'un batch de données
        xb, yb = get_batch(train_data, block_size, batch_size, device)

        # Calcul de l'erreur (loss)
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    #3. Sauvegarde du cerveau final
    if not os.path.exists('weights'):
        os.makedirs('weights')
    torch.save(model.state_dict(), 'weights/model_final.pth')
    print("💾 Cerveau sauvegardé dans weights/model_final.pth")