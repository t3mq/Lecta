import torch
from pypdf import PdfReader

def extract_text_from_pdf(pdf_path):
    """Lit un PDF et retourne tout son texte dans une seule chaîne."""
    text = ""
    try: 
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            # On récupère le texte et on le nettoie un peu les espaces
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print(f"Erreur lors de la lecture du PDF : {e}")
    return text

def get_batch(data, block_size, batch_size, device):
    """
    Génère un petit échantillon de données (X) et leurs cibles (Y).
    X : Le morceau de texte que l'IA lit.
    Y : Le caractère suivant que l'IA doit devenir.
    """
    # On choisit des indices au hasard dans le texte
    ix = torch.randint(len(data) - block_size, (batch_size,))

    # On crée les séquences d'entrée (x) et les cibles (y)
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])

    # On envoie tout ça sur le processur (CPU ou GPU/CUDA)
    x, y = x.to(device), y.to(device)
    return x, y