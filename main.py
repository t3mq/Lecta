import torch
from src.model import MyLLM
from src.tokenizer import SimpleTokenizer
from src.utils import extract_text_from_pdf, get_batch
from src.train import train_model

# -- Configuration --
device = 'cuda' if torch.cuda.is_available() else 'cpu'
PDF = "data/raw/large_training_document.txt"
MODEL_WEIGHTS = "weights/model_final.pth"

def main():
    print(f"🚀 Démarrage de Lecta sur : {device}")

    #1. Extraction du texte des fichiers
    print("📄 Chargement de tous les documents...")
    files = [
        "data/raw/large_training_document.txt",
        "data/raw/programming_guide.txt", 
        "data/raw/science_encyclopedia.txt",
        "data/raw/test_document.txt"
    ]
    
    raw_text = ""
    for file_path in files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                raw_text += content + "\n\n--- NOUVEAU DOCUMENT ---\n\n"
                print(f"✅ Chargé : {file_path} ({len(content)} caractères)")
        except FileNotFoundError:
            print(f"⚠️  Fichier non trouvé : {file_path}")
    
    print(f"📊 Texte total : {len(raw_text)} caractères")

    #2. Initialisation du tokenizer
    tokenizer = SimpleTokenizer(raw_text)
    vocab_size = tokenizer.vocab_size
    print(f"🔤 Texte chargé. Taille du vocabulaire : {vocab_size}")

    #3. Chargement du modèle 
    model = MyLLM(vocab_size).to(device)

    # Tentative de chargement des poids s'ils existent
    try:
        model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
        print("🧠 Cerveau chargé avec succès !")
    except:
        print("⚠️ Aucun cerveau trouvé. Il faut d'abord entraîner le modèle.")
        # Convertir le texte en tensor pour l'entraînement
        data = torch.tensor(tokenizer.encode(raw_text), dtype=torch.long)
        train_model(model, data)

    #4. Phase d'analyse : Demander un résumé
    # On "encode" une consigne pour l'IA
    instruction = "Résumé de ce document : "
    context_tokens = tokenizer.encode(instruction)
    x = torch.tensor([context_tokens], dtype=torch.long, device=device)

    #5. Génération (Inférence)
    print("\n--- ANALYSE ET RÉSUMÉ DU DOCUMENT ---\n")
    model.eval()
    with torch.no_grad():
        #L'IA génère les 500 prochains caractères
        generated_tokens = model.generate(x, max_new_tokens=500)[0].tolist()
        print(tokenizer.decode(generated_tokens))

if __name__ == "__main__":
    main()