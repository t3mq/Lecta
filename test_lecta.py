#!/usr/bin/env python3
"""
Script de test simple pour Lecta
"""

import torch
import sys
import os

# Ajouter le répertoire src au chemin Python
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from model import MyLLM
from tokenizer import SimpleTokenizer

def test_lecta():
    print("🚀 Test de Lecta")
    
    # Configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # 1. Chargement du texte
    try:
        with open("data/raw/test_document.txt", 'r', encoding='utf-8') as f:
            raw_text = f.read()
        print(f"✅ Texte chargé ({len(raw_text)} caractères)")
    except Exception as e:
        print(f"❌ Erreur de chargement du texte: {e}")
        return
    
    # 2. Initialisation du tokenizer
    try:
        tokenizer = SimpleTokenizer(raw_text)
        vocab_size = tokenizer.vocab_size
        print(f"✅ Tokenizer initialisé (vocabulaire: {vocab_size} caractères)")
    except Exception as e:
        print(f"❌ Erreur tokenizer: {e}")
        return
    
    # 3. Création du modèle
    try:
        model = MyLLM(vocab_size).to(device)
        print(f"✅ Modèle créé")
        
        # Compter les paramètres
        total_params = sum(p.numel() for p in model.parameters())
        print(f"📊 Nombre de paramètres: {total_params:,}")
    except Exception as e:
        print(f"❌ Erreur modèle: {e}")
        return
    
    # 4. Test de génération avec modèle non-entraîné
    try:
        instruction = "Résumé: "
        context_tokens = tokenizer.encode(instruction)
        x = torch.tensor([context_tokens], dtype=torch.long, device=device)
        
        print("\n🤖 Génération de texte (modèle non-entraîné):")
        model.eval()
        with torch.no_grad():
            generated_tokens = model.generate(x, max_new_tokens=100)[0].tolist()
            generated_text = tokenizer.decode(generated_tokens)
            print(generated_text)
            
    except Exception as e:
        print(f"❌ Erreur génération: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n✅ Test terminé avec succès!")

if __name__ == "__main__":
    test_lecta()