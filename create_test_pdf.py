#!/usr/bin/env python3
"""
Script rapide pour créer un PDF de test pour Lecta
"""

def create_test_text_file():
    """Crée un fichier texte simple qui peut servir de test"""
    test_content = """
    Ceci est un document de test pour le modèle Lecta.
    
    Le projet Lecta est un modèle de langage simple conçu pour analyser des documents PDF.
    Il utilise une architecture Transformer basique avec les composants suivants :
    - Attention multi-têtes
    - Couches de normalisation
    - Réseaux feed-forward
    
    L'objectif est de pouvoir extraire le texte d'un PDF et de générer des résumés 
    intelligents du contenu. Ce modèle peut être entraîné sur différents types de 
    documents pour apprendre leurs patterns et structures.
    
    Voici quelques caractéristiques techniques :
    - Vocabulaire basé sur les caractères
    - Taille d'embedding : 384
    - Nombre de têtes d'attention : 6
    - Nombre de couches : 6
    - Taille de bloc : 256 tokens
    
    Ce document de test permettra de vérifier que l'extraction de texte fonctionne
    correctement et que le modèle peut traiter le contenu.
    """
    
    with open("/Users/t3mq/Documents/GitHub/Lecta/data/raw/test_document.txt", "w", encoding="utf-8") as f:
        f.write(test_content)
    
    print("📄 Document de test créé : data/raw/test_document.txt")

if __name__ == "__main__":
    create_test_text_file()