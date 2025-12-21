import torch

class SimpleTokenizer:
    def __init__(self, text):
        # On récupère tous les caractères uniques présents dans le texte
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)

        # Création des tables de correspondance
        # stoi : string to interger (ex: 'a' -> 12)
        self.stoi = { ch:i for i,ch in enumerate(self.chars) }
        # itos : integer to string (ex: 12 -> 'a')
        self.itos = { i:ch for i,ch in enumerate(self.chars) }

    def encode(self, text):
        """Transforme une chaîne de caractères en une liste de vecteurs"""
        # On génère les caractères inconnus (si tu testes un mot pas présent dans le PDF)
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, l):
        """Transforme une liste de nombres en texte lisible"""
        return ''.join([self.itos.get(i, '?') for i in l])
    
    def save(self, path):
        """Sauvegarde le vocabulaire pour plus tard"""
        torch.save({'chars': self.chars}, path)
    
    @classmethod
    def load(cls, path):
        """Recharge un tokenizer sauvegardé"""
        data = torch.load(path)
        return cls("".join(data['chars']))
    