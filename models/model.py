from abc import ABC, abstractmethod

class RakutenModel(ABC):
    def __init__(self, model_name):
        self.model_name = model_name
        self.model = None

    @abstractmethod
    def preprocess(self, data):
        """Chaque classe fille devra définir sa propre logique de nettoyage"""
        pass

    def train(self, X_train, y_train):
        print(f"🚀 Entraînement du modèle {self.model_name}...")
        return self.model.fit(X_train, y_train)

    def save(self, path):
        print(f"💾 Modèle sauvegardé sous : {path}")