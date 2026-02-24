import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

from models.model import RakutenModel

class TextRakuten(RakutenModel):
    def __init__(self, model_name="RF_Text"):
        super().__init__(model_name)
        self.vectorizer = TfidfVectorizer(stop_words='french', max_features=5000)
        self.model = RandomForestClassifier()

    def preprocess(self, data, is_training=False):
        """Nettoie et vectorise le texte."""
        if is_training:
            return self.vectorizer.fit_transform(data)
        else:
            return self.vectorizer.transform(data)

    def save(self, path):
        joblib.dump({'model': self.model, 'vectorizer': self.vectorizer}, path)
        print(f"💾 Modèle texte et vectoriseur sauvegardés dans {path}")