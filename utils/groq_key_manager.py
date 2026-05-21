# utils/groq_key_manager.py
import os
from dotenv import load_dotenv

load_dotenv()

class GroqKeyManager:
    def __init__(self):
        self.keys = []
        i = 1
        while True:
            key = os.environ.get(f"GROQ_API_KEY_{i}")
            if not key:
                break
            self.keys.append(key)
            i += 1

        # Fallback : clé simple GROQ_API_KEY
        if not self.keys:
            single = os.environ.get("GROQ_API_KEY")
            if single:
                self.keys.append(single)

        if not self.keys:
            raise ValueError("Aucune GROQ_API_KEY trouvée dans .env")

        self.current_index = 0
        print(f"GroqKeyManager : {len(self.keys)} clé(s) disponible(s)")

    def get_current_key(self):
        return self.keys[self.current_index]

    def rotate(self):
        self.current_index = (self.current_index + 1) % len(self.keys)
        print(f"Rotation vers clé #{self.current_index + 1}")

    def get_working_key(self):
        """Tourne sur toutes les clés jusqu'à en trouver une qui marche"""
        for _ in range(len(self.keys)):
            yield self.keys[self.current_index]
            self.rotate()

# Instance globale partagée par tout le projet
key_manager = GroqKeyManager()