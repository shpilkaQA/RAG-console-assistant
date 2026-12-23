"""
Локальные эмбеддинги на базе sentence-transformers.

Альтернатива GigaChat /embeddings: считает векторы на своей машине,
без обращения к API и без оплаты. Мультиязычные модели подобраны
под русскоязычные документы.
"""

import os
from typing import List, Optional

# Модели по умолчанию: мультиязычные, хорошо работают с русским языком
DEFAULT_LOCAL_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class LocalEmbedder:
    """Локальный генератор эмбеддингов (sentence-transformers)."""
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Инициализация загрузчика моделей.
        
        Модель не грузится до первого обращения — это дорого по времени,
        поэтому откладывается до реального вызова encode().
        
        Args:
            model_name: имя модели sentence-transformers
                        (по умолчанию из EMBEDDING_MODEL, иначе DEFAULT_LOCAL_MODEL)
        """
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_LOCAL_MODEL)
        self._model = None
    
    def _get_model(self):
        """Ленивая загрузка модели sentence-transformers."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            
            print(f"Загрузка локальной модели эмбеддингов: {self.model_name}")
            print("(первый запуск скачивает веса из интернета)")
            self._model = SentenceTransformer(self.model_name)
            print("Модель загружена")
        
        return self._model
    
    def encode(self, texts: List[str]) -> List[List[float]]:
        """
        Векторизация списка текстов.
        
        Args:
            texts: список текстов
            
        Returns:
            список векторов (fixed size зависит от модели)
        """
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]
    
    @property
    def dimension(self) -> Optional[int]:
        """Размерность векторов (доступна только после загрузки модели)."""
        if self._model is None:
            return None
        return self._model.get_sentence_embedding_dimension()