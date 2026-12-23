"""
Клиент для работы с GigaChat API от Сбера.
Управляет авторизацией и запросами к API.
"""

import requests
import urllib3
import os
import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import json

# Сбер отдаёт сертификат, который не проходит стандартную проверку (verify=False),
# поэтому предупреждение urllib3 об этом отключаем — иначе оно засоряет вывод.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class GigaChatClient:
    """Клиент для работы с GigaChat API."""
    
    def __init__(self, auth_key: str = None, rq_uid: str = None, client_id: str = None):
        """
        Инициализация GigaChat клиента.
        
        Args:
            auth_key: ключ авторизации (Basic token)
            rq_uid: уникальный идентификатор запроса (по умолчанию — client_id или UUID)
            client_id: идентификатор клиента GigaChat (из .env: GIGACHAT_CLIENT_ID)
        """
        self.auth_key = auth_key or os.getenv("GIGACHAT_AUTH_KEY")
        self.client_id = client_id or os.getenv("GIGACHAT_CLIENT_ID")
        self.rq_uid = rq_uid or self.client_id
        
        if not self.auth_key:
            raise ValueError("GIGACHAT_AUTH_KEY не установлен")
        
        self.oauth_url = os.getenv(
            "GIGACHAT_OAUTH_URL",
            "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
        )
        # Основной хост API. Legacy-хост https://gigachat.devices.sberbank.ru/api/v1
        # выводится из использования — задаётся через GIGACHAT_API_URL при необходимости.
        self.api_url = os.getenv("GIGACHAT_API_URL", "https://api.giga.chat/v1")
        
        self.access_token = None
        self.token_expires_at = None
        # Флаг: embeddings API недоступен (например, 402 — тариф без /embeddings).
        # Повторные запросы не делаем, сразу используем fallback.
        self._embeddings_unavailable = False
        
        # Получаем токен при инициализации
        self._refresh_token()
    
    @staticmethod
    def _error_detail(response) -> str:
        """Извлечение текста ошибки из ответа сервера."""
        try:
            payload = response.json()
        except ValueError:
            return response.text.strip()[:300]
        
        if isinstance(payload, dict):
            # GigaChat отдаёт {"message": "...", "status": ...} или {"detail": "..."}
            for key in ("message", "detail", "error"):
                if key in payload:
                    value = payload[key]
                    if isinstance(value, dict):
                        value = value.get("message", value)
                    return str(value)
        return str(payload)[:300]
    
    def _check_response(self, response):
        """Проверка ответа сервера с понятным сообщением об ошибке."""
        if response.status_code >= 400:
            raise Exception(
                f"HTTP {response.status_code}: {self._error_detail(response)}"
            )
    
    def _refresh_token(self):
        """Получение нового access token."""
        payload = {'scope': 'GIGACHAT_API_PERS'}
        rq_uid = self.rq_uid or str(uuid.uuid4())
        headers = {
            'Content-Type': 'application/x-www-form-urlencoded',
            'Accept': 'application/json',
            'RqUID': rq_uid,
            'Authorization': f'Basic {self.auth_key}'
        }
        
        try:
            response = requests.post(
                self.oauth_url,
                headers=headers,
                data=payload,
                verify=False  # Для работы с сертификатом Сбера
            )
            self._check_response(response)
            
            data = response.json()
            self.access_token = data['access_token']
            # Токен действует 30 минут, обновляем за 1 минуту до истечения
            self.token_expires_at = datetime.now() + timedelta(minutes=29)
            
            print("✓ GigaChat access token получен")
            
        except Exception as e:
            raise Exception(f"Ошибка получения access token: {e}")
    
    def _ensure_token_valid(self):
        """Проверка валидности токена и обновление при необходимости."""
        if not self.access_token or datetime.now() >= self.token_expires_at:
            print("⟳ Обновление access token...")
            self._refresh_token()
    
    def _get_headers(self) -> Dict[str, str]:
        """Получение заголовков для запросов."""
        self._ensure_token_valid()
        return {
            'Accept': 'application/json',
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.access_token}'
        }
    
    def chat_completion(self, messages: List[Dict[str, str]], 
                       model: str = None,
                       temperature: float = 0.3,
                       max_tokens: int = 500) -> str:
        """
        Отправка запроса к чат-модели GigaChat.
        
        Args:
            messages: список сообщений в формате [{"role": "user", "content": "..."}]
            model: название модели (по умолчанию из GIGACHAT_MODEL, иначе GigaChat-2)
            temperature: температура генерации
            max_tokens: максимальное количество токенов в ответе
            
        Returns:
            текст ответа от модели
        """
        model = model or os.getenv("GIGACHAT_MODEL", "GigaChat-2")
        url = f"{self.api_url}/chat/completions"
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            response = requests.post(
                url,
                headers=self._get_headers(),
                json=payload,
                verify=False
            )
            self._check_response(response)
            
            data = response.json()
            return data['choices'][0]['message']['content']
            
        except Exception as e:
            raise Exception(f"Ошибка запроса к GigaChat: {e}")
    
    def get_embeddings(self, texts: List[str], model: str = None) -> Optional[List[List[float]]]:
        """
        Получение векторных представлений текстов через GigaChat API.
        
        Args:
            texts: список текстов для векторизации
            model: модель для embeddings (по умолчанию из GIGACHAT_EMBEDDING_MODEL)
            
        Returns:
            список векторов, либо None, если эндпоинт /embeddings недоступен
            (в этом случае вызывающий код должен переключиться на другой источник)
        """
        model = model or os.getenv("GIGACHAT_EMBEDDING_MODEL", "Embeddings")
        
        # Повторные запросы не делаем: недоступность уже известна
        if self._embeddings_unavailable:
            return None
        
        url = f"{self.api_url}/embeddings"
        
        payload = {
            "model": model,
            "input": texts
        }
        
        try:
            response = requests.post(
                url,
                headers=self._get_headers(),
                json=payload,
                verify=False
            )
            self._check_response(response)
            
            data = response.json()
            return [item['embedding'] for item in data['data']]
            
        except Exception as e:
            # Эндпоинт /embeddings недоступен (частый случай — 402: тариф не включает embeddings).
            # Запоминаем это, чтобы не повторять заведомо неуспешный запрос на каждый чанк.
            self._embeddings_unavailable = True
            print(f"⚠️  GigaChat /embeddings недоступен: {e}")
            if "402" in str(e):
                print("   Причина: тариф GigaChat не включает эндпоинт /embeddings (402 Payment Required).")
            return None
    
    def get_models(self) -> List[Dict[str, Any]]:
        """
        Получение списка доступных моделей.
        
        Returns:
            список моделей
        """
        url = f"{self.api_url}/models"
        
        try:
            response = requests.get(
                url,
                headers=self._get_headers(),
                verify=False
            )
            self._check_response(response)
            
            data = response.json()
            return data.get('data', [])
            
        except Exception as e:
            print(f"Ошибка получения списка моделей: {e}")
            return []


if __name__ == "__main__":
    # Тестирование клиента
    import sys
    from pathlib import Path
    from dotenv import load_dotenv
    
    # Загружаем .env
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        load_dotenv(env_path)
    
    try:
        client = GigaChatClient()
        
        # Тест получения моделей
        print("\n=== Доступные модели ===")
        models = client.get_models()
        for model in models:
            print(f"- {model.get('id', 'unknown')}")
        
        # Тест чата
        print("\n=== Тест чата ===")
        response = client.chat_completion(
            messages=[
                {"role": "user", "content": "Что такое машинное обучение? Ответь кратко."}
            ]
        )
        print(f"Ответ: {response}")
        
        # Тест embeddings
        print("\n=== Тест embeddings ===")
        embeddings = client.get_embeddings(["Тестовый текст"])
        if embeddings is None:
            print("Эндпоинт /embeddings недоступен (нужен соответствующий тариф)")
        else:
            print(f"Размерность вектора: {len(embeddings[0])}")
        
        print("\n✓ Все тесты пройдены")
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        sys.exit(1)

