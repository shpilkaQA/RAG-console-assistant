"""
Оценка качества RAG системы через RAGAS для assistant_giga.

Отличается от вариантов с ProxyAPI/OpenAI тем, что в роли LLM-судьи
используется GigaChat: RAGAS работает через OpenAI-совместимый клиент,
а GigaChat API его поддерживает.

Схема:
- RAG-ответы генерирует GigaChat (модель из GIGACHAT_MODEL);
- метрики считает GigaChat-судья (тот же эндпоинт /chat/completions);
- эмбеддинги для поиска идут из EMBEDDING_MODE (local или gigachat).
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Загрузка переменных окружения из .env файла
env_path = Path(__file__).parent.parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()

from datasets import Dataset
from ragas import evaluate
from ragas.llms.base import InstructorBaseRagasLLM

from gigachat_client import GigaChatClient
from rag_pipeline import RAGPipeline

# Импорты метрик: в RAGAS 0.4.x они лежат в приватных модулях
try:
    from ragas.metrics._faithfulness import Faithfulness
    from ragas.metrics._context_precision import ContextPrecision
except ImportError:
    from ragas.metrics import faithfulness as Faithfulness
    from ragas.metrics import context_precision as ContextPrecision


# Тестовые вопросы и эталонные ответы для оценки.
# Эталонные ответы нужны, чтобы метрики сравнивали ответ системы с эталоном,
# а не с самим собой (иначе оценка теряет смысл).
EVALUATION_CASES = [
    {
        "question": "Что такое машинное обучение?",
        "ground_truth": (
            "Машинное обучение — раздел искусственного интеллекта, позволяющий компьютерам "
            "обучаться на данных без явного программирования."
        ),
    },
    {
        "question": "Какие основные типы машинного обучения существуют?",
        "ground_truth": (
            "Основные типы: обучение с учителем, обучение без учителя и обучение с подкреплением."
        ),
    },
    {
        "question": "Что такое нейронная сеть?",
        "ground_truth": (
            "Нейронная сеть — модель машинного обучения, вдохновлённая структурой мозга, "
            "состоящая из слоёв взаимосвязанных нейронов."
        ),
    },
    {
        "question": "Как работают трансформеры в NLP?",
        "ground_truth": (
            "Трансформеры используют механизм самовнимания для обработки последовательностей, "
            "основа моделей BERT, GPT и T5."
        ),
    },
    {
        "question": "Что такое RAG и как он работает?",
        "ground_truth": (
            "RAG объединяет извлечение информации из базы знаний с генерацией текста: "
            "сначала находятся релевантные документы, затем они используются как контекст."
        ),
    },
]


class GigaChatJudge(InstructorBaseRagasLLM):
    """
    LLM-судья для RAGAS на базе GigaChat.

    Реализует интерфейс InstructorBaseRagasLLM, который RAGAS использует для
    структурированного вывода. В отличие от instructor + OpenAI-клиента, здесь
    JSON разбирается вручную: GigaChat не всегда возвращает его строго, поэтому
    применяются несколько стратегий извлечения и повторные запросы.
    """

    # RAGAS проверяет этот флаг, чтобы выбрать синхронный или асинхронный путь
    is_async = False

    def __init__(self, model: str, max_retries: int = 3):
        """
        Инициализация судьи.

        Args:
            model: модель GigaChat для оценки
            max_retries: число попыток при невалидном JSON
        """
        self.model = model
        self.max_retries = max_retries
        self.client = GigaChatClient()

    def generate(self, prompt: str, response_model):
        """Синхронная генерация структурированного ответа."""
        return self._generate_with_retry(prompt, response_model)

    async def agenerate(self, prompt: str, response_model):
        """Асинхронная версия (RAGAS вызывает метрики асинхронно)."""
        return self._generate_with_retry(prompt, response_model)

    def _generate_with_retry(self, prompt: str, response_model):
        """Запросы к GigaChat с попытками восстановления JSON."""
        messages = [{"role": "user", "content": prompt}]
        last_error = None

        for attempt in range(self.max_retries):
            raw = self.client.chat_completion(
                messages=messages,
                model=self.model,
                temperature=0.0,
                max_tokens=4096
            )

            parsed = self._extract_json(raw)
            if parsed is not None:
                try:
                    return response_model.model_validate(parsed)
                except Exception as e:
                    last_error = e
            else:
                last_error = ValueError(f"не удалось извлечь JSON из ответа: {raw[:200]}")

            # Просим модель исправить формат на следующей попытке
            messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": "Ответ не является корректным JSON. Верни только JSON, "
                               "без пояснений и без markdown-разметки."
                }
            ]

        raise Exception(f"GigaChat не вернул валидный JSON после {self.max_retries} попыток: {last_error}")

    @staticmethod
    def _extract_json(raw: str):
        """
        Извлечение JSON из ответа модели.

        Пробует по порядку: markdown-блок ```json, затем первую {...} в тексте.
        """
        import json as _json
        import re

        candidates = []

        # 1. Блок ```json ... ``` (в т.ч. без указания языка)
        candidates.extend(re.findall(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.DOTALL))

        # 2. Всё, что от первой { до последней }
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            candidates.append(raw[start:end + 1])

        # 3. Весь текст как есть
        candidates.append(raw)

        for candidate in candidates:
            candidate = candidate.strip()
            if not candidate:
                continue
            try:
                return _json.loads(candidate)
            except (ValueError, TypeError):
                continue

        return None


def build_ragas_llm(model: str, mode=None):
    """
    Создание LLM-судьи для RAGAS на базе GigaChat.

    Args:
        model: модель GigaChat для оценки
        mode: не используется, оставлен для совместимости вызовов

    Returns:
        экземпляр GigaChatJudge
    """
    return GigaChatJudge(model)


def prepare_dataset(pipeline: RAGPipeline, cases: list) -> Dataset:
    """
    Подготовка датасета для RAGAS из вопросов и эталонных ответов.

    Args:
        pipeline: RAG pipeline для получения ответов
        cases: список словарей с ключами question и ground_truth

    Returns:
        Dataset для RAGAS с полями: question, answer, contexts, ground_truth
    """
    questions_list = []
    answers_list = []
    contexts_list = []
    ground_truths_list = []

    print("[*] Получение ответов от RAG системы...\n")

    for i, case in enumerate(cases, 1):
        question = case["question"]
        print(f"  {i}/{len(cases)}: {question}")

        # Получаем ответ от RAG системы (без использования кеша)
        result = pipeline.query(question, use_cache=False)

        questions_list.append(question)
        answers_list.append(result["answer"])

        # Контекст - список текстов из найденных документов
        context_texts = [doc["text"] for doc in result["context_docs"]]
        contexts_list.append(context_texts)

        # Эталонный ответ из EVALUATION_CASES
        ground_truths_list.append(case["ground_truth"])

        print("     [+] Ответ получен")

    print()

    return Dataset.from_dict({
        "question": questions_list,
        "answer": answers_list,
        "contexts": contexts_list,
        "ground_truth": ground_truths_list
    })


def evaluate_rag_system():
    """
    Основная функция оценки RAG-системы через RAGAS.

    Процесс:
    1. Инициализация RAG pipeline
    2. Генерация ответов на тестовые вопросы
    3. Подготовка датасета для RAGAS
    4. Запуск оценки метрик
    5. Вывод результатов
    """
    print("=" * 70)
    print("ОЦЕНКА КАЧЕСТВА RAG-СИСТЕМЫ (GIGACHAT MODE) ЧЕРЕЗ RAGAS")
    print("=" * 70)
    print()

    # Проверка ключей
    if not os.getenv("GIGACHAT_AUTH_KEY"):
        print("[ОШИБКА] GIGACHAT_AUTH_KEY не установлен")
        print("\nУстановите переменную окружения или добавьте в .env:")
        print("  GIGACHAT_AUTH_KEY=your-auth-key")
        sys.exit(1)

    if not os.getenv("GIGACHAT_CLIENT_ID"):
        print("[ОШИБКА] GIGACHAT_CLIENT_ID не установлен")
        print("\nУстановите переменную окружения или добавьте в .env:")
        print("  GIGACHAT_CLIENT_ID=your-client-id")
        sys.exit(1)

    model = os.getenv("GIGACHAT_MODEL", "GigaChat-2")

    # Инициализация RAG pipeline
    try:
        print("[*] Инициализация RAG системы (GigaChat mode)...\n")
        pipeline = RAGPipeline(
            collection_name="gigachat_rag_collection",
            cache_db_path="gigachat_rag_cache.db",
            data_file="data/docs.txt"
        )
        print("\n[OK] RAG система готова к оценке\n")
    except Exception as e:
        print(f"[ОШИБКА] Ошибка инициализации RAG pipeline: {e}")
        sys.exit(1)

    # Подготовка датасета
    print("=" * 70)
    dataset = prepare_dataset(pipeline, EVALUATION_CASES)
    print("=" * 70)

    # LLM-судья
    print("\n[*] Инициализация LLM-судьи...")
    try:
        llm = build_ragas_llm(model)
    except Exception as e:
        print(f"[ОШИБКА] Ошибка инициализации LLM-судьи: {e}")
        sys.exit(1)

    print(f"[OK] Судья: {model}")
    print("\n[*] Запуск оценки метрик RAGAS...")
    print("   Метрики: Faithfulness, Context Precision")
    print("   (займёт несколько минут: RAGAS делает отдельные запросы к GigaChat)\n")

    # Метрики получают судью явно — RAGAS не должен обращаться к OpenAI.
    # max_retries повышен: GigaChat не всегда возвращает валидный JSON сразу.
    metrics_to_use = [
        Faithfulness(llm=llm, max_retries=3),
        ContextPrecision(llm=llm, max_retries=3),
    ]

    try:
        result = evaluate(dataset=dataset, metrics=metrics_to_use)
    except Exception as e:
        print(f"[ОШИБКА] Ошибка при оценке: {e}")
        sys.exit(1)

    # Обработка и вывод результатов
    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ")
    print("=" * 70)

    import math

    faithfulness_values = [
        v for v in result['faithfulness']
        if not (isinstance(v, float) and math.isnan(v))
    ]
    context_precision_values = [
        v for v in result['context_precision']
        if not (isinstance(v, float) and math.isnan(v))
    ]

    avg_faithfulness = (
        sum(faithfulness_values) / len(faithfulness_values)
        if faithfulness_values else 0
    )
    avg_context_precision = (
        sum(context_precision_values) / len(context_precision_values)
        if context_precision_values else 0
    )

    print()
    print("[МЕТРИКИ] Средние значения:")
    print(f"   Faithfulness (точность ответа):          {avg_faithfulness:.4f}")
    print(f"   Context Precision (точность контекста):  {avg_context_precision:.4f}")

    avg_score = (avg_faithfulness + avg_context_precision) / 2
    print(f"\n{'─'*70}")
    print(f"[ИТОГО] Средний балл: {avg_score:.4f}")

    if avg_score >= 0.7:
        print("   Оценка: Отличное качество! [OK]")
        print("   Система показывает высокую точность и релевантность ответов.")
    elif avg_score >= 0.5:
        print("   Оценка: Удовлетворительное качество [!]")
        print("   Рекомендуется улучшить качество документов или промптов.")
    else:
        print("   Оценка: Требует значительного улучшения [X]")
        print("   Необходимо пересмотреть стратегию chunking или качество данных.")

    # Выводим детали по каждому вопросу
    print("\n" + "=" * 70)
    print("ДЕТАЛЬНЫЕ РЕЗУЛЬТАТЫ ПО ВОПРОСАМ")
    print("=" * 70)

    for i, case in enumerate(EVALUATION_CASES):
        print(f"\n{i+1}. {case['question']}")

        faith_val = result['faithfulness'][i]
        if not (isinstance(faith_val, float) and math.isnan(faith_val)):
            print(f"   Faithfulness:       {faith_val:.4f}")
        else:
            print(f"   Faithfulness:       не удалось вычислить")

        cp_val = result['context_precision'][i]
        if not (isinstance(cp_val, float) and math.isnan(cp_val)):
            print(f"   Context Precision:  {cp_val:.4f}")
        else:
            print(f"   Context Precision:  не удалось вычислить")

    # Пояснения к метрикам
    print("\n" + "=" * 70)
    print("[INFO] ПОЯСНЕНИЯ К МЕТРИКАМ")
    print("=" * 70)
    print("""
Faithfulness (Точность ответа):
  Измеряет, насколько ответ соответствует предоставленному контексту.
  Значения: 0.0 - 1.0 (1.0 = полное соответствие контексту)

Context Precision (Точность контекста):
  Измеряет качество извлечённого контекста для ответа на вопрос.
  Значения: 0.0 - 1.0 (1.0 = идеальный контекст)

ПРИМЕЧАНИЕ:
  Ответы и оценка выполняются моделью GigaChat, поэтому абсолютные значения
  метрик не следует напрямую сравнивать с вариантами на GPT — у разных
  LLM-судей разная строгость.
    """)

    print("=" * 70)
    print("[OK] Оценка завершена!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    evaluate_rag_system()