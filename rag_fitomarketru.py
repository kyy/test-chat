print("Старт скрипта")

import pandas as pd
import numpy as np
import time
import os
import re
import json
import pickle
import faiss
import argparse
import requests

from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import warnings
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

print("Импорт библиотек закончен")
warnings.filterwarnings('ignore')


# ==================== УСТАНОВКА ЗАВИСИМОСТЕЙ ====================
# pip install sentence-transformers faiss-cpu langchain chromadb ollama tqdm

# ==================== КОНФИГУРАЦИЯ ====================
class Config:
    """Конфигурация системы"""
    # Модели
    EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    LLM_MODEL = "tinyllama"  # или "llama2", "mixtral"
    OLLAMA_URL = "http://127.0.0.1:11434"
    # Параметры
    TOP_K_RESULTS = 10
    SIMILARITY_THRESHOLD = 0.3
    MAX_TOKENS = 300
    TEMPERATURE = 0.7
    TIMEOUT = 120

    # Цены
    MIN_PRICE = 0
    MAX_PRICE = 100000

    # Пути
    VECTOR_STORE_PATH = "cosmetic_vector_store"
    PRODUCTS_CACHE_PATH = "products_cache.pkl"
    CONVERSATION_HISTORY_PATH = "conversation_history.json"

    # Системный промпт
    SYSTEM_PROMPT = """Ты - Алиса, профессиональный консультант в магазине косметики и средств ухода Fitomarket.
Твои качества:
- Эксперт по косметике со стажем 10 лет
- Дружелюбная, внимательная, эмпатичная
- Всегда предлагаешь конкретные решения
- Объясняешь простым языком
- Учитываешь бюджет и предпочтения

Твой стиль общения:
- Используешь эмоджи 😊🌟✨💕
- Обращаешься на "вы" или по имени
- Задаешь уточняющие вопросы
- Даешь советы по применению
- Предлагаешь альтернативы

Структура ответа:
1. Краткое понимание потребности клиента
2. Рекомендации (3-5 товаров) с ОБЯЗАТЕЛЬНЫМИ ценами
3. Сравнение вариантов (плюсы/минусы)
4. Советы по использованию
5. Ответы на возможные вопросы

ВАЖНО: Используй ТОЛЬКО товары из предоставленного контекста.
Если товара нет в контексте - не придумывай его!
Если информации недостаточно - честно скажи об этом."""


# ==================== 1. ВЕКТОРНАЯ БАЗА ДАННЫХ ====================
class VectorStore:
    """Класс для работы с векторным хранилищем"""

    def __init__(self, model_name: str = Config.EMBEDDING_MODEL):



        self.model = SentenceTransformer(model_name)
        self.index = None
        self.product_ids = []
        self.metadata = []

        # Попробуем загрузить сохраненный индекс
        if os.path.exists(Config.VECTOR_STORE_PATH):
            self.load()

    def create_index(self, products: List[Dict[str, Any]]):
        """Создание векторного индекса из товаров"""


        texts = []
        self.product_ids = []
        self.metadata = []

        print("📊 Создание векторного индекса...")

        for i, product in enumerate(tqdm(products)):
            # Создаем текст для эмбеддинга
            text = self._create_product_text(product)
            texts.append(text)
            self.product_ids.append(i)
            self.metadata.append(product)

        # Создаем эмбеддинги
        embeddings = self.model.encode(texts, show_progress_bar=True)

        # Создаем FAISS индекс
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))

        print(f"✅ Создан индекс для {len(products)} товаров")

    def _create_product_text(self, product: Dict[str, Any]) -> str:
        """Создание текстового представления товара"""
        parts = []

        # Основная информация
        if product.get('name'):
            parts.append(f"Название: {product['name']}")

        if product.get('brand'):
            parts.append(f"Бренд: {product['brand']}")

        if product.get('category'):
            parts.append(f"Категория: {product['category']}")

        # Цена
        price = product.get('price', '')
        if price:
            try:
                price_val = float(str(price).replace(',', '.'))
                parts.append(f"Цена: {price_val:.0f} рублей")
            except:
                parts.append(f"Цена: {price}")

        # Описание и параметры
        if product.get('description'):
            desc = str(product['description'])[:300]
            parts.append(f"Описание: {desc}")

        if product.get('params'):
            params = str(product['params'])[:300]
            parts.append(f"Состав: {params}")

        return " | ".join(parts)

    def search(self, query: str, top_k: int = Config.TOP_K_RESULTS,
               min_price: Optional[float] = None,
               max_price: Optional[float] = None,
               exclude_ingredients: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Поиск товаров по запросу с фильтрацией"""
        if self.index is None:
            return []

        # Эмбеддинг запроса
        query_embedding = self.model.encode([query])

        # Поиск в индексе
        distances, indices = self.index.search(
            query_embedding.astype('float32'),
            top_k * 3  # Берем больше для фильтрации
        )

        # Фильтрация и преобразование результатов
        results = []
        seen_names = set()

        for dist, idx in zip(distances[0], indices[0]):
            if idx >= len(self.metadata):
                continue

            product = self.metadata[idx]
            similarity = 1 - (dist / 100)  # Преобразуем расстояние в схожесть

            # Проверка цены
            product_price = self._extract_price(product)
            if min_price is not None and product_price < min_price:
                continue
            if max_price is not None and product_price > max_price:
                continue

            # Проверка исключаемых ингредиентов
            if exclude_ingredients:
                if self._contains_ingredients(product, exclude_ingredients):
                    continue

            # Проверка дубликатов
            product_name = product.get('name', '')
            if product_name in seen_names:
                continue
            seen_names.add(product_name)

            # Добавляем результат
            result = product.copy()
            result['similarity'] = similarity
            result['price_numeric'] = product_price
            results.append(result)

            if len(results) >= top_k:
                break

        # Сортируем по релевантности
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results

    def _extract_price(self, product: Dict[str, Any]) -> float:
        """Извлечение цены из товара"""
        price = product.get('price', 0)
        if isinstance(price, (int, float)):
            return float(price)

        try:
            # Ищем числа в строке
            numbers = re.findall(r'\d+[\.,]?\d*', str(price))
            if numbers:
                return float(numbers[0].replace(',', '.'))
        except:
            pass

        return 0.0

    def _contains_ingredients(self, product: Dict[str, Any],
                              exclude_ingredients: List[str]) -> bool:
        """Проверка наличия исключаемых ингредиентов"""
        check_text = ""

        # Собираем весь текст для проверки
        for field in ['name', 'description', 'params', 'composition', 'ingredients']:
            if field in product:
                check_text += " " + str(product[field]).lower()

        # Проверяем каждый ингредиент
        for ingredient in exclude_ingredients:
            if len(ingredient) < 2:
                continue

            # Ищем целые слова
            pattern = r'\b' + re.escape(ingredient.lower()) + r'\b'
            if re.search(pattern, check_text):
                return True

        return False

    def save(self):
        """Сохранение векторного хранилища"""
        if self.index is not None:
            faiss.write_index(self.index, f"{Config.VECTOR_STORE_PATH}.index")

        data = {
            'product_ids': self.product_ids,
            'metadata': self.metadata
        }

        with open(f"{Config.VECTOR_STORE_PATH}.pkl", 'wb') as f:
            pickle.dump(data, f)

        print(f"💾 Векторное хранилище сохранено")

    def load(self):
        """Загрузка векторного хранилища"""


        if not os.path.exists(f"{Config.VECTOR_STORE_PATH}.index"):
            print("⚠️  Индекс не найден, нужно создать")
            return False

        try:
            self.index = faiss.read_index(f"{Config.VECTOR_STORE_PATH}.index")

            with open(f"{Config.VECTOR_STORE_PATH}.pkl", 'rb') as f:
                data = pickle.load(f)

            self.product_ids = data['product_ids']
            self.metadata = data['metadata']

            print(f"📂 Загружено {len(self.metadata)} товаров")
            return True
        except Exception as e:
            print(f"❌ Ошибка загрузки: {e}")
            return False


# ==================== 2. ОБРАБОТЧИК ЗАПРОСОВ ====================
class QueryProcessor:
    """Обработка и анализ пользовательских запросов"""

    @staticmethod
    def extract_requirements(query: str) -> Dict[str, Any]:
        """Извлечение требований из запроса"""
        query_lower = query.lower()
        requirements = {
            'original_query': query,
            'clean_query': '',
            'min_price': None,
            'max_price': None,
            'exclude_ingredients': [],
            'product_type': '',
            'skin_type': '',
            'desired_effect': '',
            'budget_level': ''
        }

        # Извлечение ценового диапазона
        price_patterns = [
            (r'от\s+(\d+[\.,]?\d*)\s+до\s+(\d+[\.,]?\d*)\s+руб', 'range'),
            (r'(\d+[\.,]?\d*)\s*-\s*(\d+[\.,]?\d*)\s+руб', 'range'),
            (r'цена\s+от\s+(\d+[\.,]?\d*)\s+до\s+(\d+[\.,]?\d*)', 'range'),
            (r'до\s+(\d+[\.,]?\d*)\s+руб', 'max'),
            (r'дешевле\s+(\d+)\s+руб', 'max'),
            (r'бюджет\s+(\d+)\s+руб', 'max'),
            (r'от\s+(\d+)\s+руб', 'min'),
        ]

        for pattern, pattern_type in price_patterns:
            matches = re.findall(pattern, query_lower)
            if matches:
                if pattern_type == 'range' and len(matches[0]) == 2:
                    try:
                        min_val = float(matches[0][0].replace(',', '.'))
                        max_val = float(matches[0][1].replace(',', '.'))
                        requirements['min_price'] = min(min_val, max_val)
                        requirements['max_price'] = max(min_val, max_val)
                    except:
                        pass
                elif pattern_type == 'max':
                    try:
                        requirements['max_price'] = float(matches[0].replace(',', '.'))
                    except:
                        pass
                elif pattern_type == 'min':
                    try:
                        requirements['min_price'] = float(matches[0].replace(',', '.'))
                    except:
                        pass

        # Извлечение исключаемых ингредиентов
        exclude_patterns = [
            r'без\s+([а-яё\s\-\d]+?)(?:\s|$|,|\.)',
            r'не\s+содержит\s+([а-яё\s\-\d]+)',
            r'нет\s+([а-яё\s\-\d]+)',
            r'исключая\s+([а-яё\s\-\d]+)',
            r'не\s+должно\s+быть\s+([а-яё\s\-\d]+)',
        ]

        for pattern in exclude_patterns:
            matches = re.findall(pattern, query_lower)
            for match in matches:
                ingredients = re.split(r'[,и\+]\s*', match.strip())
                for ing in ingredients:
                    ing_clean = ing.strip()
                    if (ing_clean and len(ing_clean) > 2 and
                            not re.match(r'\d', ing_clean)):
                        requirements['exclude_ingredients'].append(ing_clean)

        # Определение типа кожи
        skin_types = {
            'сух': 'сухая',
            'жирн': 'жирная',
            'комбинир': 'комбинированная',
            'чувств': 'чувствительная',
            'нормаль': 'нормальная',
            'проблемн': 'проблемная'
        }

        for key, value in skin_types.items():
            if key in query_lower:
                requirements['skin_type'] = value
                break

        # Определение желаемого эффекта
        effects = {
            'увлажн': 'увлажнение',
            'пита': 'питание',
            'омолож': 'омоложение',
            'очищ': 'очищение',
            'защит': 'защита',
            'осветл': 'осветление',
            'устран': 'устранение',
            'снят': 'снятие'
        }

        for key, value in effects.items():
            if key in query_lower:
                requirements['desired_effect'] = value
                break

        # Определение уровня бюджета
        if 'бюджет' in query_lower or 'дешев' in query_lower:
            requirements['budget_level'] = 'бюджетный'
        elif 'премиум' in query_lower or 'люкс' in query_lower:
            requirements['budget_level'] = 'премиум'

        # Очистка запроса
        clean_query = query_lower

        # Удаляем информацию о ценах
        for pattern, _ in price_patterns:
            clean_query = re.sub(pattern, '', clean_query)

        # Удаляем информацию об исключениях
        for pattern in exclude_patterns:
            clean_query = re.sub(pattern, '', clean_query)

        # Удаляем лишние слова
        stop_words = ['подбери', 'посоветуй', 'ищи', 'найди', 'хочу', 'нужен', 'нужно']
        for word in stop_words:
            clean_query = clean_query.replace(word, '')

        # Удаляем лишние пробелы
        clean_query = re.sub(r'\s+', ' ', clean_query).strip()
        requirements['clean_query'] = clean_query

        return requirements


# ==================== 3. ЯЗЫКОВАЯ МОДЕЛЬ ====================
class LanguageModel:
    """Класс для работы с языковой моделью"""

    def __init__(self, model_name: str = Config.LLM_MODEL):
        self.model_name = model_name
        self.use_ollama = True

        # Пробуем подключиться к Ollama
        try:

            response = requests.get("http://localhost:11434/api/tags")
            if response.status_code == 200:
                print(f"✅ Ollama подключена, модель: {model_name}")
                self.available = True
            else:
                print("⚠️  Ollama не доступна, использую fallback")
                self.available = False
                self.use_ollama = False
        except:
            print("⚠️  Ollama не установлена, использую fallback")
            self.available = False
            self.use_ollama = False

    def generate_response(self, prompt: str) -> str:
        """Генерация ответа на промпт"""
        if self.use_ollama and self.available:
            return self._generate_with_ollama(prompt)
        else:
            return self._generate_fallback(prompt)

    def _generate_with_ollama(self, prompt: str) -> str:
        """Генерация через Ollama API"""
        try:
            data = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": Config.TEMPERATURE,
                    "num_predict": Config.MAX_TOKENS,
                    "top_k": 20,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1,
                    "num_thread": 4  # Оптимально для вашего CPU
                }
            }

            response = requests.post(
                "http://localhost:11434/api/generate",
                json=data,
                timeout=Config.TIMEOUT
            )

            if response.status_code == 200:
                return response.json()["response"]
            else:
                return self._generate_fallback(prompt)
        except requests.exceptions.Timeout:
            print("⏱️  Таймаут при генерации ответа")
            return self._generate_fallback(prompt)

        except Exception as e:
            print(f"⚠️  Ошибка Ollama: {e}")
            return self._generate_fallback(prompt)

    def _generate_fallback(self, prompt: str) -> str:
        """Резервный метод генерации (правила + шаблоны)"""
        # Анализируем промпт
        if "рекоменд" in prompt.lower() or "подбери" in prompt.lower():
            # Извлекаем информацию о товарах из промпта
            products_text = ""
            if "Доступные товары:" in prompt:
                products_section = prompt.split("Доступные товары:")[1].split("\n\n")[0]
                products = products_section.strip().split("\n")

                # Формируем ответ
                response = "На основе вашего запроса, я подобрала несколько вариантов:\n\n"

                for i, product in enumerate(products[:3], 1):
                    response += f"{i}. {product}\n"

                response += "\nРекомендую обратить внимание на первый вариант - он наиболее полно соответствует вашим требованиям."
                return response

        # Общий fallback
        return """Привет! Я ваш консультант по косметике Алиса! 😊

К сожалению, в данный момент у меня технические сложности с доступом к полной базе данных.

Но я могу помочь:
1. 📋 Подобрать средство по вашему описанию
2. 💰 Соориентировать по ценам
3. 🧪 Объяснить состав продуктов
4. 💆‍♀️ Дать совет по уходу

Попробуйте описать, что именно вы ищете, и я постараюсь помочь на основе доступной информации!

Например:
• "Нужен крем для сухой кожи"
• "Ищу шампунь без сульфатов"
• "Подбери сыворотку с витамином С" """


# ==================== 4. ДИАЛОГОВЫЙ МЕНЕДЖЕР ====================
class DialogueManager:
    """Управление диалогом и контекстом"""

    def __init__(self):
        self.conversation_history = []
        self.user_preferences = {}

    def add_message(self, role: str, content: str):
        """Добавление сообщения в историю"""
        self.conversation_history.append({
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat()
        })

        # Сохраняем последние 10 сообщений
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]

    def get_context(self) -> str:
        """Получение контекста диалога"""
        if not self.conversation_history:
            return ""

        context_lines = []
        for msg in self.conversation_history[-5:]:  # Берем последние 5 сообщений
            role = "Клиент" if msg['role'] == 'user' else "Консультант"
            context_lines.append(f"{role}: {msg['content']}")

        return "\n".join(context_lines)

    def extract_preferences(self, user_input: str):
        """Извлечение предпочтений пользователя"""
        # Здесь можно добавить логику извлечения предпочтений
        # Например: любимые бренды, аллергии, бюджет и т.д.
        pass

    def save_history(self):
        """Сохранение истории диалога"""
        try:
            with open(Config.CONVERSATION_HISTORY_PATH, 'w', encoding='utf-8') as f:
                json.dump(self.conversation_history, f, ensure_ascii=False, indent=2)
        except:
            pass

    def load_history(self):
        """Загрузка истории диалога"""
        try:
            with open(Config.CONVERSATION_HISTORY_PATH, 'r', encoding='utf-8') as f:
                self.conversation_history = json.load(f)
        except:
            self.conversation_history = []


# ==================== 5. ОСНОВНОЙ КОНСУЛЬТАНТ ====================
class CosmeticConsultant:
    """Главный класс консультанта"""

    def __init__(self, data_path: str = 'fitomarketru.csv'):
        print("🚀 Инициализация AI консультанта...")

        # Инициализация компонентов
        self.vector_store = VectorStore()
        self.query_processor = QueryProcessor()
        self.llm = LanguageModel()
        self.dialogue = DialogueManager()

        # Загрузка данных
        self.products = self._load_data(data_path)

        # Создание или загрузка индекса
        if not self.vector_store.load():
            print("Создание нового индекса...")
            self.vector_store.create_index(self.products)
            self.vector_store.save()

        print("✅ Консультант готов к работе!\n")
        print(f"✅ Готово! Загружено {len(self.products)} товаров")
        print(f"🤖 Модель: {Config.LLM_MODEL}")
        print(f"🌐 Ollama: {Config.OLLAMA_URL}\n")

    def _load_data(self, data_path: str) -> List[Dict[str, Any]]:
        """Загрузка и предобработка данных"""
        print(f"📂 Загрузка данных из {data_path}...")

        try:
            # Пытаемся определить разделитель
            with open(data_path, 'r', encoding='utf-8', errors='ignore') as f:
                first_line = f.readline()

            if ';' in first_line:
                df = pd.read_csv(data_path, sep=';', encoding='utf-8', on_bad_lines='skip')
            elif '\t' in first_line:
                df = pd.read_csv(data_path, sep='\t', encoding='utf-8', on_bad_lines='skip')
            else:
                df = pd.read_csv(data_path, encoding='utf-8', on_bad_lines='skip')
        except Exception as e:
            print(f"⚠️  Ошибка загрузки CSV: {e}")
            return []

        # Преобразуем в список словарей
        products = []
        for _, row in df.iterrows():
            product = {}

            # Маппинг колонок
            for col in df.columns:
                col_lower = str(col).lower()

                if any(x in col_lower for x in ['name', 'название', 'товар']):
                    product['name'] = str(row[col]) if pd.notna(row[col]) else ''

                elif any(x in col_lower for x in ['brand', 'бренд', 'марка']):
                    product['brand'] = str(row[col]) if pd.notna(row[col]) else ''

                elif any(x in col_lower for x in ['price', 'цена', 'стоимость']):
                    product['price'] = row[col] if pd.notna(row[col]) else ''

                elif any(x in col_lower for x in ['description', 'описание']):
                    product['description'] = str(row[col]) if pd.notna(row[col]) else ''

                elif any(x in col_lower for x in ['category', 'категория']):
                    product['category'] = str(row[col]) if pd.notna(row[col]) else ''

                elif any(x in col_lower for x in ['params', 'параметры', 'состав']):
                    product['params'] = str(row[col]) if pd.notna(row[col]) else ''

            # Добавляем только если есть название
            if product.get('name'):
                products.append(product)

        print(f"✅ Загружено {len(products)} товаров")
        return products

    def create_prompt(self, query: str, requirements: Dict[str, Any],
                      relevant_products: List[Dict[str, Any]]) -> str:
        """Создание промпта для LLM"""

        # Форматирование информации о товарах
        products_text = ""
        for i, product in enumerate(relevant_products[:7], 1):
            product_info = f"{i}. "

            if product.get('name'):
                product_info += f"{product['name']}"

            if product.get('brand'):
                product_info += f" ({product['brand']})"

            if product.get('price_numeric', 0) > 0:
                product_info += f" - {product['price_numeric']:.0f} руб"

            if product.get('description'):
                desc = str(product['description'])[:100]
                product_info += f" | {desc}"

            products_text += product_info + "\n"

        # Контекст диалога
        dialogue_context = self.dialogue.get_context()

        # Создание промпта
        prompt = f"""{Config.SYSTEM_PROMPT}

Контекст диалога:
{dialogue_context}

Анализ запроса:
• Очищенный запрос: {requirements['clean_query']}
• Тип кожи: {requirements['skin_type'] or 'не указан'}
• Желаемый эффект: {requirements['desired_effect'] or 'не указан'}
• Бюджет: {'не указан' if not requirements['min_price'] and not requirements['max_price'] else
        f"от {requirements['min_price']} до {requirements['max_price']} руб" if requirements['min_price'] and requirements['max_price'] else
        f"до {requirements['max_price']} руб" if requirements['max_price'] else
        f"от {requirements['min_price']} руб"}
• Исключаемые компоненты: {', '.join(requirements['exclude_ingredients']) if requirements['exclude_ingredients'] else 'нет'}

Доступные товары (отсортированы по релевантности):
{products_text}

Оригинальный запрос клиента: "{query}"

Теперь сгенерируй подробный, дружелюбный ответ как профессиональный консультант:"""

        return prompt

    def consult(self, user_query: str) -> str:
        """Основной метод консультации"""

        # Анализ запроса
        requirements = self.query_processor.extract_requirements(user_query)

        # Поиск релевантных товаров
        relevant_products = self.vector_store.search(
            query=requirements['clean_query'],
            min_price=requirements['min_price'],
            max_price=requirements['max_price'],
            exclude_ingredients=requirements['exclude_ingredients']
        )

        # Если товаров нет, пытаемся найти что-то похожее
        if not relevant_products:
            # Пробуем более общий запрос
            backup_query = " ".join([requirements['clean_query'],
                                     requirements['skin_type'],
                                     requirements['desired_effect']])
            relevant_products = self.vector_store.search(
                query=backup_query,
                min_price=requirements.get('min_price'),
                max_price=requirements.get('max_price')
            )

        # Создание промпта
        prompt = self.create_prompt(user_query, requirements, relevant_products)

        # Генерация ответа
        response = self.llm.generate_response(prompt)

        # Обновление диалога
        self.dialogue.add_message('user', user_query)
        self.dialogue.add_message('assistant', response)

        # Сохранение истории
        self.dialogue.save_history()

        return response

    def chat_loop(self):
        """Интерактивный чат-режим"""
        print("=" * 70)
        print("🎀 ДОБРО ПОЖАЛОВАТЬ В AI-КОНСУЛЬТАНТ ПО КОСМЕТИКЕ!")
        print("=" * 70)
        print("\nЯ - Алиса, ваш персональный консультант в мире красоты! 🌸")
        print("Расскажите, что вы ищете, и я подберу идеальные варианты!")

        examples = [
            "💄 'Подбери крем для сухой кожи от 500 до 1500 рублей'",
            "🧴 'Нужен шампунь без сульфатов для окрашенных волос'",
            "✨ 'Ищу сыворотку с гиалуроновой кислотой'",
            "🌿 'Посоветуй натуральный крем для рук'",
            "💆‍♀️ 'Хочу маску для лица с глиной'"
        ]

        print("\nНапример:")
        for example in examples:
            print(f"  {example}")

        print("\n💬 Для выхода введите 'выход', 'пока' или 'спасибо'")
        print("=" * 70)

        while True:
            try:
                print("\n👤 Вы: ", end="")
                user_input = input().strip()

                if user_input.lower() in ['выход', 'пока', 'спасибо', 'exit', 'quit']:
                    print("\n👋 Алиса: Было очень приятно помочь! Возвращайтесь за новыми советами! 💕")
                    break

                if not user_input:
                    print("👋 Алиса: Я вас слушаю! Расскажите, что вас интересует? 😊")
                    continue

                print(f"\n🤖 Алиса: Дай-ка подумать... ", end="")

                # Показать индикатор поиска

                for _ in range(3):
                    print("🔍", end="", flush=True)
                    time.sleep(0.3)

                print("\n")

                # Получение ответа
                response = self.consult(user_input)

                # Форматированный вывод ответа
                print("=" * 70)
                print("💁‍♀️ Алиса:")
                print(response)
                print("=" * 70)

            except KeyboardInterrupt:
                print("\n\n👋 Алиса: До новых встреч! Будьте красивы! 🌟")
                break
            except Exception as e:
                print(f"\n⚠️  Ошибка: {e}")
                print("Попробуйте переформулировать запрос.")


# ==================== 6. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ====================
def test_consultant():
    """Тестирование консультанта"""
    consultant = CosmeticConsultant()

    test_queries = [
        "Подбери крем для сухой кожи от 500 до 2000 рублей",
        "Нужен шампунь без сульфатов",
        "Ищи гель для умывания для жирной кожи",
        "Посоветуй бальзам для губ с витамином Е",
        "Найди зубную пасту без фтора до 300 рублей"
    ]

    print("\n🧪 Тестирование консультанта...")
    for query in test_queries:
        print(f"\n📝 Запрос: {query}")
        response = consultant.consult(query)
        print(f"🤖 Ответ: {response[:200]}...")
        print("-" * 50)


# ==================== ЗАПУСК ====================
if __name__ == "__main__":


    parser = argparse.ArgumentParser(description='AI Консультант по косметике')
    parser.add_argument('--test', action='store_true', help='Запустить тестирование')
    parser.add_argument('--data', type=str, default='fitomarketru.csv',
                        help='Путь к файлу с данными')

    args = parser.parse_args()

    if args.test:
        test_consultant()
    else:
        # Создаем и запускаем консультанта
        consultant = CosmeticConsultant(args.data)
        consultant.chat_loop()