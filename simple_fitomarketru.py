import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Чтение файла с правильным разделителем
print("Загрузка данных...")

# Определяем разделитель по первой строке
with open('fitomarketru.csv', 'r', encoding='utf-8', errors='ignore') as f:
    first_line = f.readline()

# Проверяем, какой разделитель используется
if ';' in first_line:
    separator = ';'
    print(f"Обнаружен разделитель: ';'")
elif '\t' in first_line:
    separator = '\t'
    print(f"Обнаружен разделитель: '\\t' (табуляция)")
else:
    separator = ','
    print(f"Обнаружен разделитель: ','")

# Читаем файл с правильным разделителем
try:
    df = pd.read_csv('fitomarketru.csv', sep=separator, encoding='utf-8', on_bad_lines='skip', low_memory=False)
    print(f"Успешно загружено с разделителем '{separator}'")
except Exception as e:
    print(f"Ошибка при чтении: {e}")
    # Альтернативный метод
    print("Использую альтернативный метод чтения...")
    with open('fitomarketru.csv', 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    # Находим заголовки
    headers = lines[0].strip().split(separator)
    print(f"Найдено колонок: {len(headers)}")

    # Собираем данные
    data = []
    for i, line in enumerate(lines[1:], 1):
        try:
            row = line.strip().split(separator)
            # Выравниваем количество столбцов
            if len(row) < len(headers):
                row = row + [''] * (len(headers) - len(row))
            elif len(row) > len(headers):
                row = row[:len(headers)]

            # Если строка содержит кавычки, обрабатываем специально
            if any('"' in cell for cell in row):
                # Простая обработка кавычек
                row = [cell.replace('"', '').strip() for cell in row]

            data.append(row)
        except Exception as e:
            if i < 10:  # Показываем только первые 10 ошибок
                print(f"Пропущена строка {i}: {line[:100]}...")
            continue

    df = pd.DataFrame(data, columns=headers)

print(f"Загружено {len(df)} строк, {len(df.columns)} столбцов")
print(f"Колонки: {list(df.columns)}")

# Отобразим первые несколько строк для проверки
print("\nПервые 3 строки данных:")
print(df.head(3).to_string(max_colwidth=50))

# Проверяем наличие нужных колонок
# Ищем колонки по похожим названиям
column_mapping = {
    'name': ['name', 'название', 'product', 'товар'],
    'description': ['description', 'описание', 'desc'],
    'category': ['category', 'категория', 'категории'],
    'params': ['params', 'параметры', 'состав', 'ingredients', 'ингредиенты'],
    'price': ['price', 'цена', 'стоимость'],
    'brand': ['brand', 'бренд', 'марка']
}


# Функция для поиска колонки по возможным названиям
def find_column(df, possible_names):
    for col in df.columns:
        col_lower = str(col).lower()
        for name in possible_names:
            if name in col_lower:
                return col
    return None


# Создаем словарь с найденными колонками
found_columns = {}
for key, possible_names in column_mapping.items():
    found_col = find_column(df, possible_names)
    if found_col:
        found_columns[key] = found_col
        print(f"Найдена колонка '{key}': '{found_col}'")
    else:
        print(f"Не найдена колонка: {key}")
        # Создаем пустую колонку
        df[key] = ''
        found_columns[key] = key

# Создание текста для поиска
print("\nПодготовка данных для поиска...")


def create_search_text(row):
    parts = []

    # Собираем данные из всех найденных колонок
    for col_key, col_name in found_columns.items():
        if col_name in df.columns:
            value = str(row[col_name])
            if value and value.lower() != 'nan' and value.strip():
                parts.append(value)

    # Добавляем другие потенциально полезные колонки
    other_cols = ['model', 'gtin', 'available', 'mpn']
    for col in other_cols:
        if col in df.columns:
            value = str(row[col])
            if value and value.lower() != 'nan' and value.strip():
                parts.append(value)

    result = ' '.join(parts)
    return result if result.strip() else 'нет данных'


df['search_text'] = df.apply(create_search_text, axis=1)

# Проверяем, что есть текст для поиска
print(f"Пример текста для поиска: {df['search_text'].iloc[0][:200]}...")
print(f"Количество пустых текстов: {df['search_text'].str.strip().eq('').sum()}")

# Удаляем строки с пустым поисковым текстом
df = df[df['search_text'].str.strip() != '']
print(f"Осталось строк после очистки: {len(df)}")

# Инициализация TF-IDF с русскими стоп-словами
print("\nСоздание поискового индекса...")

# Русские стоп-слова
russian_stop_words = [
    'и', 'в', 'с', 'на', 'для', 'по', 'из', 'от', 'до', 'не', 'но', 'а', 'или',
    'у', 'о', 'же', 'бы', 'ли', 'то', 'что', 'это', 'как', 'так', 'за', 'к',
    'же', 'все', 'во', 'со', 'об', 'под', 'над', 'при', 'до', 'после', 'из-за',
    'по-над', 'подо', 'ото', 'ото', 'обо', 'него', 'него', 'ее', 'ей', 'им',
    'ими', 'их', 'них', 'оно', 'они', 'она', 'он', 'мы', 'вы', 'вас', 'вам',
    'вами', 'нас', 'нам', 'нами', 'меня', 'мне', 'мной', 'тебя', 'тебе', 'тобой',
    'себя', 'себе', 'собой', 'этот', 'эта', 'это', 'эти', 'тот', 'та', 'то', 'те',
    'такой', 'такая', 'такое', 'такие', 'какой', 'какая', 'какое', 'какие', 'чей',
    'чья', 'чьё', 'чьи', 'сам', 'сама', 'само', 'сами', 'свой', 'своя', 'своё',
    'свои', 'наш', 'наша', 'наше', 'наши', 'ваш', 'ваша', 'ваше', 'ваши', 'ихний',
    'ихняя', 'ихнее', 'ихние', 'кто', 'что', 'какой', 'каков', 'который', 'чей',
    'сколько', 'где', 'куда', 'откуда', 'когда', 'почему', 'зачем', 'как'
]

try:
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words=russian_stop_words,
        ngram_range=(1, 2),
        min_df=2,  # Минимальная частота слова
        max_df=0.9  # Максимальная частота слова
    )

    # Преобразуем все тексты в нижний регистр для лучшей обработки
    search_texts = df['search_text'].fillna('').astype(str).str.lower()

    tfidf_matrix = vectorizer.fit_transform(search_texts)
    print(f"Создан индекс с {tfidf_matrix.shape[1]} уникальными словами")

except Exception as e:
    print(f"Ошибка при создании TF-IDF: {e}")
    # Упрощенный вариант
    print("Использую упрощенный векторizer...")
    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 1)
    )
    tfidf_matrix = vectorizer.fit_transform(df['search_text'].fillna('').astype(str))

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import random


# ... (весь предыдущий код до функции search_with_tfidf остается без изменений) ...

def search_with_tfidf(query, exclude_ingredients=None, min_price=None, max_price=None, top_k=5):
    """Поиск с использованием TF-IDF с фильтрацией по цене"""
    if not query or len(query.strip()) < 2:
        return []

    try:
        # Векторизация запроса
        query_vec = vectorizer.transform([query.lower()])

        # Расчет схожести
        similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

        # Получение топ результатов
        top_indices = similarities.argsort()[::-1][:top_k * 10]  # Берем больше для фильтрации

        results = []
        seen_names = set()

        for idx in top_indices:
            if similarities[idx] < 0.01:
                continue

            product = df.iloc[idx]

            # Парсим цену
            price_val = None
            if 'price' in found_columns:
                try:
                    price_str = str(product[found_columns['price']])
                    # Извлекаем числа из строки с ценой
                    numbers = re.findall(r'\d+[\.,]?\d*', price_str)
                    if numbers:
                        price_val = float(numbers[0].replace(',', '.'))
                except:
                    price_val = None

            # Фильтрация по цене
            if min_price is not None and price_val is not None and price_val < min_price:
                continue
            if max_price is not None and price_val is not None and price_val > max_price:
                continue

            # Получаем название товара
            product_name = ''
            if 'name' in found_columns:
                product_name = str(product[found_columns['name']]).strip()
            elif 'name' in df.columns:
                product_name = str(product['name']).strip()

            if not product_name:
                product_name = f"Товар {idx + 1}"

            # Пропускаем дубликаты
            if product_name in seen_names:
                continue
            seen_names.add(product_name)

            # Проверка исключений
            if exclude_ingredients:
                check_text = ''
                if 'params' in found_columns:
                    check_text += str(product[found_columns['params']]).lower()
                if 'description' in found_columns:
                    check_text += ' ' + str(product[found_columns['description']]).lower()
                if 'name' in found_columns:
                    check_text += ' ' + str(product[found_columns['name']]).lower()

                has_excluded = False
                for ing in exclude_ingredients:
                    if ing and len(ing) > 2:
                        pattern = r'\b' + re.escape(ing.lower()) + r'\b'
                        if re.search(pattern, check_text):
                            has_excluded = True
                            break

                if has_excluded:
                    continue

            # Подготовка данных для вывода
            price_display = 'цена не указана'
            if price_val is not None:
                price_display = f"{price_val:.0f} руб."

            params = ''
            if 'params' in found_columns:
                params = str(product[found_columns['params']])
                if len(params) > 150:
                    params = params[:150] + '...'

            description = ''
            if 'description' in found_columns:
                description = str(product[found_columns['description']])
                if len(description) > 200:
                    description = description[:200] + '...'

            category = ''
            if 'category' in found_columns:
                category = str(product[found_columns['category']])

            brand = ''
            if 'brand' in found_columns:
                brand = str(product[found_columns['brand']])

            results.append({
                'name': product_name,
                'description': description,
                'price': price_val if price_val is not None else 0,
                'price_display': price_display,
                'category': category,
                'params': params,
                'brand': brand,
                'similarity': float(similarities[idx])
            })

            if len(results) >= top_k * 2:  # Немного больше для человеческого выбора
                break

        # Сортируем по релевантности и цене
        results.sort(key=lambda x: (-x['similarity'], x['price'] if x['price'] else 0))
        return results[:top_k]

    except Exception as e:
        print(f"Ошибка при поиске: {e}")
        return []


def extract_price_range(query):
    """Извлечение диапазона цен из запроса"""
    query_lower = query.lower()

    # Паттерны для ценового диапазона
    patterns = [
        r'от\s+(\d+[\.,]?\d*)\s+до\s+(\d+[\.,]?\d*)\s+руб',
        r'(\d+[\.,]?\d*)\s*-\s*(\d+[\.,]?\d*)\s+руб',
        r'стоимостью\s+(\d+[\.,]?\d*)\s*-\s*(\d+[\.,]?\d*)',
        r'цена\s+от\s+(\d+[\.,]?\d*)\s+до\s+(\d+[\.,]?\d*)',
        r'(\d+)\s+руб.+(\d+)\s+руб',
        r'от\s+(\d+)\s+руб.+до\s+(\d+)\s+руб',
    ]

    min_price = None
    max_price = None

    for pattern in patterns:
        matches = re.findall(pattern, query_lower)
        if matches:
            for match in matches:
                if len(match) == 2:
                    try:
                        min_val = float(match[0].replace(',', '.'))
                        max_val = float(match[1].replace(',', '.'))
                        # Убедимся, что min < max
                        if min_val <= max_val:
                            min_price = min_val
                            max_price = max_val
                        else:
                            min_price = max_val
                            max_price = min_val
                        break
                    except:
                        continue
            if min_price is not None:
                break

    # Ищем одиночные цены
    if min_price is None:
        single_price_patterns = [
            r'до\s+(\d+[\.,]?\d*)\s+руб',
            r'дешевле\s+(\d+)\s+руб',
            r'не\s+дороже\s+(\d+)\s+руб',
            r'максимум\s+(\d+)\s+руб',
            r'бюджет\s+(\d+)\s+руб',
        ]

        for pattern in single_price_patterns:
            matches = re.findall(pattern, query_lower)
            if matches:
                try:
                    max_price = float(matches[0].replace(',', '.'))
                    break
                except:
                    continue

    return min_price, max_price


def extract_exclusions_simple(text):
    """Извлечение исключаемых ингредиентов из текста запроса"""
    exclusions = []
    text_lower = text.lower()

    # Паттерны для поиска исключений
    patterns = [
        r'без\s+([а-яё\s\-\d]+?)(?:\s|$|,|\.|и|но|а)',
        r'не\s+должно\s+содержать\s+([а-яё\s\-\d]+)',
        r'исключая\s+([а-яё\s\-\d]+)',
        r'нет\s+([а-яё\s\-\d]+)',
        r'не\s+содержащее\s+([а-яё\s\-\d]+)',
        r'не\s+содержит\s+([а-яё\s\-\d]+)',
        r'не\s+с\s+([а-яё\s\-\d]+)',
        r'избегать\s+([а-яё\s\-\d]+)',
        r'аллергия\s+на\s+([а-яё\s\-\d]+)'
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text_lower)
        for match in matches:
            # Разделяем ингредиенты
            ingredients = re.split(r'[,и\+]\s*', match.strip())
            for ing in ingredients:
                ing_clean = ing.strip()
                if ing_clean and len(ing_clean) > 1 and ing_clean not in ['и', 'но', 'а', 'или', 'с']:
                    # Проверяем, что это не цена
                    if not re.match(r'^\d+[\.,]?\d*\s*руб', ing_clean):
                        exclusions.append(ing_clean)

    return exclusions


def clean_query_text(query):
    """Очистка запроса от фраз об исключениях и ценах"""
    # Удаляем фразы о ценах
    price_patterns = [
        r'от\s+\d+[\.,]?\d*\s+до\s+\d+[\.,]?\d*\s+руб',
        r'\d+[\.,]?\d*\s*-\s*\d+[\.,]?\d*\s+руб',
        r'стоимостью\s+\d+[\.,]?\d*\s*-\s*\d+[\.,]?\d*',
        r'цена\s+от\s+\d+[\.,]?\d*\s+до\s+\d+[\.,]?\d*',
        r'до\s+\d+[\.,]?\d*\s+руб',
        r'дешевле\s+\d+\s+руб',
        r'не\s+дороже\s+\d+\s+руб',
        r'максимум\s+\d+\s+руб',
        r'бюджет\s+\d+\s+руб',
        r'\d+\s+руб',
    ]

    cleaned = query
    for pattern in price_patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)

    # Удаляем фразы об исключениях (оставляем для AI-ответа)
    exclusion_patterns = [
        r'без\s+[а-яё\s\-\d]+',
        r'не\s+должно\s+содержать\s+[а-яё\s\-\d]+',
        r'исключая\s+[а-яё\s\-\d]+',
        r'нет\s+[а-яё\s\-\d]+',
        r'не\s+содержащее\s+[а-яё\s\-\d]+',
        r'не\s+содержит\s+[а-яё\s\-\d]+',
    ]

    for pattern in exclusion_patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)

    # Удаляем лишние пробелы и предлоги в начале
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    cleaned = re.sub(r'^(для|по|с|на|о|об|под)\s+', '', cleaned, flags=re.IGNORECASE)

    return cleaned


def get_human_response(results, query, exclusions, min_price, max_price):
    """Генерация человеческого ответа"""
    if not results:
        responses = [
            "К сожалению, по вашему запросу ничего не найдено 😔",
            "Не удалось найти подходящие средства для вашего запроса 🤷‍♀️",
            "По вашему запросу пока нет товаров в базе 📭"
        ]
        return random.choice(responses) + "\n\nПопробуйте изменить параметры поиска или убрать некоторые ограничения."

    # Начинаем с приветственной фразы
    price_info = ""
    if min_price is not None or max_price is not None:
        if min_price and max_price:
            price_info = f" в ценовом диапазоне от {min_price:.0f} до {max_price:.0f} рублей"
        elif max_price:
            price_info = f" стоимостью до {max_price:.0f} рублей"

    exclusion_info = ""
    if exclusions:
        exclusion_info = f" без {', '.join(exclusions)}"

    greetings = [
        f"Отлично! Вот что я нашла для вас{price_info}{exclusion_info}:",
        f"Подбираю варианты по вашему запросу{price_info}{exclusion_info}:",
        f"Вот несколько хороших вариантов{price_info}{exclusion_info}:",
        f"На основе ваших пожеланий{price_info}{exclusion_info}, рекомендую:"
    ]

    response = random.choice(greetings) + "\n\n"

    # Добавляем рекомендации с человеческими комментариями
    for i, product in enumerate(results, 1):
        comment = ""

        # Генерируем случайные комментарии
        comments_positive = [
            "Отличный выбор!",
            "Очень популярное средство!",
            "Хорошо подходит для вашего случая.",
            "Проверенное средство с хорошими отзывами.",
            "Отличное сочетание цены и качества.",
        ]

        comments_price = [
            "Очень выгодная цена!",
            "Отличное предложение за эти деньги.",
            "Хорошее качество по доступной цене.",
            "Доступное и эффективное средство.",
        ]

        # Выбираем комментарий
        if product['price'] and product['price'] < 500:
            comment = random.choice(comments_price)
        else:
            comment = random.choice(comments_positive)

        response += f"\n{i}. **{product['name']}**"

        if product['brand']:
            response += f"\n   🏷️ **Бренд:** {product['brand']}"

        response += f"\n   💰 **Цена:** {product['price_display']}"

        if product['category']:
            response += f"\n   📍 **Категория:** {product['category']}"

        if comment:
            response += f"\n   💡 *{comment}*"

        if product['description'] and product['description'] != 'nan' and len(product['description']) > 10:
            response += f"\n   📝 **Описание:** {product['description']}"

        if product['params'] and product['params'] != 'nan' and len(product['params']) > 10:
            response += f"\n   🧪 **Основные компоненты:** {product['params']}"

        response += "\n"

    # Добавляем заключительные фразы
    closing_phrases = [
        "\nНадеюсь, эти варианты вам подойдут! 😊",
        "\nЕсли нужна дополнительная информация - спрашивайте! 🤗",
        "\nВсе эти средства соответствуют вашим требованиям! 👍",
        "\nКакой из вариантов вам больше понравился? 😉"
    ]

    response += random.choice(closing_phrases)

    # Если найдено много товаров, предлагаем фильтровать дальше
    if len(results) >= 5:
        response += "\n\nМогу подобрать более конкретно, если уточните:\n• тип кожи\n• желаемый эффект\n• предпочтительный бренд\n• дополнительные требования"

    return response


def ai_consultant():
    print("=" * 70)
    print("🤖 ДОБРО ПОЖАЛОВАТЬ В КОНСУЛЬТАНТ ПО КОСМЕТИКЕ И УХОДУ")
    print("=" * 70)
    print(f"📊 В базе: {len(df)} товаров")
    print("\n💡 Я помогу подобрать идеальное средство для вас!")
    print("   Просто опишите, что ищете, например:")
    print("   • 'подбери крем для сухой кожи от 200 до 400 рублей'")
    print("   • 'нужен шампунь без сульфатов до 500 руб'")
    print("   • 'ищу гель для умывания для чувствительной кожи'")
    print("   • 'бальзам для губ с витамином Е'")
    print("\n❌ Для выхода: 'выход', 'exit' или 'quit'\n")

    while True:
        try:
            user_input = input("\n🧴 Чем могу помочь? ").strip()

            if user_input.lower() in ['выход', 'exit', 'quit', 'q']:
                print("\n👋 Было приятно помочь! До новых встреч! 💕")
                break

            if not user_input:
                print("📝 Пожалуйста, опишите, что вы ищете...")
                continue

            # Извлекаем информацию из запроса
            exclusions = extract_exclusions_simple(user_input)
            min_price, max_price = extract_price_range(user_input)

            # Очищаем запрос
            clean_query = clean_query_text(user_input)

            # Если после очистки остался слишком короткий запрос
            if len(clean_query.strip()) < 3:
                print(
                    "🤔 Можете подробнее описать, что именно ищете? Например: 'крем для лица', 'шампунь', 'лосьон для тела'")
                continue

            # Человеческая реакция на обработку
            thinking_phrases = [
                "Дайте подумать... 🤔",
                "Секундочку, ищу лучшие варианты... 🔍",
                "Подбираю для вас... ⏳",
                "Анализирую ваш запрос... 💭"
            ]

            print(f"\n{random.choice(thinking_phrases)}")

            # Проверяем, что есть для поиска
            print(f"🔍 Ищу: '{clean_query}'", end="")
            if min_price is not None or max_price is not None:
                price_text = ""
                if min_price and max_price:
                    price_text = f" от {min_price:.0f} до {max_price:.0f} руб"
                elif max_price:
                    price_text = f" до {max_price:.0f} руб"
                print(f" {price_text}", end="")

            if exclusions:
                print(f"\n🚫 Исключаю: {', '.join(exclusions)}", end="")

            print("\n")

            # Поиск
            results = search_with_tfidf(clean_query, exclusions, min_price, max_price, top_k=5)

            print("=" * 70)

            # Генерация человеческого ответа
            human_response = get_human_response(results, clean_query, exclusions, min_price, max_price)
            print(human_response)

            # Если ничего не найдено, предлагаем альтернативы
            if not results:
                print("\n💡 Попробуйте:")
                print("   • Упростить запрос (например, просто 'крем для рук')")
                print("   • Расширить ценовой диапазон")
                print("   • Убрать некоторые ограничения")
                print("   • Проверить орфографию")

                # Предлагаем похожие категории
                similar_categories = [
                    "увлажняющий крем",
                    "питательный крем",
                    "бюджетная косметика",
                    "средства для ухода"
                ]
                print(f"\n📌 Возможно, вам подойдет: {random.choice(similar_categories)}")

            print("=" * 70)

        except KeyboardInterrupt:
            print("\n\n👋 Всего хорошего! Возвращайтесь за советом! 🌸")
            break
        except Exception as e:
            error_responses = [
                "Ой, что-то пошло не так... 😅",
                "Упс, небольшая техническая ошибка... ⚙️",
                "Произошла неожиданная ошибка... 🔧"
            ]
            print(f"\n{random.choice(error_responses)}")
            print(f"Попробуйте переформулировать запрос.")
            continue


if __name__ == "__main__":
    ai_consultant()