from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
import numpy as np

# Инициализация клиента Qdrant (локально)
client = QdrantClient(":memory:")  # В памяти для демо

# Инициализация модели для создания эмбеддингов
model = SentenceTransformer('all-MiniLM-L6-v2')

# Создание коллекции
collection_name = "my_first_collection"

# Проверяем существование коллекции и создаем новую
try:
    client.get_collection(collection_name)
    client.delete_collection(collection_name)
    print(f"Существующая коллекция '{collection_name}' удалена")
except Exception:
    print(f"Коллекция '{collection_name}' не существует, создаем новую")

client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)

print(f"Коллекция '{collection_name}' создана!")

# Подготовка данных
documents = [
    "Коты - это домашние животные",
    "Собаки любят играть с мячом",
    "Программирование на Python очень популярно",
    "Искусственный интеллект меняет мир",
    "Машинное обучение - это круто"
]

# Создание векторных представлений
embeddings = model.encode(documents).tolist()

print("Эмбеддинги созданы!")

# Подготовка точек для загрузки в Qdrant
points = []
for i, (embedding, text) in enumerate(zip(embeddings, documents)):
    points.append(
        PointStruct(
            id=i,
            vector=embedding,
            payload={
                "text": text,
                "category": "technology" if any(word in text.lower() for word in ["программир", "искусствен", "машин"]) else "animals"
            }
        )
    )

# Загрузка данных в Qdrant
client.upsert(
    collection_name=collection_name,
    wait=True,
    points=points
)

print("Данные загружены в Qdrant!")

# Поиск похожих векторов с использованием query_points
query_text = "Я люблю животных"
query_vector = model.encode(query_text).tolist()

# Поиск ближайших соседей
search_result = client.query_points(
    collection_name=collection_name,
    query=query_vector,
    limit=2
)

print(f"\nРезультаты поиска для: '{query_text}'")
for result in search_result.points:
    print(f"Текст: {result.payload['text']}")
    print(f"Схожесть: {result.score:.4f}")
    print(f"Категория: {result.payload['category']}")
    print("---")

# Фильтрация по payload с использованием Filter
print("\nПоиск только в категории 'technology':")
tech_search = client.query_points(
    collection_name=collection_name,
    query=query_vector,
    query_filter=Filter(
        must=[
            FieldCondition(
                key="category",
                match=MatchValue(value="technology")
            )
        ]
    ),
    limit=2
)

for result in tech_search.points:
    print(f"Текст: {result.payload['text']}")
    print(f"Схожесть: {result.score:.4f}")
    print("---")

# Получение информации о коллекции
collection_info = client.get_collection(collection_name)
print(f"\nИнформация о коллекции:")
print(f"Количество точек: {collection_info.points_count}")
print(f"Размер векторов: {collection_info.config.params.vectors.size}")

# Дополнительные операции с использованием новых методов
print("\n=== Дополнительные операции ===")

# Получение точки по ID
points_by_id = client.retrieve(
    collection_name=collection_name,
    ids=[0, 1]
)
print("\nТочки по ID:")
for point in points_by_id:
    print(f"ID: {point.id}, Текст: {point.payload['text']}")

# Поиск по всем документам
print("\nПоиск по технологическим темам:")
all_tech_search = client.query_points(
    collection_name=collection_name,
    query=model.encode("технологии и программирование").tolist(),
    query_filter=Filter(
        must=[
            FieldCondition(
                key="category",
                match=MatchValue(value="technology")
            )
        ]
    ),
    limit=3
)

for result in all_tech_search.points:
    print(f"Текст: {result.payload['text']}")
    print(f"Схожесть: {result.score:.4f}")
    print("---")

# Подсчет точек в коллекции
count_result = client.count(
    collection_name=collection_name,
    exact=True
)
print(f"\nВсего точек в коллекции: {count_result.count}")