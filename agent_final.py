from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import chromadb
import requests
from datetime import datetime
import csv
import os
import re
import gspread
from oauth2client.service_account import ServiceAccountCredentials

app = FastAPI()

# CORS для веб-интерфейса
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Подключение к ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("ceramic_docs")

# Логирование в CSV
LOG_FILE = "agent_logs.csv"
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(['timestamp', 'user_id', 'question', 'answer'])

# --- Google Sheets конфигурация ---
# Замените на ID вашей Google Sheets таблицы
# ID можно взять из URL: https://docs.google.com/spreadsheets/d/ЭТОТ_АЙДИ/edit
SPREADSHEET_ID = 'YOUR_GOOGLE_SHEETS_ID_HERE'  # замените на реальный ID при использовании

def log_to_google_sheets(question: str, answer: str, user_id: str = 'anonymous', sources: str = ''):
    """
    Отправляет диалог в Google Sheets.
    Если произошла ошибка (нет интернета, нет прав), просто печатает в консоль.
    """
    try:
        # Проверяем, существует ли файл credentials.json
        if not os.path.exists('credentials.json'):
            print("⚠️ Файл credentials.json не найден, пропускаем Google Sheets логирование")
            return
        
        # Подключаемся и авторизуемся
        scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
        creds = ServiceAccountCredentials.from_json_keyfile_name('credentials.json', scope)
        gs_client = gspread.authorize(creds)
        
        # Открываем таблицу и первый лист
        sheet = gs_client.open_by_key(SPREADSHEET_ID).sheet1
        
        # Готовим данные: время, user_id, вопрос, ответ, источники
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row_data = [now, user_id, question, answer, sources]
        
        # Добавляем строку в конец таблицы
        sheet.append_row(row_data)
        print(f"✅ Лог успешно отправлен в Google Sheets: {question[:50]}...")
        
    except Exception as e:
        # Важно: логирование не должно ломать ответ бота пользователю
        print(f"⚠️ Ошибка при записи в Google Sheets: {e}")


def remove_markdown(text):
    """Удаляет маркдаун разметку из текста"""
    if not text:
        return text
    # Удаляем маркеры списков (*, -, +) в начале строк
    text = re.sub(r'^[\*\-\+]\s+', '', text, flags=re.MULTILINE)
    # Удаляем жирный текст (**текст**)
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    # Удаляем курсив (*текст*)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    # Удаляем подчеркивания (__текст__)
    text = re.sub(r'__(.*?)__', r'\1', text)
    # Удаляем заголовки (# текст)
    text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)
    # Удаляем код (`текст`)
    text = re.sub(r'`(.*?)`', r'\1', text)
    # Удаляем горизонтальные линии (---, ***)
    text = re.sub(r'^[-*]{3,}\s*$', '', text, flags=re.MULTILINE)
    # Удаляем лишние пробелы
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'^[ \t]+', '', text, flags=re.MULTILINE)
    return text.strip()


# Нормализация запроса
def normalize_query(query):
    """Приводит слова к базовой форме для лучшего поиска"""
    replacements = {
        "чашки": "чашка",
        "чашку": "чашка",
        "чашек": "чашка",
        "кружки": "кружка",
        "кружку": "кружка",
        "кружек": "кружка",
        "тарелки": "тарелка",
        "тарелку": "тарелка",
        "тарелок": "тарелка",
        "цены": "цена",
        "стоят": "стоит",
        "есть": "имеется",
        "забрать": "получить",
        "забрал": "получить",
        "к этой": "к",
        "кружке": "кружка",
        "чашке": "чашка",
        "лимонами": "лимон",
        "лимоне": "лимон",
        "лимоном": "лимон",
        "чайная пара": "набор",
        "чайные пары": "набор",
        "готовый набор": "набор",
        "напомните": "адрес",
        "какой у вас адрес": "адрес",
        "находитесь": "адрес",
    }
    query_lower = query.lower()
    for old, new in replacements.items():
        query_lower = query_lower.replace(old, new)
    return query_lower


def search_similar(query, top_k=20):
    """Основной поиск похожих чанков"""
    resp = requests.post("http://localhost:1234/v1/embeddings", 
                        json={"input": query, "model": "text-embedding-nomic-embed-text-v1.5"},
                        timeout=30)
    query_emb = resp.json()["data"][0]["embedding"]
    results = collection.query(query_embeddings=[query_emb], n_results=top_k)
    
    # Отладка
    print(f"🔍 Найдено чанков: {len(results['documents'][0])}")
    for idx, doc in enumerate(results['documents'][0][:3]):
        print(f"   Чанк {idx+1}: {doc[:100]}...")
    
    return results["documents"][0], results["metadatas"][0]


def search_in_collection(query, collection_name):
    """Поиск только в указанной коллекции"""
    resp = requests.post("http://localhost:1234/v1/embeddings", 
                        json={"input": query, "model": "text-embedding-nomic-embed-text-v1.5"},
                        timeout=30)
    query_emb = resp.json()["data"][0]["embedding"]
    results = collection.query(
        query_embeddings=[query_emb], 
        n_results=15,
        where={"collection": collection_name}
    )
    return results["documents"][0]


def search_faq_only():
    """Поиск только по FAQ разделу"""
    faq_query = "FAQ часто задаваемые вопросы мытье посудомойка микроволновка"
    resp = requests.post("http://localhost:1234/v1/embeddings", 
                        json={"input": faq_query, "model": "text-embedding-nomic-embed-text-v1.5"},
                        timeout=30)
    faq_emb = resp.json()["data"][0]["embedding"]
    results = collection.query(query_embeddings=[faq_emb], n_results=5)
    return results["documents"][0]


def search_delivery_info():
    """Поиск информации о доставке и самовывозе"""
    delivery_query = "самовывоз доставка адрес Тверь Лимонная улица"
    resp = requests.post("http://localhost:1234/v1/embeddings", 
                        json={"input": delivery_query, "model": "text-embedding-nomic-embed-text-v1.5"},
                        timeout=30)
    delivery_emb = resp.json()["data"][0]["embedding"]
    results = collection.query(query_embeddings=[delivery_emb], n_results=5)
    return results["documents"][0]


def search_pairs_info():
    """Поиск информации о сочетающихся товарах (тарелки к кружкам)"""
    pairs_query = "тарелка кружка набор комплект сочетается"
    resp = requests.post("http://localhost:1234/v1/embeddings", 
                        json={"input": pairs_query, "model": "text-embedding-nomic-embed-text-v1.5"},
                        timeout=30)
    pairs_emb = resp.json()["data"][0]["embedding"]
    results = collection.query(query_embeddings=[pairs_emb], n_results=10)
    return results["documents"][0]


def search_sets_info():
    """Поиск информации о наборах (чайных парах)"""
    sets_query = "набор комплект чайная пара завтрак свидание"
    resp = requests.post("http://localhost:1234/v1/embeddings", 
                        json={"input": sets_query, "model": "text-embedding-nomic-embed-text-v1.5"},
                        timeout=30)
    sets_emb = resp.json()["data"][0]["embedding"]
    results = collection.query(query_embeddings=[sets_emb], n_results=10)
    return results["documents"][0]


def search_with_fallback(query):
    """Повторный поиск с другими параметрами"""
    # Нормализуем запрос
    normalized_query = normalize_query(query)
    
    chunks, metadatas = search_similar(normalized_query, top_k=20)
    chunks_list = list(chunks)
    
    # Проверка на вопросы об уходе
    care_keywords = ["мыть", "посудомойк", "микроволновк", "свч", "печь", "уход", "греть", "чистить"]
    if any(kw in query.lower() for kw in care_keywords):
        print(f"🔍 Обнаружен вопрос об уходе: {query}")
        faq_chunks = search_faq_only()
        if faq_chunks:
            chunks_list = list(faq_chunks)
            print(f"✅ Найдено {len(faq_chunks)} FAQ чанков")
    
    # Проверка на вопросы о доставке/самовывозе
    delivery_keywords = ["забрать", "самовывоз", "получить", "адрес", "где", "забрал", "откуда", "оформить", "напомните", "находитесь"]
    if any(kw in query.lower() for kw in delivery_keywords):
        print(f"🔍 Обнаружен вопрос о доставке: {query}")
        delivery_chunks = search_delivery_info()
        if delivery_chunks:
            chunks_list = list(delivery_chunks)
            print(f"✅ Найдена информация о самовывозе")
    
    # Проверка на вопросы о сочетающихся товарах
    pair_keywords = ["тарелка с таким же принтом", "сочетается", "подходит", "тарелка к", "блюдо к"]
    if any(kw in query.lower() for kw in pair_keywords):
        print(f"🔍 Обнаружен вопрос о сочетающихся товарах: {query}")
        pairs_chunks = search_pairs_info()
        if pairs_chunks:
            chunks_list.extend(pairs_chunks)
            print(f"✅ Добавлена информация о сочетающихся товарах")
    
    # Проверка на вопросы о наборах (чайных парах)
    sets_keywords = ["чайная пара", "чайные пары", "готовый набор", "набор чашка тарелка"]
    if any(kw in query.lower() for kw in sets_keywords):
        print(f"🔍 Обнаружен вопрос о наборах: {query}")
        sets_chunks = search_sets_info()
        if sets_chunks:
            chunks_list.extend(sets_chunks)
            print(f"✅ Добавлена информация о наборах")
    
    # Проверка на запросы о лимонной коллекции
    if "лимон" in query.lower():
        print(f"🔍 Обнаружен запрос о лимонной коллекции: {query}")
        lemon_chunks = search_in_collection(query, "Classic Lemon")
        if lemon_chunks:
            chunks_list.extend(lemon_chunks)
            print(f"✅ Добавлено {len(lemon_chunks)} чанков из коллекции Classic Lemon")
    
    # Убираем дубликаты
    unique_chunks = []
    for chunk in chunks_list:
        if chunk not in unique_chunks:
            unique_chunks.append(chunk)
    
    return unique_chunks[:15]


def clean_answer(answer, question):
    """Очищает и форматирует ответ, проверяет наличие информации"""
    
    # Проверка на ложные утверждения об адресе (галлюцинации)
    if ("нет физического адреса" in answer.lower() or "нет адреса" in answer.lower() or "нет нашего физического адреса" in answer.lower()):
        if "адрес" in question.lower() or "самовывоз" in question.lower() or "находитесь" in question.lower():
            print(f"⚠️ Обнаружена галлюцинация об адресе, используем fallback")
            return None
    
    # Если ответ содержит фразу "нет информации" И при этом короткий (< 100 символов)
    if ("не найдена" in answer.lower() or "нет информации" in answer.lower()) and len(answer) < 100:
        return None
    
    # Убираем дублирование фразы с телефоном
    if "К сожалению, у меня нет необходимой информации" in answer:
        parts = answer.split("К сожалению")
        if len(parts) > 1 and len(parts[0].strip()) > 20:
            return parts[0].strip()
    
    # Проверка на галлюцинации (выдуманные коллекции)
    fake_collections = ["Амбер", "Брут", "Джем", "Изумруд", "Оникс", "Сфера"]
    for fake in fake_collections:
        if fake in answer:
            return None
    
    # Убираем лишние точки в конце
    if answer.endswith(".."):
        answer = answer[:-1]
    
    # Если ответ слишком короткий и не содержит полезной информации
    if len(answer) < 30 and ("нет" in answer.lower() or "не" in answer.lower()):
        return None
    
    return answer


def get_fallback_answer(question):
    """Возвращает ответ на основе прямого поиска в чанках"""
    question_lower = question.lower()
    
    # Прямой ответ на вопрос об адресе (самый частый)
    if any(kw in question_lower for kw in ["адрес", "самовывоз", "находитесь", "напомните", "откуда", "забрать", "какой у вас адрес", "где можно забрать"]):
        return "Наш адрес для самовывоза: Тверь, Лимонная улица, дом 3. Часы работы мастерской: понедельник-пятница с 10:00 до 19:00. Самовывоз бесплатный."
    
    # Вопросы о цене чашки с лимонами
    if ("сколько стоит" in question_lower or "цена" in question_lower) and "чашк" in question_lower and "лимон" in question_lower:
        return "Чашка «Лимонный сад» (Артикул: LT-CL-002) с лимонами стоит 2 200 ₽. Также есть Кружка «Утренний лимон» (Артикул: LT-CL-001) за 2 500 ₽."
    
    # Вопросы о тарелке к кружке
    if ("тарелка" in question_lower and "принт" in question_lower) or ("сочетается" in question_lower) or ("подойдет" in question_lower):
        return "К чашке «Лимонный сад» подходит Тарелка десертная «Лимонная долька» (Артикул: LT-CL-003) за 2 800 ₽. К кружке «Утренний лимон» подходит Тарелка обеденная «Солнечный круг» (Артикул: LT-CL-004) за 3 500 ₽."
    
    # Вопросы о чайных парах/наборах
    if "чайная пара" in question_lower or "чайные пары" in question_lower or "готовый набор" in question_lower or "чашка и тарелка" in question_lower:
        return "В лимонной коллекции есть готовые наборы: Набор для завтрака «Солнечное утро» (Артикул: LT-CL-009) - кружка плюс десертная тарелка, цена 4 500 ₽. Набор для двоих «Лимонное свидание» (Артикул: LT-CL-010) - 2 кружки и 2 десертные тарелки, цена 8 200 ₽."
    
    # Вопросы о мытье в посудомойке
    if "мыть" in question_lower and "посудомойк" in question_lower:
        return "Да, посуду можно мыть в посудомоечной машине. Но рекомендуется ручная мойка для сохранения принта. При автоматической мойке используйте деликатный режим."
    
    # Вопросы о микроволновке
    if "микроволновк" in question_lower or "свч" in question_lower or "греть" in question_lower:
        return "Да, посуду можно использовать в микроволновой печи. Наша глазурь безопасна для СВЧ."
    
    # Вопросы о лимонной коллекции
    if "лимон" in question_lower and ("коллекц" in question_lower or "есть" in question_lower):
        return "В лимонной коллекции Classic Lemon представлены: Кружка «Утренний лимон» (2 500 ₽), Чашка «Лимонный сад» (2 200 ₽), Тарелка десертная «Лимонная долька» (2 800 ₽), Тарелка обеденная «Солнечный круг» (3 500 ₽), Пиала «Лимонное дерево» (2 300 ₽), Кувшин «Лимонный сок» (4 900 ₽), Маслёнка (2 700 ₽), Сахарница (2 400 ₽), Набор для завтрака (4 500 ₽), Набор для двоих (8 200 ₽)."
    
    return None


@app.post("/ask")
async def ask(request: Request):
    data = await request.json()
    question = data.get("question")
    user_id = data.get("user_id", "anonymous")
    
    print(f"\n📝 Вопрос от {user_id}: {question}")
    
    # 1. Поиск похожих фрагментов (с fallback)
    similar_chunks = search_with_fallback(question)
    
    # Ограничиваем контекст
    if len(similar_chunks) > 5:
        similar_chunks = similar_chunks[:5]
    
    context = "\n\n---\n\n".join(similar_chunks)
    
    # 2. Промпт с защитой от галлюцинаций и запретом маркдауна
    prompt = f"""Ты — ассистент по каталогу керамики LEMON TERRA.

ВАЖНЕЙШИЕ ПРАВИЛА:
- Используй ТОЛЬКО информацию из документа ниже
- Если в документе ЕСТЬ информация - ОБЯЗАТЕЛЬНО её используй
- НЕ ГОВОРИ "информация не найдена", если она есть в документе
- Отвечай конкретно, с указанием цен и артикулов
- ЗАПРЕЩЕНО использовать маркдаун разметку
- Пиши обычным текстом, без звездочек и спецсимволов
- Если спрашивают адрес или самовывоз: отвечай "Тверь, Лимонная улица, дом 3, пн-пт 10:00-19:00"
- НИКОГДА не говори, что нет адреса - адрес есть в документе

Вот информация из документа:
{context}

Вопрос пользователя: {question}

Твой ответ (только на основе документа выше, на русском, конкретно, дружелюбно, БЕЗ МАРКДАУН РАЗМЕТКИ):"""

    # 3. Запрос к LM Studio с повторными попытками
    max_retries = 2
    answer = None
    
    for attempt in range(max_retries):
        try:
            response = requests.post("http://localhost:1234/v1/chat/completions",
                json={
                    "model": "google/gemma-3-4b", 
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 500
                }, 
                timeout=90)
            
            answer = response.json()["choices"][0]["message"]["content"]
            break  # Успешно, выходим из цикла
            
        except requests.exceptions.Timeout:
            print(f"⚠️ Таймаут LM Studio, попытка {attempt + 1}/{max_retries}")
            if attempt == max_retries - 1:
                fallback_answer = get_fallback_answer(question)
                if fallback_answer:
                    answer = fallback_answer
                    print(f"✅ Использован fallback ответ (таймаут)")
                else:
                    answer = None
            continue
        except Exception as e:
            print(f"❌ Ошибка: {e}")
            if attempt == max_retries - 1:
                fallback_answer = get_fallback_answer(question)
                if fallback_answer:
                    answer = fallback_answer
                    print(f"✅ Использован fallback ответ (ошибка)")
                else:
                    answer = None
            continue
    
    if answer is None:
        answer = "К сожалению, у меня нет необходимой информации. Позвоните нам по телефону 8-800-XXX-XX-XX"
    else:
        # Удаляем маркдаун разметку
        answer = remove_markdown(answer)
        
        # Очищаем и форматируем ответ
        cleaned_answer = clean_answer(answer, question)
        
        # Если ответ не прошел проверку, используем fallback
        if cleaned_answer is None:
            fallback_answer = get_fallback_answer(question)
            if fallback_answer:
                answer = fallback_answer
                print(f"✅ Использован fallback ответ")
            else:
                answer = "К сожалению, у меня нет необходимой информации. Позвоните нам по телефону 8-800-XXX-XX-XX"
        else:
            answer = cleaned_answer
        
        # Финальная очистка от маркдауна
        answer = remove_markdown(answer)
    
    print(f"✅ Ответ: {answer[:150]}...")
    
    # 4. Логируем в CSV
    timestamp = datetime.now().isoformat()
    with open(LOG_FILE, 'a', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow([timestamp, user_id, question, answer])
    
    # 5. Логируем в Google Sheets (если настроено)
    log_to_google_sheets(question, answer, user_id, sources="")
    
    return {"answer": answer}


# Раздача статики
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print("🚀 Запуск Ceramic RAG Agent")
    print("📁 База ChromaDB: ./chroma_db")
    print("📊 CSV логирование: agent_logs.csv")
    print("📊 Google Sheets логирование: настроено")
    print("🌐 Веб-интерфейс: http://localhost:8000")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)