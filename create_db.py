import chromadb
import requests
import fitz
import time
import re

# 1. Извлекаем текст из PDF
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

print("Читаем PDF...")
pdf_text = extract_text_from_pdf("Ceramic.pdf")
print(f"Извлечено символов: {len(pdf_text)}")

# 2. РАЗБИЕНИЕ НА СРЕДНИЕ СМЫСЛОВЫЕ БЛОКИ (600-800 символов)
def split_into_blocks(text, max_size=700, overlap=100):
    """Разбивает текст на смысловые блоки оптимального размера"""
    
    # Сначала разбиваем по строкам
    lines = text.split('\n')
    
    blocks = []
    current_block = ""
    
    for line in lines:
        # Если это заголовок — начинаем новый блок
        is_header = (line.strip().startswith("КОЛЛЕКЦИЯ") or 
                    line.strip().startswith("##") or 
                    line.strip().startswith("Вопрос:") or
                    "===== Page" in line)
        
        if is_header and current_block:
            blocks.append(current_block)
            current_block = line + "\n"
        elif len(current_block) + len(line) < max_size:
            current_block += line + "\n"
        else:
            if current_block:
                blocks.append(current_block)
            # Начинаем новый блок с перекрытием
            if len(current_block) > overlap:
                current_block = current_block[-overlap:] + line + "\n"
            else:
                current_block = line + "\n"
    
    if current_block:
        blocks.append(current_block)
    
    # Объединяем слишком маленькие блоки (< 200 символов) с предыдущими
    merged_blocks = []
    for block in blocks:
        if len(block) < 200 and merged_blocks:
            merged_blocks[-1] += " " + block
        else:
            merged_blocks.append(block)
    
    return merged_blocks

print("Создаем смысловые блоки...")
chunks = split_into_blocks(pdf_text, max_size=700, overlap=100)
print(f"Создано {len(chunks)} блоков")

# 3. Функция получения эмбеддинга
def get_embedding(text):
    if len(text) > 2000:
        text = text[:2000]
    
    payload = {
        "input": text,
        "model": "text-embedding-nomic-embed-text-v1.5"
    }
    
    resp = requests.post("http://localhost:1234/v1/embeddings", 
                        json=payload, 
                        timeout=30)
    
    if resp.status_code != 200:
        print(f"Ошибка: {resp.status_code} - {resp.text}")
        return None
    
    return resp.json()["data"][0]["embedding"]

# 4. Создаем ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# Удаляем старую коллекцию
try:
    client.delete_collection("ceramic_docs")
    print("Старая коллекция удалена")
except:
    pass

collection = client.create_collection("ceramic_docs")

# 5. Добавляем чанки с метаданными
successful = 0
for i, chunk in enumerate(chunks):
    print(f"Блок {i+1}/{len(chunks)}...")
    
    embedding = get_embedding(chunk)
    
    if embedding is None:
        print(f"  Пропускаем")
        continue
    
    metadata = {"source": "Ceramic.pdf", "chunk_index": i}
    chunk_lower = chunk.lower()
    
    # Определяем коллекцию
    if "classic lemon" in chunk_lower or "лимон" in chunk_lower:
        metadata["collection"] = "Classic Lemon"
        metadata["type"] = "product"
    elif "oliva" in chunk_lower or "оливк" in chunk_lower:
        metadata["collection"] = "Oliva"
        metadata["type"] = "product"
    elif "terra" in chunk_lower:
        metadata["collection"] = "Terra"
        metadata["type"] = "product"
    elif "winter citrus" in chunk_lower or "новогодн" in chunk_lower:
        metadata["collection"] = "Winter Citrus"
        metadata["type"] = "product"
    elif "easter" in chunk_lower or "пасх" in chunk_lower:
        metadata["collection"] = "Easter"
        metadata["type"] = "product"
    elif "спецпроект" in chunk_lower:
        metadata["collection"] = "Спецпроект"
        metadata["type"] = "product"
    elif "faq" in chunk_lower or "часто задаваемые" in chunk_lower or "вопрос:" in chunk_lower:
        metadata["type"] = "faq"
    elif "доставк" in chunk_lower:
        metadata["type"] = "delivery"
    elif "оплат" in chunk_lower:
        metadata["type"] = "payment"
    elif "возврат" in chunk_lower:
        metadata["type"] = "return"
    elif "справочная" in chunk_lower or "синонимы" in chunk_lower:
        metadata["type"] = "reference"
    else:
        metadata["type"] = "other"
    
    collection.add(
        ids=[f"block_{i}"],
        embeddings=[embedding],
        documents=[chunk],
        metadatas=[metadata]
    )
    successful += 1
    print(f"  Добавлен ({len(chunk)} символов, тип: {metadata.get('type', 'unknown')})")
    time.sleep(0.2)

print(f"\n✅ Готово! Добавлено {successful} из {len(chunks)} блоков")
print(f"Всего документов в коллекции: {collection.count()}")

# Статистика
sizes = [len(c) for c in chunks]
print(f"\n📊 Статистика:")
print(f"  Средний размер блока: {sum(sizes)//len(sizes) if sizes else 0} символов")
print(f"  Количество блоков: {len(chunks)}")