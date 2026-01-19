import os
import json
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# ----------------------------
# 设置路径
# ----------------------------
preprocessed_data_dir = "../dataset/processed-IN-Ext/"
train_file_A1 = os.path.join(preprocessed_data_dir, "full_summaries_A1.jsonl")

# ----------------------------
# 加载模型和 tokenizer
# ----------------------------
model_path = "../fine_tuned_lora_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Model is running on: {model.device}")

# ----------------------------
# 加载数据
# ----------------------------
def load_dataset_for_retrieval(jsonl_file):
    with open(jsonl_file, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    judgments = list(set(item["judgement"].strip() for item in data))
    return judgments

all_judgments = load_dataset_for_retrieval(train_file_A1)

# ----------------------------
# paragraph-level chunking
# ----------------------------
def paragraph_chunk(text, max_tokens=512, overlap_tokens=50):
    """
    Split text by paragraph (\n\n or \n), keep chunks within max_tokens, add overlap.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    chunk_map = []  # mapping each chunk to original judgment
    for para in paragraphs:
        # 如果段落太长，按 max_tokens 切
        start = 0
        para_len = len(para)
        while start < para_len:
            end = min(start + max_tokens, para_len)
            chunk = para[start:end]
            chunks.append(chunk)
            chunk_map.append(text)  # 对应原 judgment
            start += max_tokens - overlap_tokens
    return chunks, chunk_map

all_chunks = []
chunk_map = []

for judgment in all_judgments:
    chunks, maps = paragraph_chunk(judgment, max_tokens=512, overlap_tokens=50)
    all_chunks.extend(chunks)
    chunk_map.extend(maps)

# ----------------------------
# TF-IDF + FAISS 索引
# ----------------------------
vectorizer = TfidfVectorizer()
chunk_vectors = vectorizer.fit_transform(all_chunks).toarray().astype(np.float32)

index = faiss.IndexFlatL2(chunk_vectors.shape[1])
index.add(chunk_vectors)

# ----------------------------
# 检索函数
# ----------------------------
def retrieve_judgments(query, top_k=3):
    query_vector = vectorizer.transform([query]).toarray().astype(np.float32)
    distances, indices = index.search(query_vector, top_k*3)  # 多取一些 chunk
    retrieved = []
    for i in indices[0]:
        orig_judgment = chunk_map[i]
        if orig_judgment not in retrieved:
            retrieved.append(orig_judgment)
        if len(retrieved) >= top_k:
            break
    return retrieved

# ----------------------------
# RAG pipeline
# ----------------------------
def pipeline(query, top_k=3, max_length=4096):
    retrieved_judgments = retrieve_judgments(query, top_k=top_k)
    summaries = []
    for judgment in retrieved_judgments:
        input_text = f"### Instruction: Summarize the following legal text.\n\n### Input:\n{judgment.strip()[:10000]}\n\n### Response:\n".strip()
        inputs = tokenizer(input_text, return_tensors="pt", max_length=max_length, truncation=True)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        outputs = model.generate(**inputs, max_new_tokens=1000)
        summary = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        summaries.append(summary)
    return summaries

# ----------------------------
# 测试
# ----------------------------
if __name__ == "__main__":
    query = "lakshminarayana iyer"
    summaries = pipeline(query, top_k=1)
    print("Retrieved Summaries:")
    for i, summary in enumerate(summaries):
        print(f"Summary {i+1}:\n{summary}\n")
