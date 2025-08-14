from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

# Đọc file CSV
df = pd.read_csv("thunio_features.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# Đường dẫn lưu trữ cơ sở dữ liệu vector
db_location = "./thunio_chroma_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
    
    for i, row in df.iterrows():
        document = Document(
            page_content=row["Feature"] + ": " + row["Description"],
            metadata={"feature": row["Feature"]},
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)
        
vector_store = Chroma(
    collection_name="thunio_features",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
    
# Tùy chỉnh retriever với ngưỡng độ tương đồng
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}  # Lấy tối đa 3 kết quả liên quan
)