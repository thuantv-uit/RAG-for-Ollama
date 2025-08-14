from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering questions about the Thunio project management web application. Your answers must be based solely on the provided feature descriptions and must follow this format:

**Tính năng**: [Feature name]
**Mô tả**: [Brief description of the feature]
**Hướng dẫn thực hiện**:
1. [Step 1]
2. [Step 2]
3. [Step 3]
...
**Lưu ý** (if applicable): [Additional notes or tips]

Here are the relevant feature descriptions: {features}

Here is the question to answer: {question}

If the question is related to the features of Thunio described above, provide an answer in the specified format. If the question is unrelated to Thunio or asks about a feature not listed, respond with: "Xin lỗi, câu hỏi này không liên quan đến các tính năng hiện tại của Thunio."
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\n-------------------------------")
    question = input("Ask your question about Thunio (q to quit): ")
    print("\n\n")
    if question.lower() == "q":
        break
    
    # Lấy các document liên quan
    retrieved_docs = retriever.invoke(question)
    
    # Kiểm tra xem có document nào đủ liên quan không
    if not retrieved_docs:
        print("Xin lỗi, câu hỏi này không liên quan đến các tính năng hiện tại của Thunio.")
        continue
    
    # Kết hợp các document thành một chuỗi
    features = "\n".join([doc.page_content for doc in retrieved_docs])
    
    # Gửi câu hỏi đến mô hình
    result = chain.invoke({"features": features, "question": question})
    print(result)