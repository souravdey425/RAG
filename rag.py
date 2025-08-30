import os
import torch
from langchain.document_loaders import HuggingFaceDatasetLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline
from langchain.chains import RetrievalQA

# 🔑 Set Hugging Face token
os.environ["HUGGINGFACEHUB_API_TOKEN"] = "hf_xxx"

# 1. Load dataset
dataset_name = "databricks/databricks-dolly-15k"
page_content_column = "context"
loader = HuggingFaceDatasetLoader(dataset_name, page_content_column)
data = loader.load()

# 2. Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
docs = text_splitter.split_documents(data)

# 3. Create embeddings (GPU)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": False}
)

# 4. Build FAISS vector store
db = FAISS.from_documents(docs, embeddings)

# 5. Test retrieval
query = "What is cheesemaking?"
searchDocs = db.similarity_search(query)
print("Sample retrieved doc:", searchDocs[0].page_content)

# 6. Load text-generation model (LLM)
model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
text_gen = pipeline("text2text-generation", model=model_name, tokenizer=tokenizer, max_length=512)
llm = HuggingFacePipeline(pipeline=text_gen)

# 7. Setup RetrievalQA (RAG pipeline)
retriever = db.as_retriever(search_kwargs={"k":4})
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="refine",
    retriever=retriever,
    return_source_documents=False
)

# 8. Ask a question
question = "Who is Rajiv Gandhi?"
result = qa.invoke({"query": question})
print("\nFinal Answer:", result["result"])
