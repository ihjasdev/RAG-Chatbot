from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

def load_vectorstore(path="vectorstore"):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)

def create_rag_chain(vectorstore):
    # Use a lightweight LLM for testing, like distilbert
    llm_pipeline = pipeline(
        "text-generation",
        model="google/flan-t5-small",
        tokenizer="google/flan-t5-small",
        max_length=512,
        do_sample=True,
        temperature=0.7,
    )

    llm = HuggingFacePipeline(pipeline=llm_pipeline)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)
    return qa_chain
