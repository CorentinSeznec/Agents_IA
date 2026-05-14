from langchain_community.chat_models import ChatOllama
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def main():
    llm = ChatOllama(model="mistral") 
    sentence = "Salut mistral ! Je me demandais si c'était une bonne idée d'investir dans de la farine pour faire du pain ?"
    loader = DirectoryLoader("doc", glob="**/*.txt")
    docs = loader.load()
    format_docs = RunnableLambda(
        lambda docs: "\n\n".join(d.page_content for d in docs)
    )

    splitter = RecursiveCharacterTextSplitter(
           chunk_size=300,
           chunk_overlap=75,
           )

    texts = splitter.split_documents(docs)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.from_documents(texts, embeddings)
    retriever = db.as_retriever()


    prompt = ChatPromptTemplate.from_template("""
        Réponds à la question uniquement avec le contexte suivant.

        Contexte :
        {context}

        Question :
        {question}
    """)

    
    chain = {
    "context": retriever | format_docs,
    "question": RunnablePassthrough()
    } | prompt | llm | StrOutputParser()

    result = chain.invoke(sentence)
    print(result)

if __name__ == "__main__":
    main()
