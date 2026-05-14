from langchain_community.chat_models import ChatOllama
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

def main():
    llm = ChatOllama(model="mistral") 
    sentence = "Salut mistral ! Je me demandais si c'était une bonne idée d'investir dans de la farine pour faire du pain ?"
    loader = DirectoryLoader("doc", glob="**/*.txt")
    docs = loader.load()

    def format_docs(useful_docs): 
        return "\n\n".join(doc.page_content for doc in useful_docs)


    splitter = RecursiveCharacterTextSplitter(
           chunk_size=300,
           chunk_overlap=75,
           )

    texts = splitter.split_documents(docs)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.from_documents(texts, embeddings)
    retriever = db.as_retriever()
    useful_docs = retriever.invoke(sentence)

    prompt = ChatPromptTemplate.from_template("""
        Réponds à la question uniquement avec le contexte suivant.

        Contexte :
        {context}

        Question :
        {question}
    """)

    formatted_prompt = prompt.format(
       context = format_docs(useful_docs), 
       question = sentence
       ) 
    
    response = llm.invoke(formatted_prompt) 
    
    print("La question : ", formatted_prompt) 
    print("/nresponse:", response)

if __name__ == "__main__":
    main()
