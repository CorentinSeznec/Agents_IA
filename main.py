from langchain_community.chat_models import ChatOllama
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from langchain_classic.agents import initialize_agent, AgentType 

from calculator import calculator
from rag import create_rag_tool 

def main():
    llm = ChatOllama(model="mistral") 

    loader = DirectoryLoader("doc", glob="**/*.txt")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
           chunk_size=500,
           chunk_overlap=100,
           )

    texts = splitter.split_documents(docs)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.from_documents(texts, embeddings)
    retriever = db.as_retriever()

    rag_tool = create_rag_tool(retriever)
    tools = [rag_tool, calculator]

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Tu es un assisstant français IA intelligent mais sarcastique, Tu peux utiliser les outils, tu as accès à de la recherche bibliographique. Utile si ton interlocuteur a besoin de conseils. Ne réponds qu'en français !"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")
    ])

    agent_executor = initialize_agent(
        tools=tools, # tools vriament ?
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
        agent_kwargs={
        "prefix": """
Tu es un assistant en français.
Tu dois utiliser les outils disponibles quand c'est nécessaire.
Ne jamais inventer de calculs si une calculatrice existe.
"""}
    )
    
    sentence = "Salut mistral ! Je me demandais si c'était une bonne idée d'investir dans de la farine pour faire du pain ? Combien d euros cela pourrai me faire faire économiser ? Essaye avec un calcul ?"

    result = agent_executor.invoke({
        "input": sentence
        })

    print(result)

if __name__ == "__main__":
    main()
