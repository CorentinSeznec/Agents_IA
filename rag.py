from langchain_core.tools import tool

def create_rag_tool(retriever):

    @tool
    def search_docs(question: str) -> str:
        """
        Recherche dans les documents locaux (RAG). Journal intime, infos économiques etc.
        """
        docs = retriever.invoke(question)

        return "\n\n".join(
            doc.page_content for doc in docs
        )

    return search_docs
