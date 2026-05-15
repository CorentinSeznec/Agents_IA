from langchain_core.tools import tool

@tool
def calculator(expression: str) -> str:
    """
    Évalue une expression mathématique simple.
    Exemple: "2 + 3 * 4"
    """
    return str(eval(expression))


if __name__ == "__main__":
   print(calculator.invoke("2 + 3 * 4"))
