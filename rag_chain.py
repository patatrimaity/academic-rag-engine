from rag_engine import answer_question


def run_rag_chain():

    while True:

        question = input(
            "\nAsk a question (type 'exit' to quit): "
        ).strip()

        if question.lower() in ["exit", "quit"]:
            print("\nGoodbye!")
            break

        if not question:
            continue

        print("\nSearching document...\n")

        result = answer_question(question)

        print("=" * 60)
        print("ANSWER:\n")
        print(result["answer"])
        print("=" * 60)

        if result["pages"]:
            print("\nSource Pages:", ", ".join(result["pages"]))


if __name__ == "__main__":
    run_rag_chain()