from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

text = None

with open("test.txt", "r") as f:
    text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,      # characters per chunk (roughly 100-130 tokens)
    chunk_overlap=200,    # tail of each chunk repeated into the next
    separators=["\n\n", "\n", ". ", " "],  # split on structure first
)
chunks = splitter.create_documents([text])

store = Chroma.from_documents(chunks, embedding=OpenAIEmbeddings())

retriever = store.as_retriever(search_kwargs={"k": 3})

query = "What is Ethical AI?"
results = retriever.invoke(query)

for r in results:
    print(r.page_content)
# print(results)