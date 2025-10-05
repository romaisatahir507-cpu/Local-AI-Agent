from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

df = pd.read_csv("realistic_restaurant_reviews.csv")            # bring CSV file into a dataframe
embeddings = OllamaEmbeddings(model = "mxbai-embed-large")    # define embedding model from Ollama

db_location = ".\chroma_langchain_db"       # checking if this location already exists 
add_documents = not os.path.exists(db_location)

if add_documents:        # preparing data by converting each review into a Document object
    documents = []
    ids = []
    for i, row in df.iterrows():
        document = Document(
            page_content = row["Title"] + " " + row["Review"],
            metadata = {"rating": row["Rating"], "date": row["Date"]},
            id = str(i)
        )

        ids.append(str(i))
        documents.append(document)

vector_store = Chroma(                       # initializing vector store (DB)
    collection_name = "restaurant_reviews",
    persist_directory = db_location,
    embedding_function = embeddings
)

if add_documents:
    vector_store.add_documents(documents, ids = ids)

# connecting vector store & LLM
# this retriever allows us to grab relevant reviews based on a user's question

retriever = vector_store.as_retriever(
    search_kwargs = {"k":5}            # look for 5 reviews
)