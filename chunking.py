
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

# Load our PDF
documents = SimpleDirectoryReader(
    input_dir="data"
).load_data()

# Divide text into smaller chunks
splitter = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50
)

nodes = splitter.get_nodes_from_documents(documents)

# Display results
print("Total chunks:", len(nodes))
print("\nFirst chunk:")
print(nodes[0].text)
