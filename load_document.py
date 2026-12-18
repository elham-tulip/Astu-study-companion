
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

# 1. Load the PDF
documents = SimpleDirectoryReader(
    input_dir="data"
).load_data()

# 2. Create a text splitter
splitter = SentenceSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# 3. Split documents into chunks
nodes = splitter.get_nodes_from_documents(documents)

# 4. Display the results
print("Documents loaded:", len(documents))
print("Chunks created:", len(nodes))

print("\nFirst chunk:")
print(nodes[0].text)
