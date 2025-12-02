# install libraries (run once)
# pip install sentence-transformers

from sentence_transformers import SentenceTransformer, util

# Load a pretrained embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Two example sentences       
sentence1 = "Odoo is a powerful open-source ERP system."
sentence2 = "Odoo helps manage business operations efficiently."

# Convert sentences to embeddings (vectors)
embedding1 = model.encode(sentence1, convert_to_tensor=True)
embedding2 = model.encode(sentence2, convert_to_tensor=True)

# Compute cosine similarity
similarity = util.cos_sim(embedding1, embedding2)

print(f"Cosine Similarity: {similarity.item():.4f}")
