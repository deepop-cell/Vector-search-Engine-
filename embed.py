import struct
import os
import numpy as np
import requests
URL = "http://localhost:11434/v1/embeddings"
MODEL = "nomic-embed-text"
def embed(texts):
    r = requests.post(URL, json={"model": MODEL, "input": texts})
# see a list is dynamic means we can append in it but not in arr 
# so first we make our list , then convert it into arr for normalisation.
    vectors=[]
    for item in r.json()["data"]:
       vectors.append(item["embedding"])# extracting items from the embeddign vector into our list .
    arr = np.array(vectors,dtype=np.float32)# converting into arr . 
    # arr has column size 768 and row size the number of text we have provided.
    lengths = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / lengths#normalsing the vectors.
    return arr
def save(path, arr):
    with open(path, "wb") as f:
        f.write(struct.pack("ii",arr.shape[0],arr.shape[1]))
        f.write(arr.tobytes())
arr = embed(["hello","dijkstra shortest path"])
print(arr.shape)                       # (2, 768)
print(arr.dtype)                       # float32
print(np.linalg.norm(arr, axis=1))     # this computes each rows length in the given arr ( for eg our array has  2 rows )
save("vectors.bin", arr)# converts our vectors into binary files . 
print(os.path.getsize("vectors.bin")) 
# basically say we have n texts , so we give those to our embeddding model
# for each text embedding model gives 768 values for dimensions in each direction . 
#we append them into vector , for n rows so vector and array have n rows and 768 columns.