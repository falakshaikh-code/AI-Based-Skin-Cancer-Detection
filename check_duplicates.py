import os
import hashlib

def get_hashes(folder):
    hashes = set()

    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                path = os.path.join(root, file)

                with open(path, "rb") as f:
                    hashes.add(hashlib.md5(f.read()).hexdigest())

    return hashes

train = get_hashes("dataset")

test = (
    get_hashes(r"C:\Users\Dell\Downloads\archive\test\benign")
    |
    get_hashes(r"C:\Users\Dell\Downloads\archive\test\malignant")
)

print("Training images:", len(train))
print("Test images:", len(test))
print("Duplicate images:", len(train & test))