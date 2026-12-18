
from pypdf import PdfReader

reader = PdfReader("data/chapter2.pdf")

print("Total pages:", len(reader.pages))

for i, page in enumerate(reader.pages):
    text = page.extract_text()

    print(f"\n--- Page {i + 1} ---")

    if text and text.strip():
        print(text[:500])
    else:
        print("No extractable text found.")
