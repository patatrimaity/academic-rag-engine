import os
from langchain_community.document_loaders import PyPDFLoader

def run_pipeline():
    print("--- Starting Document Ingestion Pipeline ---")
    
    pdf_path = "sample.pdf"
    
    # Check if file exists
    if not os.path.exists(pdf_path):
        print(f"Error: Could not find '{pdf_path}' in your folder!")
        return

    print(f"Loading file: {pdf_path}...")
    
    # Initialize the PDF reader tool
    loader = PyPDFLoader(pdf_path)
    
    # Extract data page-by-page
    pages = loader.load()
    
    # Verify the output
    total_pages = len(pages)
    print(f"Success! PDF loaded cleanly.")
    print(f"Total Pages Extracted: {total_pages}")
    
    # Preview the text
    if total_pages > 0:
        print("\n--- Page 1 Preview (First 300 Characters) ---")
        print(pages[0].page_content[:300])
        print("---------------------------------------------")

if __name__ == "__main__":
    run_pipeline()