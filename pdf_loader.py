from pypdf import PdfReader

def extract_text_from_pdf(file_obj):
    # file_obj is a Streamlit UploadedFile-like object (has .read())
    # We will read bytes and feed into PdfReader via a bytes buffer
    try:
        data = file_obj.read()
        reader = PdfReader(data)
        text = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
        return "\n\n".join(text)
    except Exception as e:
        # fallback: try decode and return plain text
        try:
            return data.decode("utf-8", errors="ignore")
        except:
            return ""
