PERSONAL SLM ASSISTANT — LOCAL WEB UI (NO STREAMLIT)

This project uses your own trained Transformer model and the inference/retrieval logic from SLM.ipynb.
The interface is HTML, CSS and JavaScript. FastAPI serves the UI and runs model inference.
It is configured to listen only on 127.0.0.1, so it is not exposed as a public website.

WINDOWS SETUP
1. Install Python 3.10 or newer.
2. Extract this ZIP to a folder, for example Desktop\Personal_SLM_Local_UI.
3. Open that folder in File Explorer.
4. Click the address bar, type cmd, and press Enter.
5. Create and activate a virtual environment (recommended):
   py -m venv .venv
   .venv\Scripts\activate
6. Install packages:
   py -m pip install -r requirements.txt
   (For PyTorch, if installation fails, use the official selector at https://pytorch.org/get-started/locally/)
7. Start the local app:
   py -m uvicorn app:app --host 127.0.0.1 --port 8000
8. Open this address in your browser:
   http://127.0.0.1:8000
9. To stop the server, return to CMD and press Ctrl+C.

IMPORTANT
- Keep the personal_slm_export folder beside app.py. Do not rename its files.
- The resume JSON is included because your SLM notebook's QA pipeline uses it for grounded retrieval and verification.
- Do not upload this folder or ZIP to GitHub or share it; it contains personal resume information and trained weights.
- This is a local-only app. Do not change the host from 127.0.0.1 to 0.0.0.0 unless you understand the security implications.
- This package has not been verified on your specific Windows/Python installation. If an error appears, send the full error text or screenshot.

UI UPDATE
- Responsive layout for desktop, tablet and mobile screen sizes.
- Mobile header includes a New Conversation shortcut.
- Larger touch-friendly controls, clearer chat bubbles and improved spacing.
- Suggested questions, loading feedback, and keyboard support are included.
- On a phone, open the same local address only if the phone can reach the computer on the same network; this app is intentionally bound to 127.0.0.1, so it is designed for use on the computer running it. It is not a public or network-hosted app.
