# All-in-One AI Studio — Cloud MVP 0.2

A browser-based AI chat MVP with a premium dark interface and selectable Groq models.

## What is included
- Responsive browser interface
- AI chat with conversation context during the current browser session
- Model selector
- FastAPI backend and health endpoint
- Server-side Groq API key (never place your key in frontend files)
- Optional shared access code
- Render deployment blueprint

## Important scope note
This is the first cloud MVP: AI chat and model selection only. It does not yet include image/video generation, PDF/PPTX/Excel creation, user accounts, billing, persistent chat history, or autonomous agents. Those require additional integrations and development.

## Deploy on Render
1. Upload the contents of this project folder to a GitHub repository (upload the files inside the folder, not the ZIP itself).
2. Create a Groq API key at https://console.groq.com/keys.
3. Open https://dashboard.render.com/ and choose **New + → Blueprint**.
4. Connect your GitHub repository and deploy the `render.yaml` blueprint.
5. In the Render service environment settings, add `GROQ_API_KEY` with your real key. Optionally set `APP_ACCESS_CODE` to a private code.
6. Save changes and redeploy if Render asks. Render will provide the public `onrender.com` URL after deployment.

## Local run (optional)
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# Set GROQ_API_KEY in your terminal environment, then:
uvicorn main:app --reload
```
Open http://127.0.0.1:8000.

## Security
- Do not upload `.env` files or real API keys to GitHub.
- Add secrets only in Render's Environment settings.
- A free web service may sleep after inactivity and take time to wake up.
- Model availability depends on your Groq account and current provider catalog. If a model is unavailable, update the `MODELS` list in `main.py` to a model enabled for your account.
