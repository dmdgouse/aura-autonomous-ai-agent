# AURA — Advanced Autonomous AI Agent

A multi-specialist, tool-using AI agent for an AI class project.

## Agent architecture
- **Supervisor Agent:** understands the goal, selects tools and coordinates work.
- **Planning Specialist:** turns complex goals into actionable steps.
- **Data Analyst Specialist:** analyzes a CSV uploaded by the user.
- **Toolbox:** safe calculator, date/time, save-memory and recall-memory functions.
- **Session memory:** stores explicitly requested non-sensitive facts for the current app session.

The supervisor uses Gemini function calling to choose and invoke tools. The planning specialist is a separate model call with its own role instructions. The data analyst performs deterministic Pandas analysis. This is an actual tool-using agent architecture, not a fixed FAQ chatbot.

## Features
- Multi-step task planning
- Tool selection and execution via Gemini function calling
- Specialist-agent delegation
- CSV data profiling, missing-value checks, duplicate checks, statistics and correlations
- Safe arithmetic calculator (does not execute arbitrary Python)
- Explicit session memory
- Activity log
- Streamlit user interface

## Requirements
- Python 3.10+
- Gemini API key from https://aistudio.google.com/app/apikey

## Run locally (Windows / VS Code)
1. Extract the ZIP file.
2. Open the extracted folder in VS Code.
3. Open Terminal → New Terminal.
4. Install dependencies:
   `py -m pip install -r requirements.txt`
5. Create a folder named `.streamlit` if it does not exist.
6. Inside it, create `secrets.toml` with:
   ```toml
   GEMINI_API_KEY = "paste_your_real_key_here"
   ```
7. Start:
   `py -m streamlit run app.py`

## Deploy from GitHub
1. Create a new public GitHub repository named `aura-autonomous-ai-agent`.
2. Upload the project files: `app.py`, `requirements.txt`, `README.md`, `.gitignore`.
3. Do NOT upload `.streamlit/secrets.toml`, API keys, passwords or tokens.
4. Open https://share.streamlit.io and sign in with GitHub.
5. Select **Create app** → **Yup, I have an app**.
6. Select your repository, branch `main`, and main file path `app.py`.
7. In **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   ```
8. Click **Deploy**. Your app will be hosted at a `streamlit.app` URL.
9. To update the live app, commit and push changes to GitHub; Streamlit Community Cloud detects repository updates.

Official deployment instructions:
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Test prompts
- "Plan how to prepare and deliver my final AI project presentation."
- "Calculate (8450 * 18) / 100."
- "Remember that my current project is an autonomous AI agent built with Python."
- "Recall my current project."
- Upload a sales CSV and ask: "Analyze this dataset, find missing values and duplicates, and identify useful patterns."

## Security and limitations
- Never commit API keys or `.streamlit/secrets.toml` to GitHub.
- Session memory is temporary and clears when the app session resets.
- The calculator permits only basic arithmetic.
- CSV analysis only reads the file uploaded in the current session.
- The agent can make mistakes. Verify important results before relying on them.
- Do not give the agent unrestricted shell, file-system or account access.

## Viva explanation
"My project is AURA, an Advanced Autonomous AI Agent. It has a supervisor agent that understands the user's goal and decides which tools or specialist agents are required. A Planning Specialist creates steps for complex tasks, while a Data Analyst Specialist analyzes uploaded CSV data using Pandas. Gemini function calling connects the model to Python tools such as the calculator, date-time utility and memory functions. The agent executes tools, receives their outputs and generates a final response. Streamlit provides the interface, GitHub stores the source code, and Streamlit Community Cloud hosts the live application."
