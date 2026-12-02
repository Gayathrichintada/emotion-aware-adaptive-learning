# Emotion-Aware Adaptive Learning Platform — 3 Hour MVP

This is a demo-ready Streamlit MVP based on the A-17 project concept.

## Core flow

Student text → Emotion Analysis → Adaptive Action → Gemini Guidance → CSV Logging → Dashboard

## Important implementation note

The supplied project material describes **BiLSTM + BERT + rule-based enhancement** for emotion detection and **Gemini** for personalized guidance. This rapid MVP uses a lightweight local rule-based five-emotion detector so the full application can be demonstrated quickly. It is intentionally structured so the trained BiLSTM/BERT inference code can be plugged into `emotion_engine.py` later.

Do not present the local keyword detector as a trained BiLSTM/BERT model.

## Run

### 1. Create environment

```bash
python -m venv venv
```

Windows PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Install

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini

Copy `.env.example` to `.env` and add your API key.

### 4. Start

```bash
streamlit run app.py
```

## Demo inputs

Confused:
> I studied recursion three times but I still don't understand it.

Frustrated:
> I have tried normalization again and again and I am getting frustrated.

Curious:
> I understand Python basics. I want to learn more about decorators.

Confident:
> I understand sorting well and I am ready for a harder challenge.

Bored:
> This topic is boring and I want a more interactive way to learn.
