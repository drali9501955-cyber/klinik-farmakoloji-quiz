import io
import json
import os
import tempfile
import time
from typing import Any, List, Optional

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

st.set_page_config(
    page_title="Klinik Farmakoloji Sınav Stüdyosu",
    page_icon="💊",
    layout="wide",
)


class QuizQuestion(BaseModel):
    question: str = Field(description="Klinik vaka veya soru metni (Türkçe)")
    options: List[str] = Field(description="4 adet seçenek (A, B, C, D)")
    correct_index: int = Field(description="Doğru seçeneğin indeksi (0-3)")
    rationale: str = Field(description="Kısa ve net gerekçe")
    clinical_pearl: str = Field(description="Klinik ipucu / doz veya etkileşim notu")
    source_hint: str = Field(description="İlgili sayfa veya bölüm ipucu")


class QuizPayload(BaseModel):
    questions: List[QuizQuestion]


def get_api_key(manual_key: str) -> str:
    if manual_key and manual_key.strip():
        return manual_key.strip()
    try:
        if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    chunks = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            chunks.append(f"[Sayfa {idx}]\n{txt}")
    return "\n\n".join(chunks)


def chunk_text(text: str, max_chars: int = 12000) -> List[str]:
    if not text:
        return []
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def generate_questions_from_text(
    client: genai.Client,
    model_name: str,
    text_chunks: List[str],
    num_questions: int,
    difficulty: str,
    sim_mode: bool,
) -> List[QuizQuestion]:
    selected_chunks = text_chunks[:4]
    context_text = "\n\n---\n\n".join(selected_chunks)
    mode_note = (
        "Üniversite Klinik Farmakoloji sınav simülasyonu yap: vaka senaryosu, eGFR/Child-Pugh doz ayarı ve DDI odaklı sorular üret."
        if sim_mode
        else "Ders notlarına dayalı çoktan seçmeli sorular üret."
    )
    prompt = f"""
{mode_note}
Zorluk seviyesi: {difficulty}
Soru sayısı: {num_questions}
Tüm metinleri ve açıklamaları Türkçe yaz. Her soruda tam 4 seçenek ve 0-3 arası correct_index olsun.

Kaynak metin:
{context_text}
"""
    resp = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.25,
            response_mime_type="application/json",
            response_schema=QuizPayload,
        ),
    )
    data = json.loads(resp.text)
    payload = QuizPayload.model_validate(data)
    return payload.questions[:num_questions]


def generate_questions_from_scanned_pdf(
    client: genai.Client,
    model_name: str,
    uploaded_file,
    num_questions: int,
    difficulty: str,
    sim_mode: bool,
) -> List[QuizQuestion]:
    suffix = os.path.splitext(uploaded_file.name)[1] or ".pdf"
    tmp_path = None
    uploaded_remote = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        uploaded_remote = client.files.upload(file=tmp_path)
        for _ in range(30):
            info = client.files.get(name=uploaded_remote.name)
            state = getattr(info, "state", None)
            if str(state).endswith("ACTIVE"):
                break
            time.sleep(1.5)

        mode_note = (
            "Üniversite Klinik Farmakoloji sınav simülasyonu yap: vaka senaryosu, doz ayarı ve DDI odaklı sorular üret."
            if sim_mode
            else "Taranmış ders dosyasından çoktan seçmeli sorular üret."
        )
        prompt = f"""
{mode_note}
Zorluk seviyesi: {difficulty}
Soru sayısı: {num_questions}
Tüm soruları Türkçe yaz. Her soruda tam 4 seçenek ve 0-3 arası correct_index olsun.
"""
        resp = client.models.generate_content(
            model=model_name,
            contents=[uploaded_remote, prompt],
            config=types.GenerateContentConfig(
                temperature=0.25,
                response_mime_type="application/json",
                response_schema=QuizPayload,
            ),
        )
        data = json.loads(resp.text)
        payload = QuizPayload.model_validate(data)
        return payload.questions[:num_questions]
    finally:
        if uploaded_remote is not None:
            try:
                client.files.delete(name=uploaded_remote.name)
            except Exception:
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


with st.sidebar:
    st.header("Ayarlar")
    manual_api_key = st.text_input("Gemini API Key", type="password")
    model_choice = st.selectbox(
        "Model",
        ["gemini-2.5-flash", "gemini-2.5-flash-lite", "custom"],
        index=0,
    )
    model_name = (
        st.text_input("Özel model adı", value="gemini-2.5-flash")
        if model_choice == "custom"
        else model_choice
    )
    num_questions = st.slider("Soru sayısı", min_value=3, max_value=25, value=10)
    difficulty = st.selectbox("Zorluk", ["Kolay", "Orta", "Zor", "Karışık"], index=1)
    sim_mode = st.checkbox("Üniversite Sınav Simülasyonu", value=True)
    uploaded_files = st.file_uploader(
        "Ders PDF dosyaları",
        type=["pdf"],
        accept_multiple_files=True,
    )

st.title("💊 Klinik Farmakoloji Sınav Stüdyosu")

api_key = get_api_key(manual_api_key)
if not api_key:
    st.info("Başlamak için sol menüden Gemini API anahtarını girin veya Streamlit Secrets içine GEMINI_API_KEY ekleyin.")

text_sections = []
scanned_files = []

if uploaded_files:
    for f in uploaded_files:
        extracted = extract_pdf_text(f)
        if len(extracted) >= 120:
            text_sections.append(extracted)
        else:
            scanned_files.append(f)

chunks = chunk_text("\n\n".join(text_sections)) if text_sections else []

col1, col2 = st.columns(2)
col1.metric("Toplam okunan metin bölümü", len(chunks))
col2.metric("Taranmış dosya", len(scanned_files))

generate_btn = st.button(
    "Dosyanın Tamamından Sınav Oluştur",
    type="primary",
    width="stretch",
    disabled=not uploaded_files or not api_key,
)

if generate_btn:
    client = genai.Client(api_key=api_key)
    questions: List[QuizQuestion] = []
    with st.spinner("Sorular hazırlanıyor..."):
        try:
            if chunks:
                questions = generate_questions_from_text(
                    client=client,
                    model_name=model_name,
                    text_chunks=chunks,
                    num_questions=num_questions,
                    difficulty=difficulty,
                    sim_mode=sim_mode,
                )
            elif scanned_files:
                questions = generate_questions_from_scanned_pdf(
                    client=client,
                    model_name=model_name,
                    uploaded_file=scanned_files[0],
                    num_questions=num_questions,
                    difficulty=difficulty,
                    sim_mode=sim_mode,
                )
            st.session_state["quiz_questions"] = [q.model_dump() for q in questions]
            st.session_state["quiz_submitted"] = False
        except Exception as exc:
            st.error(f"Sınav üretilirken hata oluştu: {exc}")

questions_data = st.session_state.get("quiz_questions", [])
if questions_data:
    user_answers = {}
    for i, q in enumerate(questions_data):
        st.subheader(f"Soru {i + 1}")
        st.write(q["question"])
        user_answers[i] = st.radio(
            "Seçiminiz:",
            options=q["options"],
            key=f"q_{i}",
            index=None,
        )
        if q.get("source_hint"):
            st.caption(f"Kaynak ipucu: {q['source_hint']}")

    if st.button("Sınavı Bitir ve Değerlendir", width="stretch"):
        st.session_state["quiz_submitted"] = True

    if st.session_state.get("quiz_submitted"):
        score = 0
        rows = []
        for i, q in enumerate(questions_data):
            correct_idx = int(q["correct_index"])
            correct_opt = q["options"][correct_idx]
            chosen = user_answers.get(i)
            is_correct = chosen == correct_opt
            if is_correct:
                score += 1
            rows.append(
                {
                    "Soru": i + 1,
                    "Durum": "Doğru" if is_correct else "Yanlış",
                    "Doğru Cevap": correct_opt,
                    "Gerekçe": q["rationale"],
                    "Klinik İpucu": q["clinical_pearl"],
                }
            )
        st.success(f"Sonuç: {score} / {len(questions_data)}")
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch")