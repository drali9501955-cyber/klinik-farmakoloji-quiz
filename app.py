import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Literal, Tuple

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

# =====================================================================
# Klinik Farmakoloji Sınav Stüdyosu (Map-Reduce Full Coverage)
# =====================================================================
OWNER_NAME = os.getenv("QUIZ_OWNER_NAME", "Öğrenci")
APP_TITLE = "Klinik Farmakoloji Sınav Stüdyosu"

st.set_page_config(
    page_title="Klinik Farmakoloji Quiz",
    page_icon="🧬",
    layout="wide",
)


class QuizQuestion(BaseModel):
    topic: str = Field(..., description="Klinik veya farmakolojik konu başlığı")
    question_type: Literal["case_vignette", "ddi", "dosing", "standard_recall"]
    difficulty: Literal["easy", "medium", "hard"]
    vignette_or_stem: str = Field(..., description="Klinik vaka metni veya soru kökü")
    options: List[str] = Field(..., min_length=4, max_length=4)
    correct_index: int = Field(..., ge=0, le=3)
    rationale: str = Field(..., description="Doğru yanıtın gerekçesi ve diğer şıkların neden elendiği")
    clinical_pearl: str = Field(..., description="Sınav ve sözlü tekrar için kısa klinik özet")
    source_hint: str = Field(..., description="Yüklenen dosyadaki sayfa numarası veya bölüm adı")


class QuizPayload(BaseModel):
    questions: List[QuizQuestion]


DIFFICULTY_MAP = {
    "Kolay": "easy",
    "Orta": "medium",
    "Zor": "hard",
}


def file_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


@st.cache_data(show_spinner=False)
def extract_pdf_pages_cached(file_hash: str, raw_bytes: bytes) -> List[Tuple[int, str]]:
    """يستخرج كل صفحات PDF النصي بالترتيب مع الكاش."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name
    try:
        reader = PdfReader(tmp_path)
        pages: List[Tuple[int, str]] = []
        for i, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            pages.append((i, txt))
        return pages
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def chunk_pages(pages: List[Tuple[int, str]], pages_per_chunk: int = 12, max_chars: int = 14000) -> List[str]:
    """يقسّم صفحات الملف إلى مقاطع منتظمة تغطي كامل الملف."""
    chunks: List[str] = []
    cur_lines: List[str] = []
    cur_chars = 0
    count_in_chunk = 0

    for page_no, txt in pages:
        if not txt:
            continue
        block = f"[Sayfa {page_no}]\n{txt}"
        if (count_in_chunk >= pages_per_chunk or cur_chars + len(block) > max_chars) and cur_lines:
            chunks.append("\n\n".join(cur_lines))
            cur_lines = []
            cur_chars = 0
            count_in_chunk = 0
        cur_lines.append(block)
        cur_chars += len(block)
        count_in_chunk += 1

    if cur_lines:
        chunks.append("\n\n".join(cur_lines))
    return chunks


def upload_scanned_fallback(client: genai.Client, raw_bytes: bytes, suffix: str):
    """يرفع الملفات المصورة/غير النصية وينتظر جاهزيتها."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name
    try:
        uploaded = client.files.upload(file=tmp_path)
        for _ in range(15):
            info = client.files.get(name=uploaded.name)
            state = getattr(info, "state", None)
            if str(state).endswith("ACTIVE") or state == "ACTIVE":
                return info
            time.sleep(1)
        return uploaded
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def prepare_full_material(client: genai.Client, uploaded_files, refs_dir: Path) -> Tuple[List[str], list]:
    all_chunks: List[str] = []
    uploaded_refs = []
    sources = []

    if refs_dir.exists():
        for p in sorted(refs_dir.glob("*.pdf")):
            sources.append((p.name, p.read_bytes(), ".pdf"))

    for f in uploaded_files or []:
        suffix = Path(f.name).suffix.lower() or ".pdf"
        sources.append((f.name, f.getvalue(), suffix))

    for name, raw_bytes, suffix in sources:
        if suffix == ".pdf":
            h = file_sha256(raw_bytes)
            pages = extract_pdf_pages_cached(h, raw_bytes)
            non_empty_chars = sum(len(t) for _, t in pages)
            if non_empty_chars >= 250:
                file_chunks = chunk_pages(pages, pages_per_chunk=12, max_chars=14000)
                all_chunks.extend([f"=== {name} (Bölüm {i+1}/{len(file_chunks)}) ===\n{c}" for i, c in enumerate(file_chunks)])
                continue
        ref = upload_scanned_fallback(client, raw_bytes, suffix)
        uploaded_refs.append(ref)

    return all_chunks, uploaded_refs


def summarize_chunk(api_key: str, model_name: str, chunk_text: str) -> str:
    """يلخّص كل جزء بسرعة مع حفظ أرقام الصفحات والنقاط السريرية المهمة."""
    client = genai.Client(api_key=api_key)
    prompt = f"""
Aşağıdaki ders notu bölümünü Türkçe olarak en önemli klinik/farmakolojik noktaları koruyarak kısa maddeler halinde özetle.
İlaç adları, mekanizmalar, doz/böbrek-karaciğer ayarlamaları, etkileşimler, kontrendikasyonlar ve [Sayfa X] numaralarını MUTLAKA koru.

BÖLÜM:
{chunk_text}
"""
    fallback_models = [model_name, "gemini-3.8-flash", "gemini-2.5-flash"]
    tried = []
    models_to_try = [m for m in fallback_models if m not in tried and not tried.append(m)]

    for m in models_to_try:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                return (resp.text or "").strip()
            except Exception as exc:
                msg = str(exc)
                if "503" in msg or "UNAVAILABLE" in msg or "429" in msg:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
    return chunk_text[:1500]


def distribute_counts(total: int, buckets: int) -> List[int]:
    if buckets <= 0:
        return []
    base, rem = divmod(total, buckets)
    counts = [base + (1 if i < rem else 0) for i in range(buckets)]
    return [c for c in counts if c > 0]


def call_gemini_chunk(
    api_key: str,
    model_name: str,
    mode: str,
    difficulty_tr: str,
    num_questions: int,
    focus_areas: List[str],
    chunk_text: str,
    uploaded_refs: list,
) -> List[QuizQuestion]:
    client = genai.Client(api_key=api_key)
    diff_code = DIFFICULTY_MAP[difficulty_tr]
    temperature = 0.35 if difficulty_tr == "Zor" else 0.55

    style_rules = (
        "Üniversite düzeyinde vaka, lab, eGFR/Child-Pugh, DDI ve doz ayarlama soruları üret."
        if mode == "Üniversite Sınav Simülasyonu"
        else "Standart alıştırma soruları (MOA, ilk seçenek, yan etki, kontrendikasyon) üret."
    )
    focus_str = ", ".join(focus_areas) if focus_areas else "Bu bölümdeki tüm konular"

    prompt = f"""
Sen Klinik Farmakoloji sınavı hazırlayan bir öğretim üyesisin.
Aşağıdaki bölümden {num_questions} adet 4 şıklı çoktan seçmeli soru üret.
Tüm metinler YALNIZCA Türkçe olsun. Zorluk: {difficulty_tr} ({diff_code}). Odak: {focus_str}.
{style_rules}
Kaynakta sayfa numarasını source_hint alanına yaz.

BÖLÜM METNİ:
{chunk_text}
"""
    contents = [*uploaded_refs, prompt] if (uploaded_refs and not chunk_text) else prompt
    fallback_models = [model_name, "gemini-3.8-flash", "gemini-2.5-flash"]
    tried = []
    models_to_try = [m for m in fallback_models if m not in tried and not tried.append(m)]

    last_err = None
    for m in models_to_try:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=QuizPayload,
                        temperature=temperature,
                    ),
                )
                payload = QuizPayload.model_validate(json.loads(resp.text))
                return payload.questions
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                if "503" in msg or "UNAVAILABLE" in msg or "429" in msg:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
    raise last_err


def generate_full_coverage_quiz(
    api_key: str,
    model_name: str,
    mode: str,
    difficulty_tr: str,
    total_questions: int,
    focus_areas: List[str],
    chunks: List[str],
    uploaded_refs: list,
    progress_bar,
    status_text,
) -> List[QuizQuestion]:
    if not chunks:
        status_text.text("Taranmış dosya üzerinden sorular hazırlanıyor...")
        qs = call_gemini_chunk(
            api_key, model_name, mode, difficulty_tr, total_questions, focus_areas, "", uploaded_refs
        )
        progress_bar.progress(1.0)
        return qs

    # إذا كان عدد الأجزاء أكبر من عدد الأسئلة -> نلخص كل الأجزاء (Map) ثم نولّد الأسئلة من الملخصات (Reduce)
    if len(chunks) > total_questions:
        summaries: List[str] = [""] * len(chunks)
        done = 0
        max_workers = min(3, len(chunks))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(summarize_chunk, api_key, model_name, chk): idx
                for idx, chk in enumerate(chunks)
            }
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                summaries[idx] = fut.result()
                done += 1
                progress_bar.progress((done / len(chunks)) * 0.6)
                status_text.text(f"Dosyanın tamamı özetleniyor: {done} / {len(chunks)}")

        combined_summary = "\n\n---\n\n".join(
            [f"[Bölüm {i+1}]\n{s}" for i, s in enumerate(summaries)]
        )
        status_text.text("Tüm bölümlerin özetinden dengeli sorular üretiliyor...")
        qs = call_gemini_chunk(
            api_key, model_name, mode, difficulty_tr, total_questions, focus_areas, combined_summary, []
        )
        progress_bar.progress(1.0)
        return qs[:total_questions]

    # إذا كان عدد الأجزاء أقل أو يساوي عدد الأسئلة -> نوزّع الأسئلة بالتساوي على كل الأجزاء
    counts = distribute_counts(total_questions, len(chunks))
    tasks = list(zip(chunks, counts))
    collected: List[QuizQuestion] = []

    max_workers = min(3, len(tasks))
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                call_gemini_chunk,
                api_key,
                model_name,
                mode,
                difficulty_tr,
                cnt,
                focus_areas,
                chk,
                [],
            )
            for chk, cnt in tasks
        ]
        for fut in as_completed(futures):
            qs = fut.result()
            collected.extend(qs)
            completed += 1
            progress_bar.progress(completed / len(tasks))
            status_text.text(f"Bölümler işleniyor: {completed} / {len(tasks)}")

    return collected[:total_questions]


def build_markdown_report(quiz: list, answers: dict) -> str:
    lines = ["# Klinik Farmakoloji Sınav Raporu", ""]
    score = 0
    for i, q in enumerate(quiz):
        ok = answers.get(i, -1) == q["correct_index"]
        if ok:
            score += 1
        lines.append(f"## Soru {i + 1} ({q['topic']} | {q['difficulty']}) — {'✅' if ok else '❌'}")
        lines.append(q["vignette_or_stem"])
        for j, opt in enumerate(q["options"]):
            marker = " (Doğru Yanıt)" if j == q["correct_index"] else ""
            lines.append(f"- {chr(65 + j)}. {opt}{marker}")
        lines.append(f"**Kaynak:** {q['source_hint']}")
        lines.append(f"**Gerekçe:** {q['rationale']}")
        lines.append(f"**Klinik İpucu:** {q['clinical_pearl']}")
        lines.append("")
    lines.insert(1, f"**Puan:** {score} / {len(quiz)}\n")
    return "\n".join(lines)


st.title(f"🧬 {APP_TITLE}")

with st.sidebar:
    api_key = st.text_input("Gemini API Anahtarı", value=os.getenv("GEMINI_API_KEY", ""), type="password")
    model_name = st.selectbox("Model", ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash"], index=0)

    use_custom_model = st.checkbox("Özel model adı kullan", value=False)
    if use_custom_model:
        raw_custom = st.text_input("Özel Model Adı", value="").strip()
        cleaned_model = raw_custom.removeprefix("models/").strip()
        if cleaned_model and all(c.isalnum() or c in "-._" for c in cleaned_model):
            model_name = cleaned_model

    mode = st.radio("Sınav Modu", ["Üniversite Sınav Simülasyonu", "Standart Alıştırma"])
    difficulty = st.select_slider("Zorluk Seviyesi", options=["Kolay", "Orta", "Zor"], value="Orta")
    num_questions = st.slider("Soru Sayısı", min_value=3, max_value=30, value=10)

    focus_areas = st.multiselect(
        "Klinik Odak Alanları (İsteğe Bağlı)",
        [
            "Kardiyoloji ve Antikoagülanlar",
            "Enfeksiyon Hastalıkları ve Akılcı Antibiyotik",
            "Renal ve Hepatik Doz Ayarlama",
            "İlaç-İlaç Etkileşimleri",
            "Otonom / SSS ve Psikiyatri",
            "Endokrin ve Gebelik Güvenliği",
            "Toksikoloji ve Antidotlar",
        ],
        default=[],
    )

    uploaded_files = st.file_uploader(
        "Konu Dosyası Yükle (Her boyutta PDF / Görsel)",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )

if st.button("Dosyanın Tamamından Sınav Oluştur", type="primary"):
    if not api_key:
        st.error("Lütfen önce Gemini API anahtarını girin.")
    elif not uploaded_files and not Path("refs").exists():
        st.warning("Lütfen konu dosyasını yükleyin.")
    else:
        client = genai.Client(api_key=api_key)
        progress = st.progress(0.0)
        status = st.empty()
        status.text("Dosya bölümlere ayrılıyor...")

        chunks, uploaded_refs = prepare_full_material(client, uploaded_files, Path("refs"))
        st.info(f"Toplam okunan metin bölümü: {len(chunks)} | Taranmış dosya: {len(uploaded_refs)}")

        questions = generate_full_coverage_quiz(
            api_key=api_key,
            model_name=model_name,
            mode=mode,
            difficulty_tr=difficulty,
            total_questions=num_questions,
            focus_areas=focus_areas,
            chunks=chunks,
            uploaded_refs=uploaded_refs,
            progress_bar=progress,
            status_text=status,
        )
        st.session_state["quiz"] = [q.model_dump() for q in questions]
        st.session_state["answers"] = {}
        st.session_state["submitted"] = False
        status.text("Tamamlandı!")

quiz = st.session_state.get("quiz", [])

if quiz:
    for idx, q in enumerate(quiz):
        st.subheader(f"Soru {idx + 1} — {q['topic']} ({q['difficulty']})")
        st.write(q["vignette_or_stem"])
        choice = st.radio(
            "Yanıtınızı seçin:",
            options=list(range(4)),
            format_func=lambda i, opts=q["options"]: f"{chr(65 + i)}. {opts[i]}",
            key=f"q_{idx}",
            index=st.session_state["answers"].get(idx, 0),
        )
        st.session_state["answers"][idx] = choice
        st.divider()

    if st.button("Sınavı Teslim Et ve Değerlendir", type="secondary"):
        st.session_state["submitted"] = True

if st.session_state.get("submitted"):
    answers = st.session_state.get("answers", {})
    rows = []
    score = 0

    for idx, q in enumerate(quiz):
        ok = answers.get(idx, -1) == q["correct_index"]
        if ok:
            score += 1
        rows.append(
            {
                "Katılımcı": OWNER_NAME,
                "Soru": idx + 1,
                "Konu": q["topic"],
                "Tür": q["question_type"],
                "Kaynak": q["source_hint"],
                "Doğru": ok,
            }
        )
        st.markdown(f"### Soru {idx + 1}: {'✅ Doğru' if ok else '❌ Yanlış'}")
        st.write(f"**Doğru Yanıt:** {chr(65 + q['correct_index'])}. {q['options'][q['correct_index']]}")
        st.write(f"**Kaynak:** {q['source_hint']}")
        st.write(f"**Gerekçe:** {q['rationale']}")
        st.info(f"**Klinik İpucu:** {q['clinical_pearl']}")

    pct = (score / len(quiz)) * 100
    st.metric("Genel Başarı", f"{score} / {len(quiz)}", f"{pct:.1f}%")
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)

    md_report = build_markdown_report(quiz, answers)
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("Raporu İndir (Markdown)", md_report.encode("utf-8"), "rapor.md", "text/markdown")
    with col2:
        st.download_button("Tabloyu İndir (CSV)", df.to_csv(index=False).encode("utf-8"), "sonuclar.csv", "text/csv")