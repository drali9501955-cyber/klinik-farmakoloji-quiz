import hashlib
import io
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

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
    question: str = Field(description="Klinik vaka veya çoktan seçmeli soru (Türkçe)")
    options: List[str] = Field(description="Tam 4 seçenek (A, B, C, D)")
    correct_index: int = Field(description="Doğru seçeneğin indeksi (0-3)")
    rationale: str = Field(description="Kısa, net ve kanıta dayalı gerekçe")
    clinical_pearl: str = Field(description="Doz ayarı (eGFR/Child-Pugh), DDI veya klinik not")
    source_hint: str = Field(description="Dosya adı ve sayfa/bölüm ipucu")


class QuizPayload(BaseModel):
    questions: List[QuizQuestion]


class ChunkSummary(BaseModel):
    summary: str = Field(description="Klinik farmakoloji odaklı özlü ders özeti")
    key_drugs_and_ddi: List[str] = Field(default_factory=list)


def resolve_api_key(manual_key: str) -> str:
    if manual_key and manual_key.strip():
        return manual_key.strip()
    try:
        secrets_obj = getattr(st, "secrets", None)
        if secrets_obj is not None and "GEMINI_API_KEY" in secrets_obj:
            val = str(secrets_obj["GEMINI_API_KEY"]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def compute_upload_hash(uploaded_file) -> str:
    data = uploaded_file.getvalue()
    return hashlib.sha256(data).hexdigest()[:16]


def extract_pdf_pages(uploaded_file) -> Tuple[List[Tuple[int, str]], bool]:
    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
    pages: List[Tuple[int, str]] = []
    total_chars = 0
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append((idx, txt))
            total_chars += len(txt)
    is_scanned = len(reader.pages) > 0 and total_chars < 150
    return pages, is_scanned


def build_text_chunks(
    file_entries: List[Tuple[str, List[Tuple[int, str]]]],
    max_chars: int = 10000,
) -> List[dict]:
    chunks: List[dict] = []
    for filename, pages in file_entries:
        buf: List[str] = []
        buf_chars = 0
        start_page: Optional[int] = None
        end_page: Optional[int] = None

        for page_num, text in pages:
            entry = f"[Sayfa {page_num}]\n{text}"
            if buf and buf_chars + len(entry) > max_chars:
                chunks.append(
                    {
                        "file": filename,
                        "pages": f"{start_page}-{end_page}",
                        "text": "\n\n".join(buf),
                    }
                )
                buf = []
                buf_chars = 0
                start_page = None

            if start_page is None:
                start_page = page_num
            end_page = page_num
            buf.append(entry)
            buf_chars += len(entry)

        if buf:
            chunks.append(
                {
                    "file": filename,
                    "pages": f"{start_page}-{end_page}",
                    "text": "\n\n".join(buf),
                }
            )
    return chunks


def call_with_retry(fn, retries: int = 3, base_delay: float = 1.5):
    last_exc = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if attempt < retries - 1 and any(
                k in msg for k in ("429", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
            ):
                time.sleep(base_delay * (2**attempt))
                continue
            raise
    raise last_exc


def summarize_chunk_map(
    api_key: str,
    model_name: str,
    chunk: dict,
) -> str:
    def _run():
        client = genai.Client(api_key=api_key)
        prompt = f"""
Aşağıdaki Klinik Farmakoloji ders bölümünü sınav hazırlığı için özetle.
Odak: etki mekanizması, endikasyon, kontrendikasyon, eGFR/Child-Pugh doz ayarlaması, kritik DDI ve toksisite.
Kaynak: {chunk['file']} (Sayfa {chunk['pages']})

Metin:
{chunk['text']}
"""
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.15,
                response_mime_type="application/json",
                response_schema=ChunkSummary,
            ),
        )
        parsed = ChunkSummary.model_validate(json.loads(resp.text))
        ddi_line = "; ".join(parsed.key_drugs_and_ddi[:8])
        return f"[{chunk['file']} | s.{chunk['pages']}]\n{parsed.summary}\nKritik İlaç/DDI: {ddi_line}"

    return call_with_retry(_run)


def generate_questions_from_context(
    api_key: str,
    model_name: str,
    context_text: str,
    num_questions: int,
    difficulty: str,
    sim_mode: bool,
) -> List[QuizQuestion]:
    def _run():
        client = genai.Client(api_key=api_key)
        mode_instruction = (
            "Üniversite Klinik Farmakoloji sınav simülasyonu: gerçekçi hasta senaryoları, "
            "böbrek/karaciğer yetmezliğinde doz modifikasyonu, ilaç-ilaç etkileşimleri (DDI) ve çeldiriciler kullan."
            if sim_mode
            else "Ders içeriğini kapsayan net çoktan seçmeli sorular üret."
        )
        prompt = f"""
{mode_instruction}
Zorluk seviyesi: {difficulty}
İstenen soru sayısı: {num_questions}
Tüm alanları Türkçe yaz. Her soruda tam 4 seçenek (options) ve 0-3 arası doğru correct_index bulunsun.
rationale ve clinical_pearl alanlarını özlü tut.

Kaynak Materyal:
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
        payload = QuizPayload.model_validate(json.loads(resp.text))
        return payload.questions[:num_questions]

    return call_with_retry(_run)


def generate_questions_from_scanned(
    api_key: str,
    model_name: str,
    uploaded_file,
    num_questions: int,
    difficulty: str,
    sim_mode: bool,
    wait_timeout_sec: int = 60,
) -> List[QuizQuestion]:
    suffix = Path(uploaded_file.name).suffix or ".pdf"
    tmp_path: Optional[str] = None
    remote_file = None
    client = genai.Client(api_key=api_key)
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        remote_file = client.files.upload(file=tmp_path)
        deadline = time.monotonic() + wait_timeout_sec
        while time.monotonic() < deadline:
            info = client.files.get(name=remote_file.name)
            state_str = str(getattr(info, "state", ""))
            if state_str.endswith("ACTIVE"):
                break
            if state_str.endswith("FAILED"):
                raise RuntimeError("Taranmış PDF dosyası Gemini tarafında işlenemedi.")
            time.sleep(2.0)

        mode_instruction = (
            "Üniversite Klinik Farmakoloji sınav simülasyonu: vaka senaryosu, doz ayarı ve DDI odaklı sorular üret."
            if sim_mode
            else "Taranmış ders dosyasından çoktan seçmeli sorular üret."
        )
        prompt = f"""
{mode_instruction}
Zorluk seviyesi: {difficulty}
İstenen soru sayısı: {num_questions}
Tüm alanları Türkçe yaz. Her soruda tam 4 seçenek ve 0-3 arası correct_index olsun.
source_hint alanına dosya adını ({uploaded_file.name}) ve ilgili bölümü yaz.
"""
        resp = call_with_retry(
            lambda: client.models.generate_content(
                model=model_name,
                contents=[remote_file, prompt],
                config=types.GenerateContentConfig(
                    temperature=0.25,
                    response_mime_type="application/json",
                    response_schema=QuizPayload,
                ),
            )
        )
        payload = QuizPayload.model_validate(json.loads(resp.text))
        return payload.questions[:num_questions]
    finally:
        if remote_file is not None:
            try:
                client.files.delete(name=remote_file.name)
            except Exception:
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


with st.sidebar:
    st.header("Ayarlar ve API")
    manual_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Kendi anahtarınızı girin; boş bırakılırsa Secrets veya ortam değişkeni kontrol edilir.",
    )
    model_preset = st.selectbox(
        "Model",
        [
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "custom",
        ],
        index=0,
    )
    model_name = (
        st.text_input("Özel model adı", value="gemini-3.5-flash-lite").strip()
        if model_preset == "custom"
        else model_preset
    )
    num_questions = st.slider("Soru sayısı", min_value=3, max_value=30, value=12)
    difficulty = st.selectbox("Zorluk", ["Kolay", "Orta", "Zor", "Karışık"], index=1)
    sim_mode = st.checkbox("Üniversite Sınav Simülasyonu", value=True)
    use_map_reduce = st.checkbox(
        "Uzun PDF'lerde Özetleme (Map-Reduce)",
        value=True,
        help="Çoklu metin bloklarını önce özetleyerek bağlam kaybını azaltır.",
    )
    max_workers = st.slider("Paralel işçi sayısı", min_value=1, max_value=4, value=2)
    uploaded_files = st.file_uploader(
        "Klinik Farmakoloji PDF dosyaları",
        type=["pdf"],
        accept_multiple_files=True,
    )

st.title("💊 Klinik Farmakoloji Sınav Stüdyosu")

api_key = resolve_api_key(manual_api_key)
if not api_key:
    st.warning(
        "API anahtarı bulunamadı. Sol menüye Gemini API Key girin veya "
        "Streamlit Secrets içinde `GEMINI_API_KEY` tanımlayın."
    )

text_file_entries: List[Tuple[str, List[Tuple[int, str]]]] = []
scanned_files = []
file_signatures = []

if uploaded_files:
    for f in uploaded_files:
        sig = f"{f.name}:{compute_upload_hash(f)}"
        file_signatures.append(sig)
        pages, is_scanned = extract_pdf_pages(f)
        if is_scanned:
            scanned_files.append(f)
        else:
            text_file_entries.append((f.name, pages))

chunks = build_text_chunks(text_file_entries) if text_file_entries else []

m1, m2, m3 = st.columns(3)
m1.metric("Metin bölümü (chunk)", len(chunks))
m2.metric("Taranmış dosya", len(scanned_files))
m3.metric("Aktif model", model_name or "-")

generate_clicked = st.button(
    "Dosyanın Tamamından Sınav Oluştur",
    type="primary",
    width="stretch",
    disabled=not uploaded_files or not api_key or not model_name,
)

if generate_clicked:
    progress = st.progress(0, text="Kaynaklar hazırlanıyor...")
    try:
        questions: List[QuizQuestion] = []

        if chunks:
            if use_map_reduce and len(chunks) > 1:
                summaries: List[Optional[str]] = [None] * len(chunks)
                done_count = 0
                with ThreadPoolExecutor(max_workers=min(max_workers, len(chunks))) as pool:
                    futures = {
                        pool.submit(summarize_chunk_map, api_key, model_name, ch): i
                        for i, ch in enumerate(chunks)
                    }
                    for fut in as_completed(futures):
                        idx = futures[fut]
                        summaries[idx] = fut.result()
                        done_count += 1
                        pct = int(10 + 60 * (done_count / len(chunks)))
                        progress.progress(
                            pct, text=f"Bölümler özetleniyor ({done_count}/{len(chunks)})..."
                        )
                context_payload = "\n\n---\n\n".join(s for s in summaries if s)
            else:
                progress.progress(35, text="Metin bağlamı birleştiriliyor...")
                context_payload = "\n\n---\n\n".join(
                    f"[{c['file']} | s.{c['pages']}]\n{c['text']}" for c in chunks[:6]
                )

            progress.progress(75, text="Sorular üretiliyor...")
            questions = generate_questions_from_context(
                api_key=api_key,
                model_name=model_name,
                context_text=context_payload,
                num_questions=num_questions,
                difficulty=difficulty,
                sim_mode=sim_mode,
            )
        elif scanned_files:
            progress.progress(30, text="Taranmış PDF yükleniyor ve analiz ediliyor...")
            questions = generate_questions_from_scanned(
                api_key=api_key,
                model_name=model_name,
                uploaded_file=scanned_files[0],
                num_questions=num_questions,
                difficulty=difficulty,
                sim_mode=sim_mode,
            )

        progress.progress(100, text="Tamamlandı.")
        st.session_state["quiz_questions"] = [q.model_dump() for q in questions]
        st.session_state["quiz_submitted"] = False
        st.session_state["quiz_sig"] = "|".join(file_signatures)
    except Exception as exc:
        st.error(f"Sınav üretilirken hata oluştu: {exc}")

questions_list = st.session_state.get("quiz_questions", [])
if questions_list:
    st.divider()
    selected_answers = {}
    for idx, q in enumerate(questions_list):
        st.subheader(f"Soru {idx + 1}")
        st.write(q["question"])
        selected_answers[idx] = st.radio(
            "Seçiminiz:",
            options=q["options"],
            index=None,
            key=f"ans_{st.session_state.get('quiz_sig', '')}_{idx}",
        )
        if q.get("source_hint"):
            st.caption(f"Kaynak: {q['source_hint']}")

    if st.button("Sınavı Bitir ve Değerlendir", width="stretch"):
        st.session_state["quiz_submitted"] = True

    if st.session_state.get("quiz_submitted"):
        correct_count = 0
        report_rows = []
        for idx, q in enumerate(questions_list):
            c_idx = int(q["correct_index"])
            opts = q["options"]
            correct_opt = opts[c_idx] if 0 <= c_idx < len(opts) else opts[0]
            user_opt = selected_answers.get(idx)
            ok = user_opt == correct_opt
            if ok:
                correct_count += 1
            report_rows.append(
                {
                    "Soru": idx + 1,
                    "Durum": "Doğru" if ok else "Yanlış",
                    "Seçiminiz": user_opt or "-",
                    "Doğru Cevap": correct_opt,
                    "Gerekçe": q["rationale"],
                    "Klinik İpucu": q["clinical_pearl"],
                    "Kaynak": q.get("source_hint", ""),
                }
            )

        st.success(f"Sonuç: {correct_count} / {len(questions_list)}")
        df_report = pd.DataFrame(report_rows)
        st.dataframe(df_report, width="stretch")

        csv_bytes = df_report.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Sonuçları CSV Olarak İndir",
            data=csv_bytes,
            file_name="klinik_farmakoloji_sinav_sonucu.csv",
            mime="text/csv",
            width="stretch",
        )