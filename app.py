"""
منظومة الشكاوى والمقترحات الجامعية - البوابة الإدارية الذكية
تكامل نموذجين (Pipeline):
- M1 (Qwen 2.5 Instruct): تلخيص الشكوى بالعامية إلى ملخص إداري مهني + تصنيف درجة الأولوية (عاجلة / متوسطة / عادية)
- M2 (SADAT M2): تصنيف الملخص وتحديد الجهة الإدارية المختصة تلقائياً
"""
import sys
import re
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from contextlib import asynccontextmanager

# إضافة مسار M2 إلى مسارات بايثون
m2_path = Path(__file__).resolve().parent / "SADAT_M2_Integration_Only"
if str(m2_path) not in sys.path:
    sys.path.insert(0, str(m2_path))

# استيراد موديل M2 إذا كان متاحاً
try:
    from model_2.inference import load_model as load_m2, predict as predict_dept
    HAS_M2 = True
    print("✅ تم العثور على موديل M2 (التوجيه والتصنيف الإداري).")
except Exception as e:
    HAS_M2 = False
    print(f"⚠️ تنبيه: تعذر تحميل موديل M2: {e}")

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
VALID_PRIORITIES = ("عاجلة", "متوسطة", "عادية")
ml_models = {}


def classify_priority(llm_priority: str | None, original_text: str, summary_text: str) -> str:
    """تحديد درجة الأولوية بدقة عالية بالجمع بين فهم Qwen وقواعد الطوارئ الجامعية."""
    combined = f"{original_text} {summary_text}"

    # 1. مؤشرات الطوارئ القصوى والمواعيد الحرجة (عاجلة)
    urgent_signals = (
        "تجنيد", "جيش", "بكرة", "بكره", "غدا", "غداً", "النهارده", "اليوم",
        "آخر ميعاد", "اخر ميعاد", "آخر موعد", "اخر موعد", "يقفل", "هيتقفل",
        "حرمان", "هتحرم", "فصل", "طوارئ", "إسعاف", "إصابة", "تأمين طبي",
        "واقعة", "واقع", "معطل", "متعطل", "عطل", "فاينال", "امتحان نهائي",
        "فورا", "فوراً", "حالا", "حالاً", "مستعجل", "عاجل", "هنسقط", "هسقط", "هيضيع"
    )
    # 2. مؤشرات الشكاوى العامة والاستفسارات البسيطة (عادية)
    normal_signals = (
        "إعلان", "اعلان", "الإعلانات", "الاعلانات", "توضيح", "استفسار",
        "اقتراح", "مقترح", "رحلة", "رحله", "اتحاد", "نشاط", "أنشطة",
        "مشاركة", "ضوابط", "شروط", "معلومات", "معرفة"
    )
    # 3. مؤشرات المشكلات الأكاديمية والإدارية المتوسطة (متوسطة)
    medium_signals = (
        "جدول", "تعارض", "سكشن", "محاضرة", "محاضرتين", "مقرر", "مادة",
        "درجة", "درجات", "تظلم", "رأفة", "تصحيح", "تكليف", "شيت",
        "مشروع", "ميدتيرم", "كنترول", "تسجيل", "توصيف", "المعيد", "الدكتور"
    )

    has_urgent = any(k in combined for k in urgent_signals)
    has_normal = any(k in combined for k in normal_signals)
    has_medium = any(k in combined for k in medium_signals)

    if has_urgent:
        return "عاجلة"
    if has_normal and not has_medium:
        return "عادية"
    if has_medium:
        return "متوسطة"

    return llm_priority if llm_priority in VALID_PRIORITIES else "عادية"


def parse_priority_and_summary(raw_output: str, original_text: str) -> tuple[str, str]:
    """استخراج درجة الأولوية والملخص النظيف من مخرجات Qwen بشكل آمن."""
    llm_priority = None
    summary = ""

    for line in raw_output.splitlines():
        clean_line = line.strip()
        if not clean_line:
            continue
        if clean_line.startswith("الأولوية") or clean_line.startswith("الاولوية"):
            val = re.sub(r"^الأ?ولوية\s*[:：\-]?\s*", "", clean_line).strip(" []().*")
            for p in VALID_PRIORITIES:
                if p in val:
                    llm_priority = p
                    break
        elif clean_line.startswith("الملخص"):
            summary = re.sub(r"^الملخص\s*[:：\-]?\s*", "", clean_line).strip(" []\"")

    # لو الموديل لم يلتزم بالبادئة، نأخذ السطر النظيف كملخص
    if not summary:
        cleaned = re.sub(r"الأ?ولوية\s*[:：\-]?\s*(عاجلة|متوسطة|عادية)", "", raw_output)
        cleaned = re.sub(r"الملخص\s*[:：\-]?", "", cleaned).strip(" \n:-[]\"")
        summary = cleaned if cleaned else original_text[:120]

    # حماية إضافية: لو الجملة انتهت بدون علامة ترقيم بسبب حد التوكنز، نقطعها عند آخر جملة/كلمة كاملة
    if summary and summary[-1] not in ".!؟":
        last_punct = max(summary.rfind("."), summary.rfind("؟"), summary.rfind("!"))
        if last_punct > len(summary) * 0.45:
            summary = summary[: last_punct + 1].strip()
        else:
            # نحذف آخر كلمة ناقصة محتملة لو وصل للحد الأقصى
            words = summary.split()
            if len(words) > 6 and len(words[-1]) <= 3 and words[-1] not in ("في", "من", "عن", "مع", "إلى", "على", "أو", "ثم"):
                summary = " ".join(words[:-1])
            summary = summary.rstrip("،,؛ ") + "."

    priority = classify_priority(llm_priority, original_text, summary)
    return priority, summary


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. تحميل موديل M1 (Qwen 2.5)
    print("⏳ جاري تحميل موديل M1 (Qwen 2.5) في الذاكرة...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        low_cpu_mem_usage=True
    ).to(device)
    model.eval()

    ml_models["tokenizer"] = tokenizer
    ml_models["model"] = model
    ml_models["device"] = device

    # 2. تحميل موديل M2 (التصنيف)
    if HAS_M2:
        print("⏳ جاري تحميل موديل M2 (تصنيف الجهة المختصة)...")
        try:
            load_m2()
            print("✅ تم تفعيل الموديلين (M1 + M2) بنجاح!")
        except Exception as err:
            print(f"⚠️ خطأ في تحميل ملف أوزان M2: {err}")

    yield
    ml_models.clear()


app = FastAPI(title="بوابة الشكاوى الجامعية الرسمية (M1 + M2)", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ComplaintRequest(BaseModel):
    complaint_text: str = Field(..., min_length=5)


class SummaryResponse(BaseModel):
    summary: str
    department: str
    priority: str
    original_text: str
    status: str


INDEX_HTML = Path(__file__).resolve().parent / "index.html"


@app.get("/", response_class=HTMLResponse)
def home_ui():
    # الواجهة في ملف منفصل (index.html) لتسهيل تعديل التصميم دون المساس بكود الموديلات
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


@app.post("/api/summarize", response_model=SummaryResponse)
def get_complaint_summary(request: ComplaintRequest):
    try:
        tokenizer = ml_models["tokenizer"]
        model = ml_models["model"]
        device = ml_models["device"]

        # المرحلة الأولى (M1): تحديد الأولوية + تلخيص الشكوى بأسلوب إداري مقتضب
        messages = [
            {
                "role": "system",
                "content": (
                    "أنت مساعد إداري جامعي. اقرأ شكوى الطالب واكتب سطرين فقط باللغة العربية الفصحى:\n"
                    "الأولوية: (عادية أو متوسطة أو عاجلة)\n"
                    "الملخص: (جملة إدارية واحدة موجزة من 10 إلى 20 كلمة توضح المشكلة والمطلب بدون ألفاظ انفعالية)"
                )
            },
            {"role": "user", "content": request.complaint_text}
        ]

        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        model_inputs = tokenizer([prompt_text], return_tensors="pt").to(device)

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=95,
                do_sample=False
            )

        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        raw_output = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        priority, summary_text = parse_priority_and_summary(raw_output, request.complaint_text)

        # المرحلة الثانية (M2): التوجيه والتصنيف الإداري للجهة المختصة
        department = "مراجعة يدوية"
        if HAS_M2:
            try:
                department = predict_dept(summary_text)
            except Exception as e:
                print(f"M2 Prediction error: {e}")
                department = "مراجعة يدوية"

        return SummaryResponse(
            summary=summary_text,
            department=department,
            priority=priority,
            original_text=request.complaint_text,
            status="success"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"حدث خطأ أثناء المعالجة: {str(e)}")
