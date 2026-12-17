"""
سكريبت تفاعلي لاختبار موديل التلخيص محلياً على جهازك
"""
import os
import zipfile
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_DIR = "./final_arabart_summarizer"
ZIP_FILE = "./final_arabart_summarizer.zip"

# 1. التأكد من وجود الموديل (وفك الضغط تلقائياً إذا كان ملف zip)
if not os.path.exists(MODEL_DIR):
    if os.path.exists(ZIP_FILE):
        print(f"📦 جاري فك ضغط {ZIP_FILE} تلقائياً...")
        with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
            zip_ref.extractall(".")
        print("✅ تم فك الضغط بنجاح!")
    else:
        print(f"❌ خطأ: لم يتم العثور على مجلد الموديل '{MODEL_DIR}' أو الملف المضغوط '{ZIP_FILE}'.")
        print("يرجى التأكد من وضع ملف الموديل الذي قمت بتحميله من Colab داخل هذا المجلد.")
        exit(1)

# 2. تحميل الموديل والتوكينيزر على المعالج (CPU)
print("⏳ جاري تحميل الموديل في ذاكرة الجهاز... (قد يستغرق 3-5 ثوانٍ)")
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(device)
model.eval()

# تحديد كود اللغة العربية لموديل AraBART
forced_id = None
if hasattr(tokenizer, "lang_code_to_id") and "ar_AR" in tokenizer.lang_code_to_id:
    forced_id = tokenizer.lang_code_to_id["ar_AR"]
elif hasattr(model.config, "forced_bos_token_id") and model.config.forced_bos_token_id is not None:
    forced_id = model.config.forced_bos_token_id

def summarize(text: str) -> str:
    inputs = tokenizer(
        text,
        max_length=128,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        summary_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            num_beams=4,
            min_length=8,
            max_length=45,
            no_repeat_ngram_size=2,
            early_stopping=True,
            forced_bos_token_id=forced_id
        )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()

print("\n" + "="*50)
print("🎉 الموديل جاهز للاختبار على جهازك!")
print("="*50)

# 3. وضع تفاعلي للتجربة المباشرة
while True:
    print("\n✍️  اكتب نص الشكوى للتجربة (أو اكتب 'خروج' للإنهاء):")
    complaint = input("> ").strip()
    
    if not complaint:
        continue
    if complaint in ["خروج", "exit", "quit"]:
        print("مع السلامة! 👋")
        break

    print("⏳ جاري التلخيص...")
    result = summarize(complaint)
    print("\n✨ الملخص المستخرج:")
    print(f"👉 {result}")
    print("-" * 50)
