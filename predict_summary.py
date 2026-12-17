"""
كود استخدام موديل التلخيص المدرب (AraBART Inference)
لتلخيص أي شكوى جديدة فورياً.
"""
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_PATH = "./final_arabart_summarizer"

print(" جاري تحميل موديل التلخيص...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

def summarize_complaint(text: str) -> str:
    """
    تأخذ نص الشكوى وترجع التلخيص في جملة واحدة
    """
    inputs = tokenizer(
        text,
        max_length=128,
        truncation=True,
        return_tensors="pt"
    )
    
    # توليد التلخيص (Beam Search لضمان أعلى جودة لغوية)
    summary_ids = model.generate(
        inputs["input_ids"],
        num_beams=4,
        max_length=40,
        early_stopping=True,
        no_repeat_ngram_size=2
    )
    
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

# تجربة سريعة:
if __name__ == "__main__":
    sample = "في موضوع التكليف بتاع المادة، أنا لاحظت إن الكلام اللي في التوصيف مختلف عن اللي الدكتور طالب تنفيذه. التوصيف محدد المطلوب، لكن في شروط إضافية اتحطت وكأنها جزء أصلي من التكليف."
    print("\n--- نص الشكوى الأصلية ---")
    print(sample)
    print("\n--- التلخيص المستخرج بواسطة AraBART ---")
    print(summarize_complaint(sample))
