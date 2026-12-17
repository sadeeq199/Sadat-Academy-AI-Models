"""
كود استخدام الموديل المدرب (Inference) لدمجه مع منصة الشكاوى (FastAPI أو دالة بايثون عادية)
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "./final_arabert_complaint_model"

# تحميل الموديل والتوكينيزر
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

def classify_complaint(text: str) -> dict:
    """
    تأخذ نص الشكوى وترجع الجهة المختصة ونسبة الثقة (Confidence)
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        predicted_class_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][predicted_class_id].item()

    dept = model.config.id2label[predicted_class_id]
    return {
        "department": dept,
        "confidence": round(confidence * 100, 2)
    }

# تجربة سريعة:
if __name__ == "__main__":
    test_complaint = "المشكلة مش في اختيار المادة، المشكلة إن الجدول حاطط الاختياري والإجباري فوق بعض في نفس المعاد"
    result = classify_complaint(test_complaint)
    print(f"نص الشكوى: {test_complaint}")
    print(f"القسم المتوقع: {result['department']} (بنسبة ثقة {result['confidence']}%)")
