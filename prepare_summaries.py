"""
كود توليد التلخيصات لإنشاء داتا تدريب التلخيص (Ground Truth Summaries)
باستخدام Gemini API المجاني.
"""
import os
import pandas as pd
from google import genai

# ضع الـ API Key الخاص بك هنا (يمكنك الحصول عليه مجاناً من aistudio.google.com)
API_KEY = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY")

client = genai.Client(api_key=API_KEY)

INPUT_CSV = "Training.Classification(1).csv"
OUTPUT_CSV = "Training_Summarization.csv"

def summarize_complaint(text):
    prompt = f"""
أنت مساعد ذكي لمنصة شكاوى جامعية. 
قم بتلخيص الشكوى التالية باللغة العربية في جملة واحدة قصيرة ومباشرة تلخص لب المشكلة والطلب (لا تزد عن 15 كلمة):
الشكوى: {text}
الملخص:
"""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        print(f"Error: {e}")
        return ""

print(" جاري قراءة الشكاوى...")
df = pd.read_csv(INPUT_CSV)

# يمكنك تحديد عدد الشكاوى التي تريد تلخيصها (مثلاً أول 500 أو 1000 شكوى كافية جداً لتدريب AraBART)
SAMPLE_SIZE = 500  
sample_df = df.head(SAMPLE_SIZE).copy()

print(f"🚀 جاري توليد التلخيصات لـ {SAMPLE_SIZE} شكوى...")
sample_df['summary'] = sample_df['raw_complaint'].apply(summarize_complaint)

# حفظ الملف الجديد الذي يحتوي على (raw_complaint + summary)
sample_df[['raw_complaint', 'summary']].to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
print(f" تم إنشاء ملف داتا التلخيص بنجاح: {OUTPUT_CSV}")
