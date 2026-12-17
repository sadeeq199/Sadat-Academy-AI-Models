"""
كود تدريب موديل AraBART على تلخيص الشكاوى (Summarization Fine-Tuning)
"""
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)

# 1. إعداد المسارات واسم الموديل
DATA_FILE = "Training_Summarization.csv"
MODEL_NAME = "moussaKam/arabart"  # الموديل العربي المخصص للتلخيص

print(" جاري تحميل داتا التلخيص...")
df = pd.read_csv(DATA_FILE)

# التأكد من وجود الأعمدة المطلوبة
df = df.dropna(subset=['raw_complaint', 'summary'])
df['text'] = df['raw_complaint'].astype(str)
df['summary'] = df['summary'].astype(str)

# تقسيم البيانات إلى Train و Validation (90% تدريب - 10% تقييم)
train_df = df.sample(frac=0.9, random_state=42)
val_df = df.drop(train_df.index)

print(f" عينات التدريب: {len(train_df)} | عينات التقييم: {len(val_df)}")

# 2. تجهيز الـ Tokenizer
print(f" تحميل Tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess_function(examples):
    # توكينيزر نص الشكوى (المدخل)
    model_inputs = tokenizer(
        examples['text'],
        max_length=128,
        truncation=True
    )
    # توكينيزر التلخيص المستهدف (المخرج)
    labels = tokenizer(
        text_target=examples['summary'],
        max_length=64,
        truncation=True
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# تحويل لـ HuggingFace Datasets
train_dataset = Dataset.from_pandas(train_df).map(preprocess_function, batched=True)
val_dataset = Dataset.from_pandas(val_df).map(preprocess_function, batched=True)

# 3. تحميل موديل AraBART للتلخيص
print(" تحميل موديل AraBART...")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# 4. إعدادات التدريب (Hyperparameters)
training_args = Seq2SeqTrainingArguments(
    output_dir="./arabart_summarizer_checkpoints",
    eval_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    weight_decay=0.01,
    save_total_limit=1,
    num_train_epochs=4,
    predict_with_generate=True,
    fp16=False,  # اجعلها True إذا كنت تعمل على GPU
    logging_steps=20,
    report_to="none"
)

# 5. تجهيز الـ Trainer
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
)

# 6. بدء التدريب
print("\n🚀 بدء تدريب موديل AraBART على التلخيص...")
trainer.train()

# 7. حفظ الموديل النهائي
OUTPUT_DIR = "./final_arabart_summarizer"
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n تم حفظ موديل التلخيص النهائي بنجاح في: {OUTPUT_DIR}")
