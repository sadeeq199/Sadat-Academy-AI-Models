import re
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from datasets import Dataset

# 1. تحديد مسارات الملفات
TRAIN_FILE = "Training.Classification(1).csv"
VAL_FILE = "Validation.Classification(1).csv"
TEST_FILE = "Tes.Classification(1).csv"
MODEL_NAME = "aubmindlab/bert-base-arabertv02"

# 2. قراءة وتنظيف الداتا
def load_and_clean_data(file_path):
    df = pd.read_csv(file_path)
    # تنظيف النص وإزالة الأقواس من اسم الفئة مثل '["الكنترول"]' -> 'الكنترول'
    df['clean_label'] = df['administrative_labels'].astype(str).str.replace(r'[\[\]"\'\\]', '', regex=True).str.strip()
    df['text'] = df['raw_complaint'].astype(str).str.strip()
    return df[['text', 'clean_label']]

print(" جاري تحميل البيانات...")
train_df = load_and_clean_data(TRAIN_FILE)
val_df = load_and_clean_data(VAL_FILE)
test_df = load_and_clean_data(TEST_FILE)

# تحويل الفئات النصية إلى أرقام (Label Encoding)
unique_labels = sorted(train_df['clean_label'].unique().tolist())
label2id = {label: i for i, label in enumerate(unique_labels)}
id2label = {i: label for i, label in enumerate(unique_labels)}

print(f" الأقسام الـ 5 الموجودة: {label2id}")

train_df['label'] = train_df['clean_label'].map(label2id)
val_df['label'] = val_df['clean_label'].map(label2id)
test_df['label'] = test_df['clean_label'].map(label2id)

# 3. تجهيز الـ Tokenizer الخاص بـ AraBERT
print(f" جاري تحميل الـ Tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(examples['text'], truncation=True, max_length=128)

# تحويل لـ HuggingFace Datasets
train_dataset = Dataset.from_pandas(train_df).map(tokenize_function, batched=True)
val_dataset = Dataset.from_pandas(val_df).map(tokenize_function, batched=True)
test_dataset = Dataset.from_pandas(test_df).map(tokenize_function, batched=True)

# 4. دالة قياس الأداء (Metrics)
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# 5. تحميل موديل AraBERT للتصنيف
print(" تحميل موديل AraBERT...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(unique_labels),
    id2label=id2label,
    label2id=label2id
)

# 6. إعدادات التدريب (Hyperparameters)
training_args = TrainingArguments(
    output_dir="./arabert_complaint_classifier",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_dir="./logs",
    logging_steps=50,
    save_total_limit=1,
    report_to="none"
)

# 7. بدء التدريب
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print("\n🚀 بدء تدريب موديل AraBERT على الشكاوى...")
trainer.train()

# 8. تقييم الموديل على بيانات الاختبار (Test Set)
print("\n تقييم الموديل على بيانات الاختبار (Test Set):")
test_results = trainer.evaluate(test_dataset)
print(f"Accuracy على التيست: {test_results['eval_accuracy'] * 100:.2f}%")
print(f"F1-Score على التيست: {test_results['eval_f1'] * 100:.2f}%")

# 9. حفظ الموديل النهائي الجاهز للإنتاج
OUTPUT_DIR = "./final_arabert_complaint_model"
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n تم حفظ الموديل النهائي بنجاح في: {OUTPUT_DIR}")
