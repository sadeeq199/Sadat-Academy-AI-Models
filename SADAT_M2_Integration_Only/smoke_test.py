from model_2.inference import load_model, predict, LABELS
load_model()
for text in ['يتظلم الطالب من نتيجة الامتحان.', 'يطلب الطالب استخراج شهادة قيد.']:
    label = predict(text)
    assert label in LABELS
    print(text, '=>', label)
for text in ['', '   ', None]:
    try:
        predict(text)
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError('Invalid input accepted')
print('Smoke test passed')
