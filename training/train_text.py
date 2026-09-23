# Intentionally not used for the immediate working prototype.
#
# The old version fine-tuned roberta-base on the 60-sample synthetic demo
# dataset. That produced near-50/50 predictions and was not a meaningful
# cyberbullying classifier.
#
# For the research version, replace this with a leakage-safe training
# pipeline using a real labeled cyberbullying dataset:
#
# 1. clean/validate data
# 2. split train/validation/test
# 3. tokenize
# 4. fine-tune RoBERTa or DeBERTa
# 5. select checkpoint using validation F1
# 6. calibrate threshold on validation data
# 7. evaluate once on the held-out test set
# 8. save to models/text_model
