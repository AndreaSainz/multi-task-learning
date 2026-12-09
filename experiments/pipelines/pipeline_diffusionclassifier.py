from multitask_ct.models.classifier_dps import DiffusionClassifier




classifier = DiffusionClassifier(score_model=score_model, alphabar_t=schedules["alphabar_t"], num_classes=10, num_trials=32).to(device)

scores = classifier(images.to(device))  # (B, 10)
predictions = classifier.predict(images.to(device))