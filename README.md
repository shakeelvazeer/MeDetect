The deep learning model used for MEDETECT (Pill Recognition).

Binary Classification
<img width="385" height="628" alt="image" src="https://github.com/user-attachments/assets/82aa982d-c669-4da2-b60b-f66470846958" />

Multi-Class Classification
<img width="946" height="640" alt="image" src="https://github.com/user-attachments/assets/abd890c9-3971-4f3d-a9c0-139a945c4771" />

01 / The Challenge
Medication misidentification due to look-alike pills, missing packaging, and language barriers contributes to preventable healthcare errors.

02 / The Solution
I designed and implemented a hybrid deep learning architecture combining Vision Transformers (Transformer) and EfficientNet (CNN) using feature fusion to balance global contextual understanding with strong local feature extraction. The system includes transfer learning, hyperparameter tuning, binary pre-classification (pill vs non-pill), multi-class classification across 20 pill categories, and multilingual support via Azure Translation API, deployed through a Flask backend with MongoDB.

03 / The Impact
Achieved 99% classification accuracy in controlled evaluation, improved fine-grained pill differentiation, and delivered a scalable web-based platform enabling accessible, multilingual medication information retrieval for safer healthcare decisions.
