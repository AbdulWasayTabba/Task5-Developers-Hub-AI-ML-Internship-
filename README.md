# Task5-Developers-Hub-AI-ML-Internship-
# 🧠 Task 5: Fine-Tuned Mental Health Support Chatbot

## 📌 Project Overview
This project demonstrates the end-to-end pipeline for fine-tuning a pre-trained Large Language Model (LLM) to act as an empathetic mental health assistant. Moving beyond simple API prompt engineering, this notebook implements actual model weight updates using **Transfer Learning** and the Hugging Face `Trainer` API.

**Objective:** Build a chatbot that provides supportive and empathetic responses for stress, anxiety, and emotional wellness.

## 🛠️ Technologies & Stack
* **Base Model:** `distilgpt2` (82 Million parameters)
* **Dataset:** `Ahren09/empathetic_dialogues` (A Parquet-converted, safe mirror of Facebook AI's EmpatheticDialogues dataset)
* **Frameworks:** Python, PyTorch (CUDA/GPU accelerated), Hugging Face `transformers`, `datasets`
* **Environment:** Jupyter Notebook (`first.ipynb`)

## 🚀 Methodology
1. **Data Preprocessing:** The dataset's conversational structure was mapped and tokenized using the `AutoTokenizer`. Context and utterances were concatenated to teach the model a standard `User:` and `MentalBot:` turn-based structure.
2. **Dynamic Loss Calculation:** Utilized `DataCollatorForLanguageModeling` to automatically shift tokens and calculate Causal Language Modeling Loss (Cross-Entropy) during backpropagation.
3. **Fine-Tuning:** The model was trained using the Hugging Face `Trainer` API on a subset of 10,000 conversational pairs for 3 epochs, leveraging a local NVIDIA GPU for accelerated matrix multiplications.
4. **Inference & Generation:** A custom chat loop was built using `model.generate()`, applying strict hyperparameters (`temperature=0.1`, `top_p=0.85`, and repetition penalties) to control the output format and prevent runaway text generation.

## 🔬 Engineering Challenges & ML Observations
During the development and testing of this fine-tuned model, several real-world Machine Learning constraints were observed and documented:

* **Hardware & Data Scaling:** Initial CPU training was limited to 1,000 samples, resulting in severe underfitting where the model simply played a statistical word-matching game (e.g., responding to "I feel bad" with "I feel better"). Upgrading to PyTorch with CUDA enabled allowed scaling the training set to 10,000 samples, which vastly improved context recognition.
* **The "Soap Opera" Hallucination Effect:** Because `distilgpt2` is a highly compact model (82M parameters compared to modern 7B+ parameter models), it lacks deep reasoning capabilities. When presented with open-ended generation parameters, it heavily over-indexed on the dramatic biases of the `EmpatheticDialogues` dataset—hallucinating intense, fictional backstories (like burning houses or cheating spouses) rather than providing grounded advice. 
* **Parameter Tuning Mitigation:** To counter the architectural limitations of `distilgpt2`, the final inference loop utilizes a strict parameter muzzle (very low temperature and deterministic top_p sampling) combined with regex-based sentence trimming to force shorter, safer, and more coherent empathetic responses. 

