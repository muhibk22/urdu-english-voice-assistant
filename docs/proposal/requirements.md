# Project proposal

Text of the original proposal, [project-description.docx](project-description.docx), submitted on 25 November 2026.


Project Title

Real-Time Urdu–English Conversational Voice Agent Using Deep Learning

Group Member Names

M Muhib Khan, Faizan Mahdi

Project Description:

This project aims to develop a real-time voice assistant that understands and responds in Urdu, English, and mixed Urdu–English speech, with attention to Pakistani accents. The selected niche is education consultants: the assistant will address students’ questions about university admissions, programmes, entry requirements, and application steps.

Speech will be captured through a microphone and divided into segments using voice activity detection. A pretrained multilingual model such as Whisper will convert speech into text. We will fine-tune a small version using Urdu, English, and code-switched recordings, and test whether audio augmentation improves recognition. A transformer-based language model will use the conversation history to prepare replies, and a neural text-to-speech model will speak them.

To make responses specific to educational counselling, we will use retrieval-augmented generation (RAG). The system will search a small knowledge base of verified university programmes, published admission requirements, and application guidance, then provide the relevant information to the language model. Where information is unavailable or unclear, the assistant will avoid presenting guesses as facts.

We will compare the original and fine-tuned speech recognition models using word error rate (WER) and character error rate (CER). Testing will include background noise, Urdu–English switching, response latency, and speech clarity. We will also compare answers with and without RAG for relevance and factual accuracy. The final prototype will demonstrate real-time, multi-turn voice conversations and a measurable deep learning evaluation.

Modules (Only Names):

Speech Data Preparation and Augmentation

Voice Activity Detection

Multilingual Speech Recognition

Speech Recognition Fine-Tuning

Education Consultancy Knowledge Base

Retrieval-Augmented Generation (RAG)

Context-Aware Response Generation

Neural Text-to-Speech

Real-Time Voice Interaction

Model Testing and Evaluation
