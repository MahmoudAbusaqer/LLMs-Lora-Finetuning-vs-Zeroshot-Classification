# LLMs LoRA Fine-tuning vs Zero-shot Classification for Hate Speech Detection

Official implementation comparing **LoRA parameter-efficient fine-tuning** and **zero-shot API classification** approaches for hate speech detection using Large Language Models.

**Paper:** [Hate Speech Detection with Large Language Models: A Comparative Study of Parameter-Efficient Fine-Tuning and Zero-Shot Classification](https://ksiresearch.org/jvlc/journal/JVLC2025N3/JVLC081.pdf)

**Published in:** Journal of Visual Language and Computing (JVLC) 2025, Vol. 2025, Pages 18-30

**DOI:** 10-18293/JVLC2025-N3-081

## Authors
- **Mahmoud Abusaqer** - Missouri State University
- **Jamil Saquer** - Missouri State University  
- **Hazhar Rahmani** - Missouri State University

## Abstract
This repository contains implementations of two distinct approaches for LLM-based hate speech classification:

1. **LoRA Fine-tuning Approach**: Parameter-efficient fine-tuning of 18 large language models (Llama, Phi, Qwen families) using LoRA (Low-Rank Adaptation) with only 0.15%-1.75% trainable parameters, alongside two transformer baselines (BERT, RoBERTa)
2. **Zero-shot API Classification**: Direct classification using state-of-the-art LLMs (o3, DeepSeek-chat, Claude Sonnet 4) via API calls without any training

Our comprehensive evaluation on 48,049 samples demonstrates that fine-tuned models achieve superior accuracy (best: 91.84% with Phi-4) compared to zero-shot approaches (best: 82.45% with DeepSeek-chat), representing approximately a 9 percentage point gap. However, zero-shot methods offer immediate deployment capability without training infrastructure, labeled data, or deployment delays, revealing fundamental trade-offs between accuracy, deployment complexity, operational costs, and time-to-deployment.

## Key Features
- 🎯 **20 Model Implementations**: Complete LoRA fine-tuning code for 18 LLMs plus 2 transformer baselines
- 🔥 **Parameter Efficiency**: Only 0.15%-1.75% parameters require training via LoRA
- 📊 **Zero-shot Comparison**: API-based classification with o3, DeepSeek-chat, and Claude Sonnet 4
- 🛠️ **Comprehensive Evaluation**: Training scripts, prompt templates, and analysis tools
- 📈 **Complete Metrics**: Accuracy, F1-score, training time, and parameter efficiency analysis

## Performance Highlights

### LoRA Fine-tuning Results (Best Performers)
- **Phi-4**: 91.84% Accuracy, 92.79% F1-score (0.15% trainable parameters)
- **Llama-3.2-1B**: 91.53% Accuracy, 92.69% F1-score (44m training time)
- **Phi-4-mini-instruct**: 91.47% Accuracy, 92.56% F1-score
- **Qwen2.5-1.5B-Instruct**: 91.51% Accuracy, 92.49% F1-score

### Zero-shot API Results
- **DeepSeek-chat**: 82.45% Accuracy (39,617/48,048 correct)
- **o3-2025-04-16**: 82.37% Accuracy (39,577/48,048 correct)
- **Claude Sonnet 4**: 79.79% Accuracy (38,339/48,048 correct)
- **3-Model Consensus**: 82.90% Accuracy

### Key Finding
Fine-tuned models outperform zero-shot approaches by approximately **9 percentage points** in accuracy, but require training infrastructure and labeled data. Zero-shot methods enable **immediate deployment** with no training required.

## Repository Structure
```
LLMs-Lora-Finetuning-vs-Zeroshot-Classification/
├── Baselines/
│   ├── BERT.py                    # BERT baseline (91.16% accuracy)
│   └── RoBERTa.py                 # RoBERTa baseline (89.57% accuracy)
├── LoRA Models/
│   ├── Llama/
│   │   ├── Llama-3.1-8B.py
│   │   ├── Llama-3.1-8B-Instruct.py
│   │   ├── Llama-3.2-1B.py
│   │   ├── Llama-3.2-1B-Instruct.py
│   │   ├── Llama-3.2-3B.py
│   │   └── Llama-3.2-3B-Instruct.py
│   ├── Phi/
│   │   ├── phi-4.py               # Best model: 91.84% accuracy
│   │   └── Phi-4-mini-instruct.py
│   └── Qwen/
│       ├── Qwen2.5-0.5B.py
│       ├── Qwen2.5-0.5B-Instruct.py
│       ├── Qwen2.5-1.5B.py
│       ├── Qwen2.5-1.5B-Instruct.py
│       ├── Qwen2.5-3B.py
│       ├── Qwen2.5-3B-Instruct.py
│       ├── Qwen2.5-7B.py
│       ├── Qwen2.5-7B-Instruct.py
│       ├── Qwen2.5-14B.py
│       └── Qwen2.5-14B-Instruct.py
├── Zero-shot API Models/
│   └── Zero-shot-Models.py        # o3, DeepSeek, Claude implementations
├── .gitignore
├── LICENSE.txt
├── README.md
├── requirements.txt
└── [dataset file]                 # Place dataset here (see Dataset section)
```

## Dataset

Download the combined hate speech dataset from Kaggle:

**Dataset Link:** [Combined Hate Speech Dataset](https://www.kaggle.com/datasets/mahmoudabusaqer/combined-hate-speech-dataset)

After downloading, place the dataset file in the **root directory** of the repository (same location as `README.md` and `requirements.txt`):
```
LLMs-Lora-Finetuning-vs-Zeroshot-Classification/
├── LoRA Models/
├── Zero-shot API Models/
├── .gitignore
├── README.md
├── requirements.txt
└── 3DdatasetsCombined.csv       # Place dataset file here
```

## Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/MahmoudAbusaqer/LLMs-Lora-Finetuning-vs-Zeroshot-Classification.git
cd LLMs-Lora-Finetuning-vs-Zeroshot-Classification
```

### Step 2: Create Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download Dataset
Download the dataset from [Kaggle](https://www.kaggle.com/datasets/mahmoudabusaqer/combined-hate-speech-dataset) and place it in the **root directory** (same location as `README.md`).

## Usage

### Training LoRA Fine-tuned Models

#### Llama Models
```bash
# Llama-3.1-8B base model
python "LoRA Models/Llama/Llama-3.1-8B.py"

# Llama-3.1-8B instruction-tuned
python "LoRA Models/Llama/Llama-3.1-8B-Instruct.py"

# Llama-3.2 models (1B, 3B variants - best efficiency)
python "LoRA Models/Llama/Llama-3.2-1B.py"           # 91.53% accuracy
python "LoRA Models/Llama/Llama-3.2-1B-Instruct.py"
python "LoRA Models/Llama/Llama-3.2-3B-Instruct.py"
```

#### Phi Models
```bash
# Phi-4 (Best performing model: 91.84% accuracy, 92.79% F1-score)
python "LoRA Models/Phi/phi-4.py"

# Phi-4-mini instruction-tuned (91.47% accuracy)
python "LoRA Models/Phi/Phi-4-mini-instruct.py"
```

#### Qwen Models
```bash
# Qwen2.5 0.5B
python "LoRA Models/Qwen/Qwen2.5-0.5B.py"

# Qwen2.5 1.5B instruction-tuned (91.51% accuracy)
python "LoRA Models/Qwen/Qwen2.5-1.5B-Instruct.py"

# Qwen2.5 14B (largest model)
python "LoRA Models/Qwen/Qwen2.5-14B.py"
```

### Running Zero-shot API Classification
```bash
# Runs o3, DeepSeek-chat, and Claude Sonnet 4 models
python "Zero-shot API Models/Zero-shot-Models.py"
```

**Note:** Zero-shot classification requires API keys for:
- **OpenAI** (for o3-2025-04-16): Set `OPENAI_API_KEY` environment variable
- **DeepSeek** (for deepseek-chat): Set `DEEPSEEK_API_KEY` environment variable
- **Anthropic** (for claude-sonnet-4-20250514): Set `ANTHROPIC_API_KEY` environment variable

### Training Baseline Models
```bash
# BERT baseline (91.16% accuracy)
python Baselines/BERT.py

# RoBERTa baseline (89.57% accuracy)
python Baselines/RoBERTa.py
```

## Model Architectures

### LoRA Fine-tuning Approach
- **Method**: Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning
- **Configuration**: Rank r=16, scaling factor α=32, dropout=0.1
- **Trainable Parameters**: 0.15%-1.75% of total model parameters
- **Target Components**: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- **Base Models**: 
  - Llama (6 variants: 1B-8B parameters)
  - Phi (2 variants: 3.84B-14.17B parameters)
  - Qwen (10 variants: 0.5B-14B parameters)
  - BERT and RoBERTa baselines (fully fine-tuned)
- **Training**: Supervised learning on 48,049 samples (80/10/10 train/val/test split)
- **Hardware**: 2× NVIDIA A100 GPUs (40GB each), 512GB RAM

### Zero-shot API Approach
- **Method**: Direct classification via API with instruction prompts
- **Models**: 
  - o3-2025-04-16 (OpenAI)
  - deepseek-chat (DeepSeek AI)
  - claude-sonnet-4-20250514 (Anthropic)
- **Prompting Strategy**: 
  - System prompts with task definitions and classification criteria
  - Structured three-line output format (Classification, Confidence, Reasoning)
  - Zero-shot (no training examples provided)
- **Training**: None required (zero-shot inference)
- **Evaluation**: All 48,049 samples (no train/test split needed)
- **Operational Reliability**: 99.998% success rate (only 1 critical error in 48,049 samples)

## Requirements

Key dependencies include:
- **PyTorch** ≥ 2.0
- **Transformers** (Hugging Face) ≥ 4.36
- **PEFT** (Parameter-Efficient Fine-Tuning) ≥ 0.7
- **Datasets** (Hugging Face)
- **scikit-learn**
- **pandas**, **numpy**
- **API clients**: openai, anthropic, requests (for DeepSeek)

See `requirements.txt` for complete list with version specifications.

## Citation

If you use this code or our work in your research, please cite our paper:
```bibtex
@article{abusaqer2025hate,
  author={Abusaqer, Mahmoud and Saquer, Jamil and Rahmani, Hazhar},
  journal={Journal of Visual Language and Computing}, 
  title={Hate Speech Detection with Large Language Models: A Comparative Study of Parameter-Efficient Fine-Tuning and Zero-Shot Classification}, 
  year={2025},
  volume={2025},
  pages={18--30},
  doi={10-18293/JVLC2025-N3-081}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE.txt](LICENSE.txt) file for details.

**⚠️ Citation Requirement:** If you use this code in your research, you **must** cite our paper (see above).

## Contributing

We welcome contributions! Please feel free to submit a Pull Request.

## Issues

If you encounter any problems or have questions, please open an issue on GitHub.

## Contact

For questions or collaborations, please contact:
- **Mahmoud Abusaqer** - [ma7956s@missouristate.edu](mailto:ma7956s@missouristate.edu) | [LinkedIn](https://www.linkedin.com/in/mahmoud-abusaqer/) 

---

**Published in JVLC 2025** | [Read the Paper](https://ksiresearch.org/jvlc/journal/JVLC2025N3/JVLC081.pdf) | [Dataset on Kaggle](https://www.kaggle.com/datasets/mahmoudabusaqer/combined-hate-speech-dataset) | DOI: 10-18293/JVLC2025-N3-081