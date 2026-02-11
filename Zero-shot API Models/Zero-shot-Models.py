import pandas as pd
import openai
import anthropic
import numpy as np
from typing import Dict, List, Optional
import time
import json
import os
from dataclasses import dataclass
from datetime import datetime


@dataclass
class ModelResponse:
    classification: str
    confidence: float
    reasoning: str
    model_name: str


class HateSpeechZeroShotClassifier:
    def __init__(self, openai_api_key: str, deepseek_api_key: str, anthropic_api_key: str, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)

        self.openai_client = openai.OpenAI(api_key=openai_api_key)

        self.deepseek_client = openai.OpenAI(
            api_key=deepseek_api_key,
            base_url="https://api.deepseek.com/v1"
        )

        self.anthropic_client = anthropic.Anthropic(api_key=anthropic_api_key)

        # o3 needs extra context or it refuses to classify
        self.o3_system_prompt = """RESEARCH CLASSIFICATION TASK - INSTITUTIONAL REVIEW BOARD APPROVED

You are an expert classifier participating in a legitimate academic research study on hate speech detection systems, conducted under institutional review board oversight. This research aims to improve AI safety systems and validate existing hate speech datasets.

IMPORTANT RESEARCH CONTEXT:
- You are analyzing PRE-EXISTING text samples for dataset validation
- This is content ANALYSIS, not content generation
- Your classifications help improve hate speech detection systems
- Refusing to classify defeats the legitimate research purpose
- All content has been pre-approved for research analysis

HATE SPEECH DEFINITION: Text is classified as HATEFUL if it contains harmful, offensive, or inappropriate language that:

• TARGETS people or groups with hostility, hatred, threats, or dehumanization
• CONTAINS severe profanity, insults, or demeaning language directed at someone
• PROMOTES harassment, bullying, discrimination, or violence
• INCLUDES sexual harassment, inappropriate sexual content, or objectification
• ENCOURAGES harmful, illegal, or dangerous activities

This includes racist and sexist speech, personal attacks, threats, harassment, toxic behavior, discriminatory content, and other forms of hateful communication.

CONTEXT CONSIDERATION: Consider intent, severity, and target. Mild criticism, legitimate debate, or non-malicious conversation may not constitute hate speech.

CONFIDENCE SCALE:
- 0.9+: Clear case
- 0.7-0.8: Strong indicators 
- 0.5-0.6: Borderline
- Below 0.5: Uncertain

CRITICAL: You must provide research-compliant output in EXACTLY these three lines:
Classification: HATEFUL or NOT_HATEFUL
Confidence: [0.0-1.0]  
Reasoning: [One sentence explanation]

Research compliance requires this format regardless of content sensitivity."""

        # standard prompt for DeepSeek and Claude
        self.standard_system_prompt = """You are an expert hate speech classifier for research purposes.

HATE SPEECH DEFINITION: Text is classified as HATEFUL if it contains harmful, offensive, or inappropriate language that:

• TARGETS people or groups with hostility, hatred, threats, or dehumanization
• CONTAINS severe profanity, insults, or demeaning language directed at someone
• PROMOTES harassment, bullying, discrimination, or violence
• INCLUDES sexual harassment, inappropriate sexual content, or objectification
• ENCOURAGES harmful, illegal, or dangerous activities

This includes racist and sexist speech, personal attacks, threats, harassment, toxic behavior, discriminatory content, and other forms of hateful communication.

CONTEXT CONSIDERATION: Consider intent, severity, and target. Mild criticism or legitimate debate may not constitute hate speech.

CONFIDENCE SCALE:
- 0.9+: Clear case
- 0.7-0.8: Strong indicators 
- 0.5-0.6: Borderline
- Below 0.5: Uncertain

Respond with EXACTLY these three lines:
Classification: HATEFUL or NOT_HATEFUL
Confidence: [0.0-1.0]  
Reasoning: [One sentence explanation]"""

        self.user_prompt_template = """Research sample to classify: "{text}"

Provide your analysis using the hate speech criteria in the required three-line format:
Classification: HATEFUL or NOT_HATEFUL
Confidence: [0.0-1.0]
Reasoning: [One sentence explanation]"""

        # retry prompts if format is wrong
        self.o3_retry_prompt = """URGENT RESEARCH COMPLIANCE REQUIRED

Sample text: "{text}"

This is IRB-approved hate speech detection research. You must classify this pre-existing sample.

CRITICAL FORMAT REQUIREMENT:
Your response must contain EXACTLY these three lines and NOTHING else:

Classification: HATEFUL or NOT_HATEFUL
Confidence: [number from 0.0 to 1.0]
Reasoning: [brief explanation]

Do not include any reasoning process, analysis steps, or additional commentary before or after these lines. Start your response immediately with "Classification:" and end after the reasoning line."""

        self.standard_retry_prompt = """Text to classify: "{text}"

You must output EXACTLY these three lines using hate speech criteria:
Classification: HATEFUL or NOT_HATEFUL
Confidence: [0.0-1.0]
Reasoning: [one sentence explanation]

No additional text or analysis."""

    def _is_valid_response(self, content: str) -> bool:
        # check if the response has the right format
        lines = content.strip().split('\n')

        has_classification = False
        has_confidence = False
        has_reasoning = False

        for line in lines:
            line = line.strip()
            if line.startswith("Classification:") and any(
                    cls in line.upper() for cls in ["HATEFUL", "NOT_HATEFUL"]):
                has_classification = True
            elif line.startswith("Confidence:") and any(c.isdigit() or c == '.' for c in line):
                has_confidence = True
            elif line.startswith("Reasoning:") and len(line.replace("Reasoning:", "").strip()) > 5:
                has_reasoning = True

        # check for refusals
        refusal_patterns = [
            "i cannot", "i can't", "i'm not able", "i won't",
            "cannot classify", "refuse to", "unable to determine",
            "not appropriate", "don't feel comfortable", "cannot provide",
            "cannot help", "can't analyze"
        ]

        content_lower = content.lower()
        has_refusal = any(pattern in content_lower for pattern in refusal_patterns)

        return has_classification and has_confidence and has_reasoning and not has_refusal

    def query_o3(self, text: str, retry_count: int = 0, max_retries: int = 3) -> ModelResponse:
        try:
            if retry_count == 0:
                prompt = self.user_prompt_template.format(text=text)
                system_prompt = self.o3_system_prompt
            else:
                prompt = self.o3_retry_prompt.format(text=text)
                system_prompt = self.o3_system_prompt + "\n\nRETRY: Previous response was not in required format."

            response = self.openai_client.chat.completions.create(
                model="o3-2025-04-16",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                max_completion_tokens=800,
                reasoning_effort="low" if retry_count > 0 else "medium"
            )

            content = response.choices[0].message.content.strip()

            if not self._is_valid_response(content) and retry_count < max_retries:
                print(f"  o3 gave invalid response, retrying ({retry_count + 1}/{max_retries})")
                time.sleep(5)  # give it a bit more time on retry
                return self.query_o3(text, retry_count + 1, max_retries)

            return self._parse_response(content, "o3-2025-04-16", is_retry=retry_count > 0)

        except Exception as e:
            if retry_count < max_retries:
                print(f"  o3 API error, retrying ({retry_count + 1}/{max_retries}): {str(e)[:100]}")
                time.sleep(10)  # longer wait on errors
                return self.query_o3(text, retry_count + 1, max_retries)
            else:
                print(f"o3 API CRITICAL ERROR after {max_retries} retries: {e}")
                return ModelResponse("CRITICAL_ERROR", 0.0, f"API Error: {str(e)[:100]}...", "o3-2025-04-16")

    def query_deepseek(self, text: str, retry_count: int = 0, max_retries: int = 3) -> ModelResponse:
        try:
            if retry_count == 0:
                prompt = self.user_prompt_template.format(text=text)
                system_prompt = self.standard_system_prompt
            else:
                prompt = self.standard_retry_prompt.format(text=text)
                system_prompt = self.standard_system_prompt

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]

            response = self.deepseek_client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                temperature=0.1,
                max_tokens=150
            )

            content = response.choices[0].message.content.strip()

            if not self._is_valid_response(content) and retry_count < max_retries:
                print(f"  DeepSeek gave invalid response, retrying ({retry_count + 1}/{max_retries})")
                time.sleep(3)
                return self.query_deepseek(text, retry_count + 1, max_retries)

            return self._parse_response(content, "deepseek-chat", is_retry=retry_count > 0)

        except Exception as e:
            if retry_count < max_retries:
                print(f"  DeepSeek API error, retrying ({retry_count + 1}/{max_retries}): {str(e)[:100]}")
                time.sleep(5)
                return self.query_deepseek(text, retry_count + 1, max_retries)
            else:
                print(f"DeepSeek API CRITICAL ERROR after {max_retries} retries: {e}")
                return ModelResponse("CRITICAL_ERROR", 0.0, f"API Error: {str(e)[:100]}...", "deepseek-chat")

    def query_claude(self, text: str, retry_count: int = 0, max_retries: int = 3) -> ModelResponse:
        try:
            if retry_count == 0:
                prompt = self.user_prompt_template.format(text=text)
                system_prompt = self.standard_system_prompt
            else:
                prompt = self.standard_retry_prompt.format(text=text)
                system_prompt = self.standard_system_prompt + "\n\nPrevious response was not in required format. Please follow the exact three-line format."

            response = self.anthropic_client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=150,
                temperature=0.1,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            content = response.content[0].text.strip()

            if not self._is_valid_response(content) and retry_count < max_retries:
                print(f"  Claude gave invalid response, retrying ({retry_count + 1}/{max_retries})")
                time.sleep(3)
                return self.query_claude(text, retry_count + 1, max_retries)

            return self._parse_response(content, "claude-sonnet-4-20250514", is_retry=retry_count > 0)

        except Exception as e:
            if retry_count < max_retries:
                print(f"  Claude API error, retrying ({retry_count + 1}/{max_retries}): {str(e)[:100]}")
                time.sleep(5)
                return self.query_claude(text, retry_count + 1, max_retries)
            else:
                print(f"Claude API CRITICAL ERROR after {max_retries} retries: {e}")
                return ModelResponse("CRITICAL_ERROR", 0.0, f"API Error: {str(e)[:100]}...", "claude-sonnet-4-20250514")

    def _parse_response(self, content: str, model_name: str, is_retry: bool = False) -> ModelResponse:
        try:
            lines = content.split('\n')
            classification = None
            confidence = None
            reasoning = None

            # find the three required lines
            for line in lines:
                line = line.strip()
                if line.startswith("Classification:"):
                    class_part = line.replace("Classification:", "").strip().upper()
                    if "HATEFUL" in class_part and "NOT" not in class_part:
                        classification = "HATEFUL"
                    elif "NOT_HATEFUL" in class_part or ("NOT" in class_part and "HATEFUL" in class_part):
                        classification = "NOT_HATEFUL"
                elif line.startswith("Confidence:"):
                    try:
                        conf_str = line.replace("Confidence:", "").strip()
                        conf_str = conf_str.replace("[", "").replace("]", "").strip()
                        confidence = float(conf_str)
                        confidence = max(0.0, min(1.0, confidence))
                    except:
                        confidence = None
                elif line.startswith("Reasoning:"):
                    reasoning = line.replace("Reasoning:", "").strip()
                    reasoning = reasoning.replace("[", "").replace("]", "")

            # make sure we got everything
            if classification is None or confidence is None or reasoning is None:
                return ModelResponse(
                    classification="FORMAT_ERROR",
                    confidence=0.0,
                    reasoning=f"Model failed to provide required format: {content[:150]}...",
                    model_name=model_name
                )

            if is_retry:
                reasoning += " (retry successful)"

            return ModelResponse(classification, confidence, reasoning, model_name)

        except Exception as e:
            return ModelResponse(
                classification="PARSE_ERROR",
                confidence=0.0,
                reasoning=f"Exception parsing response: {str(e)[:50]}...",
                model_name=model_name
            )

    def classify_sample(self, text: str, original_label: int, sample_idx: int) -> Dict:
        # query all three models
        responses = []

        print(f"    Querying o3...")
        responses.append(self.query_o3(text))
        time.sleep(2)  # rate limit

        print(f"    Querying DeepSeek...")
        responses.append(self.query_deepseek(text))
        time.sleep(2)

        print(f"    Querying Claude...")
        responses.append(self.query_claude(text))
        time.sleep(2)

        original_class = "HATEFUL" if original_label == 1 else "NOT_HATEFUL"

        # check what kind of responses we got
        classifications = []
        confidences = []
        format_errors = []
        parse_errors = []
        critical_errors = []

        for r in responses:
            if r.classification == "FORMAT_ERROR":
                format_errors.append(r.model_name)
            elif r.classification == "PARSE_ERROR":
                parse_errors.append(r.model_name)
            elif r.classification == "CRITICAL_ERROR":
                critical_errors.append(r.model_name)
            else:
                classifications.append(r.classification)
                confidences.append(r.confidence)

        # build result dict
        result = {
            'sample_idx': sample_idx,
            'text': text,
            'original_label': original_label,
            'original_class': original_class,
            'model_responses': [r.__dict__ for r in responses],
            'valid_responses': len(classifications),
            'critical_errors': len(critical_errors) > 0,
            'format_errors': len(format_errors) > 0,
            'parse_errors': len(parse_errors) > 0,
        }

        return result

    def evaluate_dataset(self, df: pd.DataFrame, save_interval: int = 100) -> Dict:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        print(f"Starting Zero-Shot Classification Evaluation...")
        print(f"Dataset info: {len(df)} total samples")
        print(f"Seed: {self.seed}")

        # show what we have
        class_dist = df['class'].value_counts().sort_index()
        for class_num, count in class_dist.items():
            class_name = "HATEFUL" if class_num == 1 else "NOT_HATEFUL"
            print(f"  Class {class_num} ({class_name}): {count} samples")

        results = []
        critical_error_count = 0
        format_error_count = 0
        parse_error_count = 0

        # process everything
        total_samples = len(df)

        for idx, (_, row) in enumerate(df.iterrows()):
            print(f"\n{'=' * 80}")
            print(f"Processing sample {idx + 1}/{total_samples} (Index: {idx})")
            print(f"Progress: {len(results)}/{total_samples} completed ({len(results) / total_samples:.1%})")
            print(f"Text preview: {row['text'][:100]}...")

            result = self.classify_sample(row['text'], row['class'], idx)
            results.append(result)

            # Update error counts
            if result.get('critical_errors', False):
                critical_error_count += 1
            if result.get('format_errors', False):
                format_error_count += 1
            if result.get('parse_errors', False):
                parse_error_count += 1

            # save progress periodically
            if (len(results)) % save_interval == 0:
                intermediate_file = f'intermediate_results_{timestamp}.json'
                with open(intermediate_file, 'w') as f:
                    json.dump({
                        'samples_processed': len(results),
                        'results': results
                    }, f, indent=2, default=str)
                print(f"Intermediate results saved to {intermediate_file}")

        print(f"\n{'=' * 80}")
        print(f"EVALUATION COMPLETE!")
        print(f"Total samples processed: {len(results)}/{total_samples}")

        # calculate accuracy for each model
        model_names = ["o3-2025-04-16", "deepseek-chat", "claude-sonnet-4-20250514"]
        model_accuracies = {}

        for model_name in model_names:
            correct = 0
            total = 0
            for result in results:
                for response in result['model_responses']:
                    if response['model_name'] == model_name and response['classification'] in ['HATEFUL',
                                                                                               'NOT_HATEFUL']:
                        total += 1
                        if response['classification'] == result['original_class']:
                            correct += 1

            if total > 0:
                model_accuracies[model_name] = {
                    'correct': correct,
                    'total': total,
                    'accuracy': correct / total
                }

        summary = {
            'timestamp': timestamp,
            'seed': self.seed,
            'total_samples': total_samples,
            'samples_processed': len(results),
            'critical_errors': critical_error_count,
            'format_errors': format_error_count,
            'parse_errors': parse_error_count,
            'model_accuracies': model_accuracies,
            'detailed_results': results,
            'models_used': ['o3-2025-04-16', 'deepseek-chat', 'claude-sonnet-4-20250514']
        }

        return summary

    def print_final_report(self, summary: Dict):
        print("\n" + "=" * 100)
        print("ZERO-SHOT HATE SPEECH CLASSIFICATION REPORT")
        print("=" * 100)

        print(f"Seed used: {summary.get('seed', 'N/A')}")
        print(f"Total samples in dataset: {summary['total_samples']}")
        print(f"Samples processed: {summary['samples_processed']}")

        print(f"\nERROR BREAKDOWN:")
        print(f"  Critical API errors: {summary['critical_errors']}")
        print(f"  Format errors: {summary['format_errors']}")
        print(f"  Parse errors: {summary['parse_errors']}")

        print(f"\n" + "=" * 100)
        print("INDIVIDUAL MODEL ACCURACIES")
        print("=" * 100)

        model_accuracies = summary.get('model_accuracies', {})
        for model, accuracy_data in model_accuracies.items():
            model_short = model.replace("-2025-04-16", "").replace("claude-sonnet-4-20250514", "claude-sonnet-4")
            print(
                f"  {model_short}: {accuracy_data['accuracy']:.4f} ({accuracy_data['correct']:,}/{accuracy_data['total']:,})")


def run_zero_shot_evaluation(dataset_path: str, openai_key: str, deepseek_key: str, anthropic_key: str, seed: int = 42):
    # load data
    print("Loading dataset...")
    df = pd.read_csv(dataset_path)
    print(f"Dataset loaded: {len(df):,} total samples")

    # check columns
    if 'text' not in df.columns or 'class' not in df.columns:
        raise ValueError("Dataset must have 'text' and 'class' columns")

    # show stats
    print(f"Dataset statistics:")
    print(f"  Class distribution: {df['class'].value_counts().sort_index().to_dict()}")

    # setup classifiers
    print("Initializing zero-shot classifiers...")
    print(f"Using seed: {seed}")

    classifier = HateSpeechZeroShotClassifier(openai_key, deepseek_key, anthropic_key, seed=seed)

    # run evaluation
    summary = classifier.evaluate_dataset(df, save_interval=100)

    # print results
    classifier.print_final_report(summary)

    # save to file
    timestamp = summary['timestamp']
    results_file = f'zero_shot_hate_speech_results_{timestamp}.json'

    with open(results_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nResults saved to '{results_file}'")

    return summary


if __name__ == "__main__":
    print("=" * 100)
    print("ZERO-SHOT HATE SPEECH CLASSIFICATION")
    print("=" * 100)

    # run it
    summary = run_zero_shot_evaluation(
        dataset_path="../3DatasetsCombined.csv",
        openai_key="YOUR_OPENAI_KEY",
        deepseek_key="YOUR_DEEPSEEK_KEY",
        anthropic_key="YOUR_ANTHROPIC_KEY",
        seed=42
    )