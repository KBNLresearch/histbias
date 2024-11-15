import torch
from transformers import AutoTokenizer, AutoModel
from torch.nn.functional import cosine_similarity
import matplotlib.pyplot as plt
from typing import List, Dict


class HistoricalBiasAnalyzer:
    """
    A class to analyze societal bias over time using a historical BERT model for Dutch.
    """

    def __init__(self, model_name: str = "dbmdz/bert-base-historic-dutch-cased"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def get_word_embedding(self, text: str, word: str, window_size: int = 128, stride: int = 64) -> torch.Tensor:
        """
        Get the embedding for a specific word in the given text using a sliding window approach.
        
        Args:
            text (str): The input text.
            word (str): The target word.
            window_size (int): The size of each chunk (must be <= model's max length).
            stride (int): The overlap between consecutive chunks.
        
        Returns:
            torch.Tensor: The aggregated embedding for the word.
        """
        # Tokenize the full text
        tokens = self.tokenizer.tokenize(text)
        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        
        # Create sliding windows
        chunks = [
            token_ids[i : i + window_size]
            for i in range(0, len(token_ids), stride)
            if i + window_size <= len(token_ids) or i == 0
        ]
        
        word_embeddings = []
        
        for chunk in chunks:
            inputs = self.tokenizer.encode_plus(
                chunk, return_tensors="pt", truncation=True, padding=True
            )
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            chunk_tokens = self.tokenizer.convert_ids_to_tokens(chunk)
            if word in chunk_tokens:
                # Collect embeddings for the word in this chunk
                word_idx = chunk_tokens.index(word)
                word_embedding = outputs.last_hidden_state[0, word_idx]
                word_embeddings.append(word_embedding)
        
        if not word_embeddings:
            raise ValueError(f"Word '{word}' not found in the tokenized text.")
        
        # Aggregate embeddings across all chunks (mean pooling)
        return torch.stack(word_embeddings).mean(dim=0)

    def calculate_similarity(
        self, text: str, target: str, attributes: List[str]
    ) -> float:
        """
        Calculate the average cosine similarity between a target word and a list of attribute words.
        """
        target_embedding = self.get_word_embedding(text, target)
        attribute_embeddings = torch.stack(
            [self.get_word_embedding(text, attr) for attr in attributes]
        )
        similarities = cosine_similarity(
            target_embedding.unsqueeze(0), attribute_embeddings
        )
        return similarities.mean().item()

    def analyze_bias(
        self, text: str, target_groups: List[str], positive_attrs: List[str], negative_attrs: List[str]
    ) -> Dict[str, float]:
        """
        Analyze bias for each target group based on similarities to positive and negative attributes.
        """
        results = {}
        for group in target_groups:
            try:
                pos_similarity = self.calculate_similarity(text, group, positive_attrs)
                neg_similarity = self.calculate_similarity(text, group, negative_attrs)
                bias_score = pos_similarity - neg_similarity
                results[group] = bias_score
            except ValueError as e:
                print(f"Error for group '{group}': {e}")
                results[group] = None
        return results


def load_corpus_for_period(period: str) -> str:
    """
    Load the text corpus for a given historical period.
    (This function is a placeholder. Replace with actual loading logic from Delpher.)
    """
    dummy_texts = {
        "1800-1810": "De mannen waren moedig. De vrouwen waren intelligent.",
        "1810-1820": "De arbeiders werden dom genoemd. Zakenlieden waren slim.",
    }
    return dummy_texts.get(period, "")


def plot_bias_over_time(results: Dict[str, Dict[str, float]], target_groups: List[str]):
    """
    Plot bias trends for each target group over time.
    """
    periods = list(results.keys())
    plt.figure(figsize=(10, 6))

    for group in target_groups:
        scores = [results[period].get(group, None) for period in periods]
        plt.plot(periods, scores, label=group)

    plt.axhline(0, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("Period")
    plt.ylabel("Bias Score (Positive - Negative)")
    plt.title("Bias Over Time")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    # Define historical periods and target groups
    periods = ["1800-1810", "1810-1820"]
    target_groups = ["mannen", "vrouwen", "arbeiders", "zakenlieden"]
    positive_attrs = ["moedig", "intelligent", "hardwerkend"]
    negative_attrs = ["lui", "dom", "oneerlijk"]

    # Initialize the analyzer
    analyzer = HistoricalBiasAnalyzer()

    # Analyze bias for each period
    results = {}
    for period in periods:
        print(f"Analyzing period: {period}")
        text = load_corpus_for_period(period)
        bias_scores = analyzer.analyze_bias(text, target_groups, positive_attrs, negative_attrs)
        results[period] = bias_scores
        print(f"Period {period} results: {bias_scores}")

    # Plot bias over time
    plot_bias_over_time(results, target_groups)


if __name__ == "__main__":
    main()
