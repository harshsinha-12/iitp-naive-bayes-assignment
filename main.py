"""
Main script for Naive Bayes Sentiment Classification
CS367 - Artificial Intelligence Lab - Assignment 7

This script:
1. Loads the sentiment dataset
2. Performs 5-fold cross-validation on both Multinomial and Bernoulli Naive Bayes
3. Reports accuracy and F1-score for both models
"""

from naive_bayes import MultinomialNaiveBayes, BernoulliNaiveBayes
from evaluation import cross_validate, print_results


def load_data(filename='data.tsv'):
    """
    Load dataset from TSV file

    Args:
        filename: Path to the data file

    Returns:
        List of (text, label) tuples
    """
    data = []

    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                # Split by tab
                parts = line.split('\t')
                if len(parts) >= 2:
                    label = parts[0]
                    text = parts[1]
                    data.append((text, label))

    except FileNotFoundError:
        print(f"Error: File '{filename}' not found!")
        print("Please run 'python3 download_dataset.py' first to generate the dataset.")
        return None

    return data


def main():
    """
    Main function to run the sentiment classification experiment
    """
    print("=" * 60)
    print("Naive Bayes Sentiment Classification")
    print("CS367 - Artificial Intelligence Lab - Assignment 7")
    print("=" * 60)

    # Load dataset
    print("\nLoading dataset...")
    data = load_data('data.tsv')

    if data is None:
        return

    print(f"Loaded {len(data)} samples")

    # Count labels
    label_counts = {}
    for text, label in data:
        label_counts[label] = label_counts.get(label, 0) + 1

    print("\nDataset statistics:")
    for label, count in label_counts.items():
        print(f"  {label}: {count} samples")

    # Perform 5-fold cross-validation for Multinomial Naive Bayes
    print("\n" + "=" * 60)
    print("Running 5-fold cross-validation for Multinomial Naive Bayes...")
    print("=" * 60)

    multinomial_results = cross_validate(
        MultinomialNaiveBayes,
        data,
        k=5,
        alpha=1.0  # Laplace smoothing
    )

    print_results("Multinomial Naive Bayes", multinomial_results)

    # Perform 5-fold cross-validation for Bernoulli Naive Bayes
    print("\n" + "=" * 60)
    print("Running 5-fold cross-validation for Bernoulli Naive Bayes...")
    print("=" * 60)

    bernoulli_results = cross_validate(
        BernoulliNaiveBayes,
        data,
        k=5,
        alpha=1.0  # Laplace smoothing
    )

    print_results("Bernoulli Naive Bayes", bernoulli_results)

    # Comparison
    print("\n" + "=" * 60)
    print("Model Comparison")
    print("=" * 60)
    print(f"\n{'Model':<30} {'Accuracy':<12} {'F1-Score':<12}")
    print("-" * 60)

    mult_avg = multinomial_results['average_metrics']
    bern_avg = bernoulli_results['average_metrics']

    print(f"{'Multinomial Naive Bayes':<30} {mult_avg['accuracy']:<12.4f} {mult_avg['f1_score']:<12.4f}")
    print(f"{'Bernoulli Naive Bayes':<30} {bern_avg['accuracy']:<12.4f} {bern_avg['f1_score']:<12.4f}")
    print("-" * 60)

    # Determine best model
    if mult_avg['f1_score'] > bern_avg['f1_score']:
        best_model = "Multinomial Naive Bayes"
        improvement = mult_avg['f1_score'] - bern_avg['f1_score']
    else:
        best_model = "Bernoulli Naive Bayes"
        improvement = bern_avg['f1_score'] - mult_avg['f1_score']

    print(f"\nBest model: {best_model}")
    print(f"F1-Score improvement: {improvement:.4f}")

    print("\n" + "=" * 60)
    print("Experiment completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
