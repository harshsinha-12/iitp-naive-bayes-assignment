"""
Demo script to test the Naive Bayes classifier with custom sentences
"""

from naive_bayes import MultinomialNaiveBayes, BernoulliNaiveBayes


def load_data(filename='data.tsv'):
    """
    Load dataset from TSV file

    Args:
        filename: Path to the data file

    Returns:
        Tuple of (texts, labels)
    """
    texts = []
    labels = []

    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split('\t')
            if len(parts) >= 2:
                labels.append(parts[0])
                texts.append(parts[1])

    return texts, labels


def demo_classifier(classifier_class, classifier_name):
    """
    Demo a classifier with custom test sentences

    Args:
        classifier_class: Class of the classifier
        classifier_name: Name for display
    """
    print(f"\n{'=' * 60}")
    print(f"Demo: {classifier_name}")
    print(f"{'=' * 60}")

    # Load and train on full dataset
    print("Training classifier on full dataset...")
    X_train, y_train = load_data('data.tsv')

    classifier = classifier_class(alpha=1.0)
    classifier.train(X_train, y_train)

    print("Training complete!")

    # Test sentences
    test_sentences = [
        "This movie is absolutely wonderful and entertaining!",
        "I hated every minute of this terrible film.",
        "Great story with amazing visuals and acting.",
        "Boring and poorly made, complete waste of time.",
        "Fantastic experience, would watch again!",
        "Disappointing and forgettable movie.",
        "Loved the brilliant performances by all actors.",
        "Awful script and unconvincing characters.",
        "Best film I've seen this year!",
        "Not recommended, very bad quality.",
    ]

    print(f"\n{'Prediction Results:'}")
    print(f"{'-' * 60}")
    print(f"{'Sentence':<50} {'Prediction':<12}")
    print(f"{'-' * 60}")

    predictions = classifier.predict(test_sentences)

    for sentence, prediction in zip(test_sentences, predictions):
        # Truncate long sentences for display
        display_sentence = sentence if len(sentence) <= 47 else sentence[:44] + "..."
        print(f"{display_sentence:<50} {prediction:<12}")

    print(f"{'-' * 60}\n")


def main():
    """
    Run demo for both classifiers
    """
    print("=" * 60)
    print("Naive Bayes Sentiment Classifier - Demo")
    print("=" * 60)

    # Demo Multinomial Naive Bayes
    demo_classifier(MultinomialNaiveBayes, "Multinomial Naive Bayes")

    # Demo Bernoulli Naive Bayes
    demo_classifier(BernoulliNaiveBayes, "Bernoulli Naive Bayes")

    print("=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
