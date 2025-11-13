"""
Evaluation utilities for Naive Bayes classifier
Includes metrics calculation and cross-validation
"""

import random


def calculate_metrics(y_true, y_pred, positive_label='positive'):
    """
    Calculate accuracy and F1-score

    Args:
        y_true: List of true labels
        y_pred: List of predicted labels
        positive_label: Label to consider as positive class (default='positive')

    Returns:
        Dictionary containing accuracy and F1-score
    """
    # Calculate accuracy
    correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
    accuracy = correct / len(y_true) if len(y_true) > 0 else 0

    # Calculate confusion matrix components for binary classification
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    true_negatives = 0

    for true, pred in zip(y_true, y_pred):
        if true == positive_label and pred == positive_label:
            true_positives += 1
        elif true != positive_label and pred == positive_label:
            false_positives += 1
        elif true == positive_label and pred != positive_label:
            false_negatives += 1
        else:
            true_negatives += 1

    # Calculate precision and recall
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0

    # Calculate F1-score
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'true_positives': true_positives,
        'false_positives': false_positives,
        'true_negatives': true_negatives,
        'false_negatives': false_negatives
    }


def k_fold_split(data, k=5, shuffle=True, random_seed=42):
    """
    Split data into k folds for cross-validation

    Args:
        data: List of (text, label) tuples
        k: Number of folds (default=5)
        shuffle: Whether to shuffle data before splitting (default=True)
        random_seed: Random seed for reproducibility (default=42)

    Returns:
        List of k folds, each fold is a list of (text, label) tuples
    """
    # Create a copy of the data
    data_copy = data.copy()

    # Shuffle if required
    if shuffle:
        random.seed(random_seed)
        random.shuffle(data_copy)

    # Calculate fold size
    fold_size = len(data_copy) // k
    folds = []

    # Create k folds
    for i in range(k):
        start_idx = i * fold_size

        # Last fold gets remaining samples
        if i == k - 1:
            fold = data_copy[start_idx:]
        else:
            end_idx = start_idx + fold_size
            fold = data_copy[start_idx:end_idx]

        folds.append(fold)

    return folds


def cross_validate(classifier_class, data, k=5, **classifier_params):
    """
    Perform k-fold cross-validation

    Args:
        classifier_class: Class of the classifier to use (not instantiated)
        data: List of (text, label) tuples
        k: Number of folds (default=5)
        **classifier_params: Additional parameters to pass to classifier constructor

    Returns:
        Dictionary containing average metrics and per-fold results
    """
    # Split data into k folds
    folds = k_fold_split(data, k=k)

    fold_results = []

    # Perform k-fold cross-validation
    for i in range(k):
        # Use fold i as test set, rest as training set
        test_fold = folds[i]
        train_folds = [folds[j] for j in range(k) if j != i]

        # Flatten training folds
        train_data = []
        for fold in train_folds:
            train_data.extend(fold)

        # Extract texts and labels
        X_train = [text for text, label in train_data]
        y_train = [label for text, label in train_data]

        X_test = [text for text, label in test_fold]
        y_test = [label for text, label in test_fold]

        # Train classifier
        classifier = classifier_class(**classifier_params)
        classifier.train(X_train, y_train)

        # Make predictions
        y_pred = classifier.predict(X_test)

        # Calculate metrics
        metrics = calculate_metrics(y_test, y_pred)

        fold_results.append({
            'fold': i + 1,
            'metrics': metrics
        })

    # Calculate average metrics
    avg_accuracy = sum(result['metrics']['accuracy'] for result in fold_results) / k
    avg_precision = sum(result['metrics']['precision'] for result in fold_results) / k
    avg_recall = sum(result['metrics']['recall'] for result in fold_results) / k
    avg_f1_score = sum(result['metrics']['f1_score'] for result in fold_results) / k

    return {
        'average_metrics': {
            'accuracy': avg_accuracy,
            'precision': avg_precision,
            'recall': avg_recall,
            'f1_score': avg_f1_score
        },
        'fold_results': fold_results
    }


def print_results(model_name, cv_results):
    """
    Print cross-validation results in a formatted way

    Args:
        model_name: Name of the model
        cv_results: Results from cross_validate function
    """
    print(f"\n{'=' * 60}")
    print(f"{model_name} - Cross-Validation Results")
    print(f"{'=' * 60}")

    # Print per-fold results
    print(f"\nPer-Fold Results:")
    print(f"{'-' * 60}")
    print(f"{'Fold':<6} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print(f"{'-' * 60}")

    for result in cv_results['fold_results']:
        fold_num = result['fold']
        metrics = result['metrics']
        print(f"{fold_num:<6} {metrics['accuracy']:<12.4f} {metrics['precision']:<12.4f} "
              f"{metrics['recall']:<12.4f} {metrics['f1_score']:<12.4f}")

    # Print average results
    print(f"{'-' * 60}")
    avg = cv_results['average_metrics']
    print(f"{'Avg':<6} {avg['accuracy']:<12.4f} {avg['precision']:<12.4f} "
          f"{avg['recall']:<12.4f} {avg['f1_score']:<12.4f}")
    print(f"{'-' * 60}")

    # Print summary
    print(f"\nSummary:")
    print(f"  Average Accuracy:  {avg['accuracy']:.4f} ({avg['accuracy']*100:.2f}%)")
    print(f"  Average Precision: {avg['precision']:.4f}")
    print(f"  Average Recall:    {avg['recall']:.4f}")
    print(f"  Average F1-Score:  {avg['f1_score']:.4f}")
    print(f"{'=' * 60}\n")
