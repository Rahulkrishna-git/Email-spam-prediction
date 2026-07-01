# Test suite for verifying the Naive Bayes spam classifier implementation.
import sys
from classifier import NaiveBayesClassifier

def run_tests():
    print("Starting classifier tests...")
    
    # 1. Test initialization
    clf = NaiveBayesClassifier(alpha=1.0)
    assert clf.alpha == 1.0, "Alpha mismatch"
    assert clf.num_docs == 0, "Initial docs should be 0"
    print("[OK] Initialization test passed.")
    
    # 2. Test tokenization
    tokens = clf.tokenize("Hello, World! This is a test 123.")
    expected_tokens = ["hello", "world", "this", "is", "a", "test", "123"]
    assert tokens == expected_tokens, f"Tokenization mismatch: {tokens} vs {expected_tokens}"
    print("[OK] Tokenization test passed.")

    # 3. Test empty/edge cases
    empty_prediction = clf.predict("")
    assert empty_prediction['label'] == 'ham', "Empty prediction label should default to ham"
    assert empty_prediction['spam_probability'] == 0.5, "Empty prediction probability should be 0.5"
    print("[OK] Empty input test passed.")

    # 4. Test training
    training_data = [
        {"text": "buy cheap watches online pharmacy", "category": "spam"},
        {"text": "guaranteed lottery cash winner prize", "category": "spam"},
        {"text": "urgent account suspended update details", "category": "spam"},
        {"text": "project roadmap meeting schedule team", "category": "ham"},
        {"text": "dinner tonight restaurant time see you", "category": "ham"},
        {"text": "invoice file payment due Friday thanks", "category": "ham"}
    ]
    clf.train(training_data)
    
    assert clf.num_docs == 6, "Total docs count mismatch"
    assert clf.class_counts['spam'] == 3, "Spam doc count mismatch"
    assert clf.class_counts['ham'] == 3, "Ham doc count mismatch"
    assert len(clf.vocab) > 0, "Vocabulary should not be empty"
    print("[OK] Training data load test passed.")

    # 5. Test classification of a spam sentence
    spam_test = "lottery winner guaranteed cash"
    pred_spam = clf.predict(spam_test)
    assert pred_spam['label'] == 'spam', f"Should be spam, got {pred_spam['label']}"
    assert pred_spam['spam_probability'] > 0.5, f"Spam probability should be > 0.5, got {pred_spam['spam_probability']}"
    print(f"[OK] Spam prediction test passed ({pred_spam['spam_probability']:.4f}).")

    # 6. Test classification of a ham sentence
    ham_test = "meeting team roadmap Friday"
    pred_ham = clf.predict(ham_test)
    assert pred_ham['label'] == 'ham', f"Should be ham, got {pred_ham['label']}"
    assert pred_ham['spam_probability'] < 0.5, f"Spam probability should be < 0.5, got {pred_ham['spam_probability']}"
    print(f"[OK] Ham prediction test passed ({pred_ham['spam_probability']:.4f}).")

    # 7. Test unseen words
    unseen_test = "completely unfamiliar words and phrases"
    pred_unseen = clf.predict(unseen_test)
    # With equal priors and zero matching vocab words, it should be exactly 0.5
    assert abs(pred_unseen['spam_probability'] - 0.5) < 1e-9, f"Should be 0.5 for purely unseen words, got {pred_unseen['spam_probability']}"
    print("[OK] Unseen words test passed.")

    # 8. Test dynamic retraining
    stats_before = clf.get_stats()
    clf.train_single("click here for cheap drugs", "spam")
    stats_after = clf.get_stats()
    
    assert stats_after['total_docs'] == stats_before['total_docs'] + 1, "Doc count did not increment"
    assert stats_after['spam_docs'] == stats_before['spam_docs'] + 1, "Spam doc count did not increment"
    assert "drugs" in clf.vocab, "New word 'drugs' not added to vocabulary"
    print("[OK] Incremental training test passed.")

    print("\nAll classifier tests passed successfully! [OK]")

if __name__ == '__main__':
    run_tests()
