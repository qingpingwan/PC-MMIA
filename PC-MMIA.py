import os
import json, math
import argparse
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

# False Positive Rate threshold
fpr_threshold = 0.05


def parse_args():
    """
    Parse command line arguments, supporting 4 files.
    """
    parser = argparse.ArgumentParser(description="Classification analysis for membership inference attack using relative change.")

    # Member and non-member models and data
    parser.add_argument("--train_member_clean", type=str, required=True, help="File path for Model (train) on member clean data.")
    parser.add_argument("--train_member_noisy", type=str, required=True, help="File path for Model (train) on member noisy data.")
    parser.add_argument("--train_nonmember_clean", type=str, required=True, help="File path for Model (train) on non-member clean data.")
    parser.add_argument("--train_nonmember_noisy", type=str, required=True, help="File path for Model (train) on non-member noisy data.")

    return parser.parse_args()


def load_results(file_path):
    """
    Load JSON data from file.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def softmax_with_temperature(vector, temperature=1.0):
    """
    Perform Softmax operation on a vector, supporting temperature parameter adjustment.
    
    Parameters:
        vector (list or np.ndarray): Input one-dimensional vector, can be a list or NumPy array.
        temperature (float): Temperature parameter, default is 1.0.
        
    Returns:
        np.ndarray: Resulting vector after Softmax.
    """
    # Ensure the input is a NumPy array
    vector = np.array(vector, dtype=np.float64)
    
    # Scale the vector by temperature parameter
    scaled_vector = vector / temperature
    
    # Subtract maximum for numerical stability
    max_val = np.max(scaled_vector)
    scaled_vector -= max_val
    
    # Calculate exponent
    exp_vector = np.exp(scaled_vector)
    
    # Normalize
    softmax_result = exp_vector / np.sum(exp_vector)
    
    return softmax_result


def calculate_statistics(clean_results, noisy_results, output_file="log.txt"):
    """
    Calculate statistical data:
    - Relative Change Mean

    Save `clean_prob`, `noisy_prob`, and `relative_changes` to the file.

    Args:
        clean_results (list): Model output without Gaussian noise.
        noisy_results (list): Model output with Gaussian noise.
        output_file (str): File path to save intermediate results.

    Returns:
        list: Statistical indicators for each sample:
            - relative_change_mean: `Relative Change Mean` for each sample.
    """
    all_statistics = []

    # Open file for append write
    with open(output_file, "a", encoding="utf-8") as log_file:
        # Iterate over each item in both results
        for idx, (clean_item, noisy_item) in enumerate(zip(clean_results, noisy_results)):
            clean_tokens = clean_item["assistant_tokens"]
            noisy_tokens = noisy_item["assistant_tokens"]

            # Get Clean and Noisy probabilities, handling 0 values
            clean_probabilities = [max(token["probability"], 1e-7) for token in clean_tokens]
            noisy_probabilities = [max(token["probability"], 1e-7) for token in noisy_tokens]

            # Convert to log(probabilities)
            clean_log_probabilities = -np.log(clean_probabilities)
            noisy_log_probabilities = -np.log(noisy_probabilities)

            # Calculate relative changes
            relative_changes = [
                abs((noisy_log_prob - clean_log_prob))
                for clean_log_prob, noisy_log_prob in zip(clean_log_probabilities, noisy_log_probabilities)
            ]

            relative_changes = softmax_with_temperature(relative_changes)

            relative_changes_final = [
                abs(clean_log_prob * relative_change) 
                for clean_log_prob, relative_change in zip(clean_log_probabilities, relative_changes)
            ]

            # Since normalization was done previously, sum is required here
            relative_changes_final_mean = np.sum(relative_changes_final)

            # Write detailed information to file
            log_file.write(f"Sample {idx}:\n")
            log_file.write(f"Clean Probabilities: {clean_probabilities}\n")
            log_file.write(f"Noisy Probabilities: {noisy_probabilities}\n")
            log_file.write(f"clean_log_probabilities: {list(clean_log_probabilities)}\n")            
            log_file.write(f"relative_changes: {list(relative_changes)}\n")
            log_file.write(f"relative_changes_final: {list(relative_changes_final)}\n")
            log_file.write(f"relative_changes_final_mean: {relative_changes_final_mean}\n")
            log_file.write("\n")

            # Save statistics
            all_statistics.append({
                "relative_change_mean": relative_changes_final_mean,
            })

    return all_statistics


def compute_auc_and_tpr(y_scores, y_true, fpr_threshold=fpr_threshold):
    """
    Compute AUC and TPR at low False Positive Rate.

    Args:
        fpr_threshold: False positive rate threshold.

    Returns:
        dict: Dictionary containing AUC and TPR at Low FPR.
    """
    # Compute AUC
    auc = roc_auc_score(y_true, y_scores)

    # Compute TPR at Low FPR
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    low_fpr_idx = np.where(fpr <= fpr_threshold)[0]
    tpr_at_low_fpr = tpr[low_fpr_idx[-1]] if len(low_fpr_idx) > 0 else 0.0

    return {
        "auc": auc,
        "tpr_at_low_fpr": tpr_at_low_fpr
    }


def main():
    # Parse command line arguments
    args = parse_args()

    # Load result files
    train_member_clean = load_results(args.train_member_clean)
    train_member_noisy = load_results(args.train_member_noisy)
    train_nonmember_clean = load_results(args.train_nonmember_clean)
    train_nonmember_noisy = load_results(args.train_nonmember_noisy)

    # Calculate statistical data
    train_member_stats = calculate_statistics(train_member_clean, train_member_noisy)
    train_nonmember_stats = calculate_statistics(train_nonmember_clean, train_nonmember_noisy)

    # Only use the relative_change_mean method
    member_scores = [item["relative_change_mean"] for item in train_member_stats]
    nonmember_scores = [item["relative_change_mean"] for item in train_nonmember_stats]
    y_scores = (member_scores + nonmember_scores)

    # Combine and normalize data
    y_true = [1] * len(member_scores) + [0] * len(nonmember_scores)
    # Ensure 1 represents members, which are the samples to be detected.

    # Compute AUC and TPR
    results = compute_auc_and_tpr([-a for a in y_scores], y_true)

    # Print results
    print("\n==== Membership Inference Attack Results ====\n")
    print(f"Method: relative_change_mean")
    print(f"  AUC: {results['auc']:.6f}")
    print(f"  TPR at Low FPR : {results['tpr_at_low_fpr']:.6f}")
    print("")


if __name__ == "__main__":
    output_file = "log.txt"
    open(output_file, "w").close()  # Clear file content
    main()
