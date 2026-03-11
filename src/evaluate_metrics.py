import pandas as pd
import evaluate
import argparse
import os
from rouge import Rouge

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True, help="Path to eval_caption.csv")
    args = parser.parse_args()

    if not os.path.exists(args.input_csv):
        print(f"Error: File {args.input_csv} not found.")
        return

    df = pd.read_csv(args.input_csv)
    
    # Check if required columns exist
    if 'Ground Truth' not in df.columns or 'pred' not in df.columns:
        print("Error: CSV must contain 'Ground Truth' and 'pred' columns.")
        return

    references = df['Ground Truth'].astype(str).tolist()
    predictions = df['pred'].astype(str).tolist()

    # Filter out empty strings to avoid errors
    valid_indices = [i for i, (p, r) in enumerate(zip(predictions, references)) if p.strip() and r.strip()]
    predictions = [predictions[i] for i in valid_indices]
    references = [references[i] for i in valid_indices]

    if not predictions:
        print("Error: No valid predictions/references found in CSV.")
        return

    # Load BLEU from 'evaluate'
    bleu = evaluate.load("bleu")
    
    # Use 'rouge' package (rouge 1.0.1)
    rouge_calc = Rouge()

    print(f"\nCalculating metrics for {len(predictions)} samples...")
    
    # Calculate BLEU (1-4)
    # references for BLEU in 'evaluate' should be a list of lists: [[ref1], [ref2], ...]
    bleu_results = bleu.compute(predictions=predictions, references=[[r] for r in references])
    
    # Calculate ROUGE using 'rouge' library
    rouge_results = rouge_calc.get_scores(predictions, references, avg=True)

    results_text = (
        "\n--- Evaluation Results ---\n"
        f"BLEU (Cumulative): {bleu_results['bleu']:.4f}\n"
        f"BLEU-1: {bleu_results['precisions'][0]:.4f}\n"
        f"BLEU-2: {bleu_results['precisions'][1]:.4f}\n"
        f"BLEU-3: {bleu_results['precisions'][2]:.4f}\n"
        f"BLEU-4: {bleu_results['precisions'][3]:.4f}\n"
        f"ROUGE-1 (F1): {rouge_results['rouge-1']['f']:.4f}\n"
        f"ROUGE-2 (F1): {rouge_results['rouge-2']['f']:.4f}\n"
        f"ROUGE-L (F1): {rouge_results['rouge-l']['f']:.4f}\n"
        "--------------------------\n"
    )
    print(results_text)

    # Save results to a report file
    output_dir = os.path.dirname(args.input_csv)
    output_report = os.path.join(output_dir, "evaluation_report.txt")
    with open(output_report, "w") as f:
        f.write("SPINE Evaluation Metrics Report\n")
        f.write("==============================\n")
        f.write(results_text)
    
    print(f"Report saved to: {output_report}")

if __name__ == "__main__":
    main()
