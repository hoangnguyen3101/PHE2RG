import pandas as pd
import evaluate
import argparse
import os


def evaluate_from_csv(csv_path, save_dir):

    # load csv
    df = pd.read_csv(csv_path)

    # remove whitespace from column names
    df.columns = df.columns.str.strip()

    # read columns
    ground_truths = df["Ground Truth"].astype(str).tolist()
    predictions = df["pred"].astype(str).tolist()

    # format reference for BLEU
    references = [[gt] for gt in ground_truths]

    # load metrics
    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")
    meteor = evaluate.load("meteor")
    bertscore = evaluate.load("bertscore")

    results = {}

    # BLEU
    bleu_score = bleu.compute(
        predictions=predictions,
        references=references,
        max_order=1
    )
    results["BLEU"] = bleu_score["bleu"]

    # ROUGE
    rouge_score = rouge.compute(
        predictions=predictions,
        references=ground_truths
    )
    results["ROUGE-1"] = rouge_score["rouge1"]

    # METEOR
    meteor_score = meteor.compute(
        predictions=predictions,
        references=ground_truths
    )
    results["METEOR"] = meteor_score["meteor"]

    # BERTScore
    bert = bertscore.compute(
        predictions=predictions,
        references=ground_truths,
        lang="en"
    )
    results["BERT-F1"] = sum(bert["f1"]) / len(bert["f1"])

    # print results
    print("\n===== Evaluation Results =====")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    # save results
    os.makedirs(save_dir, exist_ok=True)

    result_df = pd.DataFrame([results])
    save_path = os.path.join(save_dir, "scores.csv")
    result_df.to_csv(save_path, index=False)

    print(f"\nSaved results to: {save_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv_path",
        type=str,
        required=True,
        help="Path to prediction CSV file"
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        default="./eval_scores",
        help="Directory to save evaluation results"
    )

    args = parser.parse_args()

    evaluate_from_csv(args.csv_path, args.save_dir)


if __name__ == "__main__":
    main()