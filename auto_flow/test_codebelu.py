from codebleu import calc_codebleu
ground_truth_code = "print(1)"
generated_code = "print(1)"
result = calc_codebleu(
         references=[ground_truth_code], 
        predictions=[generated_code], 
       lang="python",
         # Weights: (N-gram, Weighted N-gram, AST Match, Data Flow Match)
         # 0.25 each is the standard balanced configuration
         weights=(0.25, 0.25, 0.25, 0.25), 
         tokenizer=None
     )