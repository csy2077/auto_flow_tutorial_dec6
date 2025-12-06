import json

# 1. LOAD THE FILE
with open('/fs-computility-new/UPDZ02_sunhe/shared/DPI/DPItorch/question.json', 'r') as f:
    data = json.load(f)

# 2. ACCESS THE LIST OF QUESTIONS
# The root key is "questions", which contains a list
all_questions = data['questions']

print(f"Loaded {len(all_questions)} questions.\n")

# 3. LOOP THROUGH EACH QUESTION
for i, q in enumerate(all_questions):
    print(f"--- Question {i+1} ---")
    
    # Access individual fields using their keys
    f_name = q['function_name']
    prompt = q['question_prompt']
    code   = q['provided_code']
    
    print(f"Target Function: {f_name}")
    print(f"Prompt Length: {len(prompt)} chars")
    print(f"Code Length: {code} chars")
    print("")