## Dec 4 2025, the dependency on previous extract function is removed, this code only depending on the 
import difflib
from openai import OpenAI
import os
from codebleu import calc_codebleu
import re
import numpy as np
from find_subfunction import analyze_code_structure
import subprocess
import threading
import sys
def load_code_from_file(filepath):
    """Reads the raw source code from a file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not find file: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()

def run_command_streaming(command, cwd, log_file_path, timeout=None):
    print(f"  [Exec] Streaming output to console and {log_file_path}...")
    
    f_log = open(log_file_path, 'w', encoding='utf-8')
    
    process = subprocess.Popen(
        command,
        cwd=cwd,
        shell=True,
        stdout=subprocess.PIPE,     
        stderr=subprocess.STDOUT,
        text=True,                  
        bufsize=1,                  
        encoding='utf-8',
        errors='replace'            
    )
    
    def stream_reader(proc, log_file):
        try:
            for line in proc.stdout:
                # print(line) -> REMOVE THIS (Double printing)
                sys.stdout.write(line) # Writes the line exactly as is
                log_file.write(line)
                # log_file.flush() -> Not strictly necessary every line if bufsize is managed, but safe to keep
        except Exception as e:
            # Print the error instead of passing silently so you know why it fails
            sys.stderr.write(f"\n[Stream Error] {e}\n")

    t = threading.Thread(target=stream_reader, args=(process, f_log))
    t.daemon = True
    t.start()
    
    result_code = -1
    status_msg = ""

    try:
        process.wait(timeout=timeout)
        result_code = process.returncode
        
        # Determine status message based on code
        if result_code == 0:
            status_msg = "Success"
        else:
            status_msg = "Finished with Errors"
        
    except subprocess.TimeoutExpired:
        print(f"\n  [Error] Process timed out after {timeout} seconds. Killing...")
        process.kill()
        result_code = -1
        status_msg = "TIMEOUT_EXPIRED"
        
    except Exception as e:
        print(f"\n  [Error] Exception during execution: {e}")
        process.kill()
        result_code = -1
        status_msg = str(e)
        
    finally:
        # CRITICAL FIX: Remove timeout or make it very long.
        # We must allow the reader thread to finish draining the pipe
        # after the process has exited.
        t.join() 
        f_log.close()

    return result_code, status_msg

def validate_semantic_similarity(reference_code, generated_code, client, embedding_model):
    """
    Calculates the Cosine Similarity between the embeddings of two code snippets.
    Returns a score between 0 and 100.
    """
    # 1. Get Embeddings
    # 'text-embedding-3-small' is cheap and very good at code semantics
    response = client.embeddings.create(
        input=[reference_code, generated_code],
        model=embedding_model
    )
    
    vec_ref = response.data[0].embedding
    vec_gen = response.data[1].embedding
    
    # 2. Compute Cosine Similarity
    # Similarity = (A . B) / (||A|| * ||B||)
    dot_product = np.dot(vec_ref, vec_gen)
    norm_ref = np.linalg.norm(vec_ref)
    norm_gen = np.linalg.norm(vec_gen)
    
    similarity = dot_product / (norm_ref * norm_gen)
    
    return similarity * 100
def _calculate_code_similarity(generated_code, ground_truth_code):
    """
    Calculates CodeBLEU score between generated code and ground truth.
    Returns a score between 0 and 100.
    """
    # CodeBLEU expects lists of strings (to handle batching), 
    # so we wrap our single strings in lists.
    result = calc_codebleu(
        references=[ground_truth_code], 
        predictions=[generated_code], 
        lang="python",
        # Weights: (N-gram, Weighted N-gram, AST Match, Data Flow Match)
        # 0.25 each is the standard balanced configuration
        weights=(0.25, 0.25, 0.25, 0.25), 
        tokenizer=None
    )
    
    # The library returns a dict, we want the aggregate score
    # Result key is usually 'codebleu'
    return result['codebleu'] * 100


def validate_section_clarity(explanation_text, ground_truth_code, coder_client, embedding_client,coder_model="gpt-4o", embedding_model = None):
    """
    Returns a score (0-100) indicating how well the explanation describes the code.
    """
    # Prompt the Coder LLM to reconstruct code based ONLY on the explanation
    coder_prompt = f"""
    You are an expert Python coder. 
    Read the following technical explanation of one or several functions:
    
    \"\"\"
    {explanation_text}
    \"\"\"
    
    Based STRICTLY on this explanation, write the corresponding Python functions.
    - Use specific variable names if mentioned in the text.
    - If the text is vague, make your best guess (this will lower the score, which is intended).
    - Output ONLY the python code block.
    - If the technical explanation mentioned several functions, you should implement all of them.
    """
    # print("%"*15)
    # print("coder_prompt", coder_prompt)
    response = coder_client.chat.completions.create(
        model=coder_model,
        messages=[{"role": "user", "content": coder_prompt}],
        temperature=0.0
    )
    
    reconstructed_code = response.choices[0].message.content.replace("```python", "").replace("```", "").strip()
    print("*"*15)
    print("ground_truth_code", ground_truth_code)
    print("#"*15)
    print("reconstructed_code", reconstructed_code)
    # Calculate Similarity Ratio
    # Normalize whitespace to ensure fair comparison
    similarity_score = validate_semantic_similarity(reconstructed_code, ground_truth_code, embedding_client, embedding_model)
    
    return similarity_score, reconstructed_code

def validate_section_clarity_by_eval_code(explanation_text, coder_client, coder_model, eval_working_folder, title, function_name = None):
    """
    Returns a score (0-100) indicating how well the explanation describes the code.
    """
    # Prompt the Coder LLM to reconstruct code based ONLY on the explanation
    coder_prompt = f"""
    You are an expert Python coder. 
    Read the following technical explanation of one or several functions:
    
    \"\"\"
    {explanation_text}
    \"\"\"
    
    Based STRICTLY on this explanation, write the corresponding Python functions.
    - Use specific variable names if mentioned in the text.
    - If the text is vague, make your best guess (this will lower the score, which is intended).
    - Output ONLY the python code block.
    - If the technical explanation mentioned several functions, you should implement all of them.
    """
    # print("%"*15)
    # print("coder_prompt", coder_prompt)
    response = coder_client.chat.completions.create(
        model=coder_model,
        messages=[{"role": "user", "content": coder_prompt}],
        temperature=0.0
    )
    
    reconstructed_code = response.choices[0].message.content.replace("```python", "").replace("```", "").strip()
    if title == "Data Preprocessing":
        function_name = "load_and_preprocess_data"
    elif title == "Forward Operator Implementation":
        function_name = "forward_operator"
    elif title == "Core Loop of Inverse Algorithm (Focus!)":
        function_name = "run_inversion"
    elif title == "Definition and Implementation of Evaluation Metrics":
        function_name = "evaluate_results"
    else:
        function_name = function_name
    gt_code = f"agent_{function_name}.py"
    gt_code_path = os.path.join(eval_working_folder, gt_code)
    gt_save_path =  os.path.join(eval_working_folder, f"gt_{function_name}.py")
    if os.path.exists(gt_save_path):
        pass
    else:
        with open(gt_code_path, 'r', encoding='utf-8', errors='ignore') as f:
            gt_code = f.read()
        with open(gt_save_path, 'w', encoding='utf-8', errors='ignore') as f:
            f.write(gt_code)
    with open(gt_code_path, 'w', encoding='utf-8') as f:
        f.write(reconstructed_code)
    test_filename = f"test_{function_name}.py"
    test_filepath = os.path.join(eval_working_folder, test_filename)
    test_cmd = f"python {test_filename}"
    execution_log_path = os.path.join(eval_working_folder, "log","execution_log.txt")
    return_code, _ = run_command_streaming(
                test_cmd,
                cwd=eval_working_folder,
                log_file_path=execution_log_path,
                timeout=None 
            )
    
    if os.path.exists(execution_log_path):
        with open(execution_log_path, 'r', encoding='utf-8', errors='ignore') as f:
            test_output_content = f.read()

    if return_code == 0:
        status = "success"
        hint_for_tutorial = None
        
    else:
        print("  -> FAILED (Runtime Error or Assertion Error)")
        # print(f"STDERR snippet: {test_res.stderr[:300]}...")
        # 提取错误日志的最后一部分给 LLM
        # 避免把几百兆的训练日志全喂给 LLM
        max_chars = 2000
        error_tail = test_output_content[-max_chars:] if len(test_output_content) > max_chars else test_output_content
        
        # print(f"Error Tail: {error_tail[-200:]}")
        
        # 将错误信息存入变量，供下一次循环构建 Prompt 使用
        test_res_stderr = f"Execution failed. Log tail:\n\n{error_tail}"
        status = "failed"
        hint_for_tutorial = test_res_stderr
    # print("hint_for_tutorial", hint_for_tutorial)
    print("hint", hint_for_tutorial)
    # assert 1==0
   
    return status, hint_for_tutorial, reconstructed_code


    

def generate_verified_tutorial(writer_client, verified_client, sections_config, paper_text, writer_model, verified_coder, final_eval_function_lists, eval_working_folder):
    full_tutorial_markdown = ""
    previous_context = "" 
    
    exec_log_folder = os.path.join(eval_working_folder, "log")
    os.makedirs(exec_log_folder, exist_ok=True)
    
    for section in sections_config:
        ## dealing with main function
        if section['n'] < 8:
            print(f"\n=== Processing Section {section['n']}: {section['title']} ===")
            
            # --- A. Determine Mode (Theory vs Code) ---
            has_code = section.get('code') is not None
            
            attempts = 0
            max_attempts = 20 if has_code else 1 # No need to loop theory sections
            is_verified = False
            error_history = []

            
            while attempts < max_attempts and not is_verified:
                
                # --- B. Construct the Dynamic Prompt ---
                if has_code and attempts == 0:
                    function_count = section['code'].count("def ")
                    # MODE 1: CODING SECTION (Complex Structure)
                    if function_count > 1:
                    # --- MODE A: COMPLEX / MULTI-FUNCTION ---
                    # Use the hierarchy prompt you just designed
                        structure_instructions = """
                        The code contains several functions.
                        You Must LIST OUT EVERY FUNCTION!
                        Structure Part B (Engineer's View) with two specific subsections:
                        1. **Subsection 1: Architecture Diagram:** Explain the data flow between different functions. Explicitly distinguish between "Static Pre-computation" (Factory) and "Dynamic Runtime" (Forward Pass).
                        2. **Subsection 2: Function-by-Function Logic:** Explain inputs/outputs for every function individually.
                        - Write a step-by-step numbered list mapping the inputs to the outputs.
                        - Explain the logic within the functions clearly.
                        
                        STRICT RULE: Be specific about how functions pass data to each other (e.g., "Function A returns indices used by Function B").
                        """
                    else:
                        # --- MODE B: SIMPLE / SINGLE-FUNCTION ---
                        # Use the linear prompt (better for Data Loading / Metrics)
                        structure_instructions = """
                        The code only contain one function.
                        Structure Part B (Engineer's View) as a linear **Implementation Blueprint**:
                        - Write a step-by-step numbered list mapping the inputs to the outputs.
                        - Explain the logic within the single function clearly.
                        
                        STRICT RULE: Be specific about variable names logic so a coder could reconstruct it.
                        """


                    instructions = f"""
                    Structure this section with exactly three parts:
                    1. **Part A: The Physicist's View** (Conceptual Overview with LaTeX math,contain the core math method, but shouldn't be too detailed)
                    2. **Part B: The Engineer's View** (Step-by-step implementation blueprint, easy to reproduce the code based on this content, be detailed as possible!)
                        - Detailed on the input and output information about all the functions, including the inner functions, which always confuse the coder.
                        - You could explicit inform the coder llm not to make the mistakes!
                        - You may tell the coder to use the same functions and its input and output!
                        
                        
                    3. **Part C: The Implementation** (Full code block)

                    {structure_instructions}
                    
                    STRICT RULE: In Part B, be specific about variable names logic so a coder could reconstruct it. The target is to make the reconstruct code pass some unitests.
                    """
                    code_context = f"PROVIDED CODE:\n{section['code']}"
                    prompt = f"""
                    You are writing Section {section['n']}: "{section['title']}" of a scientific tutorial.
                    
                    CONTEXT FROM PREVIOUS SECTION:
                    "{previous_context}"
                    
                    Start immediately with Section {section['n']}. Connect it to the previous context.
                    
                    {instructions}
                    
                    {code_context}
                    """
                elif has_code and attempts > 0:
                    function_count = section['code'].count("def ")
                    # MODE 1: CODING SECTION (Complex Structure)
                    if function_count > 1:
                    # --- MODE A: COMPLEX / MULTI-FUNCTION ---
                    # Use the hierarchy prompt you just designed
                        structure_instructions = """
                        The code contains several functions.
                        Structure Part B (Engineer's View) with two specific subsections:
                        1. **Subsection 1: Architecture Diagram:** Explain the data flow between different functions. Explicitly distinguish between "Static Pre-computation" (Factory) and "Dynamic Runtime" (Forward Pass).
                        2. **Subsection 2: Function-by-Function Logic:** Explain inputs/outputs for every function individually.
                        - Write a step-by-step numbered list mapping the inputs to the outputs.
                        - Explain the logic within the functions clearly.
                        
                        You Must LIST OUT EVERY FUNCTION!
                        STRICT RULE: Be specific about how functions pass data to each other (e.g., "Function A returns indices used by Function B"). 
                        """
                    else:
                        # --- MODE B: SIMPLE / SINGLE-FUNCTION ---
                        # Use the linear prompt (better for Data Loading / Metrics)
                        structure_instructions = """
                        The code only contain one function.
                        Structure Part B (Engineer's View) as a linear **Implementation Blueprint**:
                        - Write a step-by-step numbered list mapping the inputs to the outputs.
                        - Explain the logic within the single function clearly.
                        
                        """
                    instructions = f"""
                    Structure this section with exactly three parts:
                    1. **Part A: The Physicist's View** (Conceptual Overview with LaTeX math,contain the core math method, but shouldn't be too detailed)
                    2. **Part B: The Engineer's View** (Step-by-step implementation blueprint, easy to reproduce the code based on this content. Also contain a reminder about the mistakes! be detailed as possible!)
                        - Detailed on the input and output information about all the functions, including the inner functions, which always confuse the coder.
                        - You could explicit inform the coder llm not to make the mistakes!
                        - You may tell the coder to use the same functions and its input and output!
                        - Summary all the errors that occur and lists out the solution to resolve the problems.
                    3. **Part C: The Implementation** (Full code block)

                    {structure_instructions}
                    
                    STRICT RULE: In Part B, be specific about variable names logic so a coder could reconstruct it. The target is to make the reconstruct code pass some unitests.
                    """
                    code_context = f"PROVIDED CODE:\n{section['code']}"
                    formatted_error_history = "\n".join(
                    [f"Attempt {idx+1} Error: {err}" for idx, err in enumerate(error_history)]
                )
                    prompt = f"""
                    You are writing Section {section['n']}: "{section['title']}" of a scientific tutorial.
                    
                    CONTEXT FROM PREVIOUS SECTION:
                    "{previous_context}"
                    
                    Start immediately with Section {section['n']}. Connect it to the previous context.
                    
                    {instructions}
                    
                    {code_context}

                    And by following your previous Part B: The Engineer's View, 
                    {part_b_text}

                    the coder reproduce the code:
                    {recon_code}

                    And the reason for not passing the test is {hint_for_tutorial}

                    And the coder used to make this mistakes:
                    {formatted_error_history}
                    Please be careful not to make the coder have the same error again!!

                    Analyse the difference between the reference code and the reproduced code, adding more information to your previous Part B! 
                    """
                    error_history.append(hint_for_tutorial)
                    
                else:
                    # MODE 2: THEORY SECTION (Narrative Structure)
                    instructions = """
                    Write a detailed scientific explanation based on the provided paper.
                    Focus on the theoretical contribution and physical background.
                    Use LaTeX for math.
                    """
                    code_context = "No code provided for this section. Focus on theory."

                    prompt = f"""
                    You are writing Section {section['n']}: "{section['title']}" of a scientific tutorial.
                    
                    CONTEXT FROM PREVIOUS SECTION:
                    "{previous_context}"
                    
                    Start immediately with Section {section['n']}. Connect it to the previous context.
                    
                    {instructions}
                    
                    {code_context}
                    """
                # print("prompt", prompt)
                
                # --- C. Call Writer LLM ---
                if writer_model !="Qwen/Qwen3-32B":
                    response = writer_client.chat.completions.create(
                        model=writer_model,
                        messages=[
                            {"role": "system", "content": f"Reference Paper Context: {paper_text}"},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=0
                    )
                else:
                    response = writer_client.chat.completions.create(
    model=writer_model,
    messages=[
                            {"role": "system", "content": f"Reference Paper Context: {paper_text}"},
                            {"role": "user", "content": prompt}
                        ],
    max_tokens=8192,
    temperature=0,
    top_p=0.8,
    extra_body={
        "top_k": 20, 
        "chat_template_kwargs": {"enable_thinking": False},
    },
)
                draft_content = response.choices[0].message.content
                # Section 4: Data Preprocessing

                
#                 draft_content = r"""### Part B: The Engineer's View

# The following blueprint describes the logic for the `load_and_preprocess_data` function. This function utilizes the `ehtim` (EHT Imaging) library to handle UVFITS files and coordinate transformations.

# **Inputs:**
# * `args`: A configuration object containing:
#     * `cuda`: (int) GPU device index.
#     * `obspath`: (str) File path to the UVFITS observation data.
#     * `npix`: (int) Desired image dimension (e.g., 32 or 64).
#     * `prior_fwhm`: (float) FWHM of the Gaussian prior in microarcseconds ($\mu as$).
#     * `fov`: (float) Field of view in $\mu as$.

# **Implementation Blueprint:**

# 1.  **Device Initialization:**
#     * Check if CUDA is available.
#     * If yes, instantiate `device` using `torch.device` and the index `args.cuda`.
#     * Otherwise, set `device` to CPU.

# 2.  **Observation Loading:**
#     * Use the `ehtim` library function `obsdata.load_uvfits()` with `args.obspath` to load the visibility data.
#     * Assign this object to the variable `obs`.

# 3.  **Flux Estimation (Zero Baseline):**
#     * Extract data for the baseline between telescopes 'APEX' and 'ALMA' using `obs.unpack_bl()`.
#     * Compute the median of the amplitude ('amp') from this specific baseline.
#     * Store this value as `flux_const`. This represents the estimated total flux in Janskys.

# 4.  **Unit Conversion:**
#     * Convert `args.prior_fwhm` from microarcseconds to radians using the constant `eh.RADPERUAS`. Store as `prior_fwhm`.
#     * Convert `args.fov` similarly. Store as `fov`.

# 5.  **Prior Image Construction:**
#     * Initialize a variable `zbl` with the value of `flux_const`.
#     * Create an empty image object `prior` using `eh.image.make_square(obs, npix, fov)`.
#     * **Primary Component:** Add a circular Gaussian to `prior` using `.add_gauss()`.
#         * Flux: `zbl`
#         * Geometry tuple: `(prior_fwhm, prior_fwhm, 0, 0, 0)` (representing x-size, y-size, rotation, x-offset, y-offset).
#     * **Stability Component:** Update `prior` by adding a second, negligible Gaussian to ensure non-zero support (helpful for log-based operations).
#         * Flux: `zbl * 1e-6`
#         * Geometry tuple: `(prior_fwhm, prior_fwhm, 0, prior_fwhm, prior_fwhm)`.

# 6.  **Simulation Image Setup:**
#     * Create `simim` as a deep copy of `prior`.
#     * Explicitly overwrite `simim`'s metadata (`ra`, `dec`, `rf`) with values from `obs` to ensure the reconstruction grid aligns perfectly with the observation phase center.

# 7.  **Return:**
#     * Return the tuple `(obs, simim, prior, flux_const, device)`.
# """




                print("draft_content", draft_content)
                
                # --- D. Validation Step (Only if has_code) ---
                if has_code:
                    # 1. Robust Regex to find Part B content
                    # Look for "Part B", followed by "Engineer's View", allow for ###, **, or plain text
                    part_b_pattern = r"(?:###|\*\*|##)?\s*Part B:? The Engineer's View.*?\n(.*?)(?=(?:###|\*\*|##)?\s*Part C|# === Full)"
                    
                    match = re.search(part_b_pattern, draft_content, re.DOTALL | re.IGNORECASE)
                    # match = True                    
                    if match:
                        part_b_text = match.group(1).strip()
                        
                        # Run the Cycle Consistency Check
                        # part_b_text = draft_content
                        print("part_b_text", part_b_text)
                        status, hint_for_tutorial, recon_code = validate_section_clarity_by_eval_code(part_b_text, verified_client,  verified_coder, eval_working_folder,section['title'])
                        print(f"  Attempt {attempts+1}: ")
                        
                        if  status == "success": 
                            is_verified = True
                            print("  -> PASSED.")
                        else:
                            print(f"  -> FAILED. Explanation too vague. And the reason for not passing the test is {hint_for_tutorial}.Regenerating...")
                            attempts += 1
                            continue 
                    else:
                        print("  -> FAILED. Formatting error (Could not regex match 'Part B'). Regenerating...")
                        # Print preview to debug what the model actually wrote
                        print(f"DEBUG PREVIEW: {draft_content[:200]}...") 
                        attempts += 1
                        continue
                else:
                    # Theory sections are automatically accepted
                    is_verified = True

            # --- E. Save and Continue ---
            if is_verified:
                full_tutorial_markdown += "\n\n" + draft_content
                # Keep the last paragraph for context chaining
                previous_context = draft_content[-300:].replace("\n", " ")
            else:
                print(f"CRITICAL WARNING: Section {section['n']} failed validation. Appending best effort.")
                full_tutorial_markdown += "\n\n" + draft_content
        ## dealing with helper functions rather than main function!
        else:
            print(f"\n=== Processing Section {section['n']}: {section['title']} ===")
            
            # --- A. Determine Mode (Theory vs Code) ---
            has_code = section.get('code') is not None
            for function_name in final_eval_function_lists:
                if function_name  in  [
            "load_and_preprocess_data",
            "forward_operator", 
            "run_inversion", 
            "evaluate_results"
        ]:
                    continue
                else:
                    function_code = load_code_from_file(os.path.join(eval_working_folder, f"agent_{function_name}.py"))
                attempts = 0
                max_attempts = 3 if has_code else 1 # No need to loop theory sections
                is_verified = False

                
                while attempts < max_attempts and not is_verified:
                    
                    # --- B. Construct the Dynamic Prompt ---
                    if has_code and attempts == 0:
                        function_count = function_code.count("def ")
                        # MODE 1: CODING SECTION (Complex Structure)
                        if function_count > 1:
                        # --- MODE A: COMPLEX / MULTI-FUNCTION ---
                        # Use the hierarchy prompt you just designed
                            structure_instructions = """
                            The code contains several functions.
                            You Must LIST OUT EVERY FUNCTION!
                            Structure Part A (Engineer's View) with two specific subsections:
                            1. **Subsection 1: Architecture Diagram:** Explain the data flow between different functions. Explicitly distinguish between "Static Pre-computation" (Factory) and "Dynamic Runtime" (Forward Pass).
                            2. **Subsection 2: Function-by-Function Logic:** Explain inputs/outputs for every function individually.
                            - Write a step-by-step numbered list mapping the inputs to the outputs.
                            - Explain the logic within the functions clearly.
                            
                            STRICT RULE: Be specific about how functions pass data to each other (e.g., "Function A returns indices used by Function B").
                            """
                        else:
                            # --- MODE B: SIMPLE / SINGLE-FUNCTION ---
                            # Use the linear prompt (better for Data Loading / Metrics)
                            structure_instructions = """
                            The code only contain one function.
                            Structure Part A(Engineer's View) as a linear **Implementation Blueprint**:
                            - Write a step-by-step numbered list mapping the inputs to the outputs.
                            - Explain the logic within the single function clearly.
                            
                            STRICT RULE: Be specific about variable names logic so a coder could reconstruct it.
                            """


                        instructions = f"""
                        You are writing a subsection for explaining the function {function_name}.
                        Structure this subsection with exactly three parts:
                        1. **Part A: The Engineer's View** (Step-by-step implementation blueprint, easy to reproduce the code based on this content)
                        2. **Part B: The Implementation** (Full code block)

                        {structure_instructions}
                        
                        STRICT RULE: In Part A, be specific about variable names logic so a coder could reconstruct it.
                        """
                        code_context = f"PROVIDED CODE:\n{function_code}"
                        prompt = f"""
                        You are writing Section {section['n']}: "{section['title']}" of a scientific tutorial.
                        
                        CONTEXT FROM PREVIOUS SECTION:
                        "{previous_context}"
                        
                        Start immediately with Section {section['n']}. Connect it to the previous context.
                        
                        {instructions}
                        
                        {code_context}
                        """
                    elif has_code and attempts > 0:
                        function_count = section['code'].count("def ")
                        # MODE 1: CODING SECTION (Complex Structure)
                        if function_count > 1:
                        # --- MODE A: COMPLEX / MULTI-FUNCTION ---
                        # Use the hierarchy prompt you just designed
                            structure_instructions = """
                            The code contains several functions.
                            Structure Part A (Engineer's View) with two specific subsections:
                            1. **Subsection 1: Architecture Diagram:** Explain the data flow between different functions. Explicitly distinguish between "Static Pre-computation" (Factory) and "Dynamic Runtime" (Forward Pass).
                            2. **Subsection 2: Function-by-Function Logic:** Explain inputs/outputs for every function individually.
                            - Write a step-by-step numbered list mapping the inputs to the outputs.
                            - Explain the logic within the functions clearly.
                            
                            You Must LIST OUT EVERY FUNCTION!
                            STRICT RULE: Be specific about how functions pass data to each other (e.g., "Function A returns indices used by Function B"). 
                            """
                        else:
                            # --- MODE B: SIMPLE / SINGLE-FUNCTION ---
                            # Use the linear prompt (better for Data Loading / Metrics)
                            structure_instructions = """
                            The code only contain one function.
                            Structure PartA (Engineer's View) as a linear **Implementation Blueprint**:
                            - Write a step-by-step numbered list mapping the inputs to the outputs.
                            - Explain the logic within the single function clearly.
                            
                            """
                        instructions = f"""
                        You are writing a subsection for explaining the function {function_name}.
                        Structure this subsection with exactly three parts:
                        1. **Part A: The Engineer's View** (Step-by-step implementation blueprint, easy to reproduce the code based on this content.)
                        2. **Part B: The Implementation** (Full code block)

                        {structure_instructions}
                        
                        STRICT RULE: In Part A, be specific about variable names logic so a coder could reconstruct it.
                        """
                        code_context = f"PROVIDED CODE:\n{section['code']}"
                        prompt = f"""
                        You are writing Section {section['n']}: "{section['title']}" of a scientific tutorial.
                        
                        CONTEXT FROM PREVIOUS SECTION:
                        "{previous_context}"
                        
                        Start immediately with Section {section['n']}. Connect it to the previous context.
                        
                        {instructions}
                        
                        {code_context}

                        And by following your previous Part B: The Engineer's View, 
                        {part_b_text}

                        the coder reproduce the code:
                        {recon_code}

                        Analyse the difference between the reference code and the reproduced code, adding more information to your previous Part B or revising it to make its content be more clear to make the coder understand. 
                        """
                    # print("prompt", prompt)
                    
                    # --- C. Call Writer LLM ---
                    response = writer_client.chat.completions.create(
                        model=writer_model,
                        messages=[
                            {"role": "system", "content": f"Reference Paper Context: {paper_text}"},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=0
                    )
                    draft_content = response.choices[0].message.content
                    # print("draft_content", draft_content)
                    
                    # --- D. Validation Step (Only if has_code) ---
                    if has_code:
                        # 1. Robust Regex to find Part B content
                        # Look for "Part B", followed by "Engineer's View", allow for ###, **, or plain text
                        part_b_pattern = r"(?:###|\*\*|##)?\s*Part A:? The Engineer's View.*?\n(.*?)(?=(?:###|\*\*|##)?\s*Part C|# === Full)"
                        
                        match = re.search(part_b_pattern, draft_content, re.DOTALL | re.IGNORECASE)
                        
                        if match:
                            part_b_text = match.group(1).strip()
                            
                            # Run the Cycle Consistency Check
                            status, hint_for_tutorial, recon_code  = validate_section_clarity_by_eval_code(part_b_text, verified_client,  verified_coder, eval_working_folder,section['title'], function_name = function_name)
                            print(f"  Attempt {attempts+1}: ")
                            
                            if  status == "success": 
                                is_verified = True
                                print("  -> PASSED.")
                            else:
                                print(f"  -> FAILED. Explanation too vague. The reason is {hint_for_tutorial}. Regenerating...")
                                attempts += 1
                                continue 
                        else:
                            print("  -> FAILED. Formatting error (Could not regex match 'Part B'). Regenerating...")
                            # Print preview to debug what the model actually wrote
                            print(f"DEBUG PREVIEW: {draft_content[:200]}...") 
                            attempts += 1
                            continue
                    else:
                        # Theory sections are automatically accepted
                        is_verified = True

                # --- E. Save and Continue ---
                if is_verified:
                    full_tutorial_markdown += "\n\n" + draft_content
                    # Keep the last paragraph for context chaining
                    previous_context = draft_content[-300:].replace("\n", " ")
                else:
                    print(f"CRITICAL WARNING: Section {section['n']} failed validation. Appending best effort.")
                    full_tutorial_markdown += "\n\n" + draft_content

    return full_tutorial_markdown

def tutorial_write_and_verified(paper_path, code_path, config, output_dir, tutorial_name, final_eval_function_lists, eval_working_folder):
    with open(paper_path, 'r', encoding='utf8') as f:
        md = f.read()
    ## preparing the client
    writer_client = OpenAI(api_key=config['llm']["writer"]['api_key'], base_url=config['llm']["writer"]['base_url'])
    coder_client = OpenAI(api_key=config['llm']["verified_coder"]['api_key'], base_url = config['llm']["verified_coder"]['base_url'])
    embedding_client = OpenAI(api_key=config['llm']["embedding_model"]['api_key'], base_url = config['llm']["embedding_model"]['base_url'])
    ## preparing the code context
    gt_save_path =  os.path.join(eval_working_folder, "gt_load_and_preprocess_data.py")
    if os.path.exists(gt_save_path):
        code_preprocessing = load_code_from_file(os.path.join(eval_working_folder, "gt_load_and_preprocess_data.py"))
    else: 
        code_preprocessing = load_code_from_file(os.path.join(eval_working_folder, "agent_load_and_preprocess_data.py"))
    # all_function_preprocessing = analyze_code_structure(os.path.join(eval_working_folder, "agent_load_and_preprocess_data.py"))


    gt_save_path = os.path.join(eval_working_folder, "gt_forward_operator.py")
    if os.path.exists(gt_save_path):
        code_forward_op = load_code_from_file(os.path.join(eval_working_folder, "gt_forward_operator.py"))
    else:
        code_forward_op = load_code_from_file(os.path.join(eval_working_folder, "agent_forward_operator.py"))
    # all_function_forward_op = analyze_code_structure(os.path.join(eval_working_folder, "agent_forward_operator.py"))

    gt_save_path = os.path.join(eval_working_folder, "gt_run_inversion.py")
    if os.path.exists(gt_save_path):
        code_inversion = load_code_from_file(os.path.join(eval_working_folder, "gt_run_inversion.py"))
    else:
        code_inversion = load_code_from_file(os.path.join(eval_working_folder, "agent_run_inversion.py"))
    # all_function_inversion = analyze_code_structure(os.path.join(eval_working_folder, "agent_run_inversion.py"))
    gt_save_path = os.path.join(eval_working_folder, "gt_evaluate_results.py")
    if os.path.exists(gt_save_path):
        code_metrics = load_code_from_file(os.path.join(eval_working_folder, "gt_evaluate_results.py"))
    else:
        code_metrics = load_code_from_file(os.path.join(eval_working_folder, "agent_evaluate_results.py"))
    # all_function_metrics = analyze_code_structure(os.path.join(eval_working_folder, "agent_evaluate_results.py"))
    # all_sub_function = {}
    # all_sub_function["all_function_preprocessing"] = all_function_preprocessing
    # all_sub_function["all_function_forward_op"] = all_function_forward_op
    # all_sub_function["all_function_inversion"] = all_function_inversion
    # all_sub_function["all_function_metrics"] = all_function_metrics
    

    sections_config = [
    # {"n": 1, "title": "Task Background and Paper Contributions",       "code": None},
    # {"n": 2, "title": "Observation Data Introduction and Acquisition Methods",     "code": None},
    # {"n": 3, "title": "Detailed Explanation of the Physical Process",  "code": None},
    
    # {"n": 4, "title": "Data Preprocessing",                            "code": code_preprocessing},
    {"n": 5, "title": "Forward Operator Implementation",               "code": code_forward_op},
    {"n": 6, "title": "Core Loop of Inverse Algorithm (Focus!)",       "code": code_inversion},
    {"n": 7, "title": "Definition and Implementation of Evaluation Metrics", "code": code_metrics},
    {"n": 8, "title": "Other helper function", "code": True},
]
    full_tutorial = generate_verified_tutorial(writer_client, coder_client ,sections_config, md, config['llm']["writer"]["model"], config['llm']["verified_coder"]["model"],final_eval_function_lists, eval_working_folder)
    tutorial_path = os.path.join(output_dir, f'tutorial_{tutorial_name}.md')
    with open(tutorial_path, 'w') as f:
        f.write(full_tutorial)
    return tutorial_path



