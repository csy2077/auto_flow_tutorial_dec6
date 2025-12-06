# refactor_code.py
import json
import os

from openai import OpenAI
import subprocess
import re

def get_full_response(client, model, messages, max_loops=5):
    """
    detects truncation and automatically asks the model to continue.
    """
    full_content = ""
    current_messages = list(messages)
    
    for _ in range(max_loops):
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=current_messages
        )
        
        content = response.choices[0].message.content
        finish_reason = response.choices[0].finish_reason
        
        full_content += content
        
        if finish_reason != 'length':
            # Job done, natural stop
            return full_content
            
        # If truncated, prepare context for the next loop
        print(f"  -> Output truncated at {len(full_content)} chars. Requesting continuation...")
        
        # Crucial: Add the PARTIAL assistant response to history so it knows where it left off
        current_messages.append({"role": "assistant", "content": content})
        # Ask it to continue
        current_messages.append({"role": "user", "content": "You stopped because of the length limit. Continue exactly where you left off. Do not repeat code."})
    
    print("Warning: Max continuation loops reached. Code might still be incomplete.")
    return full_content
def _extract_code_from_markdown(text: str) -> str:
        """
        Extract code from markdown code blocks in the response.
        
        Args:
            text: The text containing possible markdown code blocks
            
        Returns:
            The extracted code as a string, or empty string if no code blocks found
        """
        # Look for Python code blocks (```python ... ```)
        python_pattern = r"```python\s*([\s\S]*?)\s*```"
        python_matches = re.findall(python_pattern, text)
        
        if python_matches:
            # Join all Python code blocks
            return "\n\n".join(python_matches)
        
        # If no Python blocks found, look for generic code blocks (``` ... ```)
        generic_pattern = r"```\s*([\s\S]*?)\s*```"
        generic_matches = re.findall(generic_pattern, text)
        
        if generic_matches:
            # Join all generic code blocks
            return "\n\n".join(generic_matches)
        
        # No code blocks found
        return ""
def clean_up(clean_md_path: str, command: str, config: dict, output_dir: str, working_folder: str, working_folder_file: str, saving_folder: str) -> str:
    """
    终极版：直接从 Markdown 提取所有代码 → 一次性四轮并行重构 → 保证零重复
    """
    # 1. 提取所有 python 代码块并拼接（顺序保留）
    import re
    with open(clean_md_path, 'r', encoding='utf8') as f:
        md = f.read()
    
    code_blocks = re.findall(r'```python\s*\n(.*?)\n```', md, re.DOTALL)
    full_code = "\n\n# === Next code block ===\n\n".join(
        f"# Block {i+1} (lines {block.count(chr(10))+1}):\n{block}"
        for i, block in enumerate(code_blocks)
    )
    
    
    if not full_code.strip():
        raise ValueError("No Python code found in paper")
    client = OpenAI(api_key=config['llm']["code"]['api_key'],base_url=config['llm']["code"]['base_url'])
    model = config['llm']["code"]['model']
    os.makedirs(os.path.join(output_dir, "results"), exist_ok=True)

    clean_up_code = {}
    clean_up_step = 0
    while clean_up_step <= 10:
        if clean_up_step == 0:
            msgs = [
            {"role": "system", "content": config['prompts']["clean_up_code"].format(full_code=full_code, command=command)},
            {"role": "user", "content": "You **must** return the clean up and completed python code, contain _name__ == main to launch the whole code"}
        ]
        # elif clean_up_step >= 0 and exec_result.returncode != 0:
        else:
            msgs = [
                {"role": "system", "content": config['prompts']["clean_up_code"].format(full_code=full_code, command=command)},
                {"role": "user", "content": f"The previous code {code} had error: {exec_result.stderr}. Fix it and return the full code, contain _name__ == main to launch the whole code."}
            ]
        # else:
        #     msgs = [
        #         {"role": "system", "content": config['prompts']["clean_up_code"].format(full_code=full_code, command=command)},
        #         {"role": "user", "content": f"The previous clean up code {code} is runnable, check this code again and exam whether it fullfil all the requirements. If it fullfil all the requirements, just return the code, if not, return the revise code."}
        #     ]
        # Get the stitched response
        raw_response = get_full_response(client, model, msgs)
        # print("response", response)
        code = _extract_code_from_markdown(raw_response)
        clean_up_code["code"] = code
        print(code)
        # 保存
        output_path = os.path.join(output_dir, "refactored_code.json")

        attempt_filename = f"attempt_{clean_up_step}.py"
        with open(os.path.join(saving_folder, attempt_filename), 'w', encoding='utf-8') as f:
            f.write(code)
        output_path_py = os.path.join(saving_folder, attempt_filename)
        with open(output_path, 'w', encoding='utf8') as f:
            json.dump(clean_up_code, f, indent=2, ensure_ascii=False)

        # testing
        with open(working_folder_file, 'w', encoding='utf-8') as f:
                    f.write(code)
        exec_result = subprocess.run(command,
                                    timeout=30000,
                                    capture_output=True,
                                    text=True,
                                    encoding='utf-8',
                                    shell=True,
                                    cwd = working_folder,
                                    )
        # 1. Check if the script itself crashed (e.g., syntax error, module not found)
        # The traceback for this will be in stderr.
        if exec_result.returncode != 0:
            # print("\n--- error1: wrong running code STDERR (Error Traceback) ---")
            # print(exec_result.stdout)
            print(f"failed clean up! error: {exec_result.stderr}")


        # 2. Check if the tests passed
        # We look for the specific success message in the standard output.
        else:
            print("success!")
            break
        clean_up_step += 1

    return output_path_py