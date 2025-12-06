import ast
import argparse
def analyze_code_structure(file_path):
    try:
        with open(file_path, "r") as source:
            tree = ast.parse(source.read())
    except FileNotFoundError:
        print(f"Error: Could not find file '{file_path}'")
        return

    print(f"--- Analysis of {file_path} ---\n")

    # 1. Find Standalone (Global) Functions
    print("GLOBAL FUNCTIONS:")
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if functions:
        for func in functions:
            print(f"{func.name}")
    else:
        print("  None")

    # 2. Find Classes and their Methods
    print("\nCLASSES & METHODS:")
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    
    if classes:
        for cls in classes:
            print(f"  class {cls.name}:")
            methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)]
            for method in methods:
                print(f"    - def {method.name}(...)")
            print("") # Empty line between classes
    else:
        print("  None")
    function_names = []
    for func in functions:
            print(f"{func.name}")
            function_names.append(f"{func.name}")
    print(function_names)
    return function_names

# --- usage ---
# Replace 'your_script.py' with the actual name of the file containing your code
if __name__ == "__main__":
    # If you have the code in a file named 'model_code.py':
    parser = argparse.ArgumentParser()
    parser.add_argument('--files_contain_functions', required=True, help='Path to the main function that include multiple subfunctions')
    args = parser.parse_args()
    analyze_code_structure(args.files_contain_functions)