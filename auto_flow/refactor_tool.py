import ast
import os
import shutil
import sys
import argparse
class CodeAnalyzer(ast.NodeVisitor):
    def __init__(self, source_code):
        self.source_code = source_code.splitlines()
        self.functions = {}  # name -> {source, calls, line_no}
        self.imports = []    # List of import strings
        self.defined_funcs = set()

    def visit_Import(self, node):
        self.imports.append(self._get_segment(node))
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        self.imports.append(self._get_segment(node))
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self.defined_funcs.add(node.name)
        
        # Find calls made inside this function
        called_funcs = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    called_funcs.add(child.func.id)
        
        self.functions[node.name] = {
            'source': self._get_segment(node),
            'calls': called_funcs,
            'node': node
        }

    def _get_segment(self, node):
        # Extract exact source code including decorators
        start = node.lineno - 1
        end = node.end_lineno
        return "\n".join(self.source_code[start:end])

def topological_sort(functions, all_defined_names):
    """
    Sort functions so leaves (no dependencies) come first.
    Returns: List of (func_name, set_of_direct_dependencies)
    """
    # 1. Filter calls to only include calls to functions defined in this file
    graph = {}
    for name, data in functions.items():
        local_deps = data['calls'].intersection(all_defined_names)
        # remove self-recursion from dependencies to avoid infinite loops
        if name in local_deps:
            local_deps.remove(name)
        graph[name] = local_deps

    # 2. Sort
    sorted_funcs = []
    visited = set()
    
    while len(visited) < len(functions):
        progress = False
        for name, deps in graph.items():
            if name not in visited:
                # If all dependencies are already visited, we can process this one
                if deps.issubset(visited):
                    sorted_funcs.append((name, deps))
                    visited.add(name)
                    progress = True
        
        if not progress:
            # Cycle detected or complex dependency. Force remaining.
            remaining = set(functions.keys()) - visited
            print(f"Warning: Cyclic dependency or complexity detected in: {remaining}")
            for name in remaining:
                sorted_funcs.append((name, graph[name]))
                visited.add(name)
            break
            
    return sorted_funcs

def get_recursive_dependencies(func_name, functions_map, all_defined_names, accumulated_deps=None):
    """
    Recursively find all dependencies (direct and indirect) for a function.
    """
    if accumulated_deps is None:
        accumulated_deps = set()

    # Get direct dependencies that are actually defined in this file
    direct_calls = functions_map[func_name]['calls'].intersection(all_defined_names)
    
    for dep in direct_calls:
        if dep != func_name and dep not in accumulated_deps:
            accumulated_deps.add(dep)
            # Recursively find dependencies of this dependency
            get_recursive_dependencies(dep, functions_map, all_defined_names, accumulated_deps)
            
    return accumulated_deps

def generate_snippets(input_file, output_dir):
    with open(input_file, 'r') as f:
        source = f.read()

    analyzer = CodeAnalyzer(source)
    tree = ast.parse(source)
    analyzer.visit(tree)

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    # We need the sorted order to ensure Helper functions are written 
    # in the correct order (e.g., A needs B, B needs C -> write C, then B, then A)
    sorted_order = topological_sort(analyzer.functions, analyzer.defined_funcs)
    sorted_names_list = [name for name, _ in sorted_order]

    print(f"--- Processing {len(sorted_order)} functions ---")

    for i, (func_name, _) in enumerate(sorted_order):
        filename = f"{output_dir}/{func_name}.py"
        content = []
        
        # 1. Identify all recursive dependencies for this specific function
        required_helpers = get_recursive_dependencies(func_name, analyzer.functions, analyzer.defined_funcs)
        
        # 2. Add Global Imports
        content.append("# --- Global Imports ---")
        content.extend(analyzer.imports)
        content.append("\n")

        # 3. Add Helper Functions (Source Code)
        # We iterate through the MASTER SORTED LIST.
        # If a function in the master list is required by the current function, we write it.
        # This guarantees the helpers are written in valid dependency order.
        if required_helpers:
            content.append("# --- Helper Functions ---")
            for potential_helper in sorted_names_list:
                if potential_helper in required_helpers:
                    content.append(analyzer.functions[potential_helper]['source'])
                    content.append("") # Empty line between helpers
            content.append("\n")

        # 4. Add The Main Target Function
        content.append("# --- The Function ---")
        content.append(analyzer.functions[func_name]['source'])
        content.append("\n")

        # 5. Add Main Execution Block
        # content.append("# --- Main Execution (Auto-Generated) ---")
        # content.append('if __name__ == "__main__":')
        # content.append(f'    print("Running self-contained snippet: {func_name}")')
        # content.append(f'    # TODO: Add mock inputs for {func_name} here')
        # content.append(f'    # result = {func_name}(...)')
        # content.append(f'    pass')

        with open(filename, 'w') as out:
            out.write("\n".join(content))
        
        print(f"[{i+1}/{len(sorted_order)}] Generated {filename} (Included {len(required_helpers)} helpers)")


if __name__ == "__main__":
    # USAGE: python refactor_tool.py <your_file.py>
    parser = argparse.ArgumentParser()
    parser.add_argument('--target_file', default=None, help='target_file to do the fingrained subfunction')
    parser.add_argument("--out_folder", required=True, help = "the folder to contain all the sub functions")
    args = parser.parse_args()
    # if len(sys.argv) < 2:
    #     print("Please provide the python file to split.")
    #     print("Usage: python refactor_tool.py my_script.py")
    # else:
    target_file = args.target_file
    out_folder = args.out_folder
    os.makedirs(out_folder, exist_ok=True)
    generate_snippets(target_file, out_folder)
    print(f"\nDone! Check the folder '{out_folder}/' for your split files.")