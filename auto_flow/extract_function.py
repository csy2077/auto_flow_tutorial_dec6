import ast
import builtins
import os

from pydantic_core.core_schema import TaggedUnionSchema
class DependencyExtractor:
    def __init__(self, source_code):
        self.tree = ast.parse(source_code)
        self.source_lines = source_code.splitlines()
        
        # Maps to store definitions
        self.definitions = {} # {name: ast_node}
        self.imports = []     # List of import nodes
        self.constants = {}   # Global assignments
        
        # Build the index of the file
        self._index_file()
        
        self.collected_definitions = set()
        self.collected_imports = set()
        self.visited = set()

    def _index_file(self):
        """Scans the file to locate all functions, classes, and imports."""
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.definitions[node.name] = node
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imports.append(node)
            elif isinstance(node, ast.Assign):
                # heuristic for global constants
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.constants[target.id] = node

    def get_dependencies(self, target_name):
        """Recursively finds dependencies for a given function/class name."""
        if target_name in self.visited:
            return
        self.visited.add(target_name)

        # 1. Check if it's a defined function/class
        if target_name in self.definitions:
            self.collected_definitions.add(target_name)
            node = self.definitions[target_name]
            self._scan_node_for_usage(node)
        
        # 2. Check if it's a global constant/variable
        elif target_name in self.constants:
            # We treat constants as definitions to extract
            self.collected_definitions.add(target_name) 
            # Constants usually don't have further dependencies, but we could scan them
            
        # 3. Check if it's an import (Basic string matching on imports)
        # AST import handling is tricky, so we scan imports to see if they provide this name
        else:
            self._check_imports(target_name)

    def _scan_node_for_usage(self, node):
        """Scans a function/class body to see what OTHER names it uses."""
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                name = child.id
                if name not in dir(builtins): # Ignore print, len, etc.
                    self.get_dependencies(name)
            # Handle decorators
            if isinstance(child, (ast.FunctionDef, ast.ClassDef)):
                for decorator in child.decorator_list:
                    if isinstance(decorator, ast.Name):
                        self.get_dependencies(decorator.id)
                    elif isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name):
                        self.get_dependencies(decorator.func.id)

    def _check_imports(self, name):
        """Checks if a name comes from an import statement."""
        for node in self.imports:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname == name or alias.name == name:
                        self.collected_imports.add(node)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == name or alias.asname == name:
                        self.collected_imports.add(node)
                    # Handle 'from module import *' - very hard to trace statically
                    # so we act conservatively:
                    if alias.name == '*': 
                        self.collected_imports.add(node)

    def generate_code(self):
        """Reconstructs the code from collected nodes."""
        output = []
        
        # 1. Add Imports
        # Sort by line number to keep original order roughly
        sorted_imports = sorted(list(self.collected_imports), key=lambda x: x.lineno)
        for node in sorted_imports:
            output.append(ast.get_source_segment("\n".join(self.source_lines), node))
        
        output.append("\n\n# --- Extracted Dependencies ---\n")

        # 2. Add Definitions (Classes/Functions)
        # We try to respect file order to avoid "defined before used" issues
        sorted_defs = sorted(
            [self.definitions[k] for k in self.collected_definitions if k in self.definitions] +
            [self.constants[k] for k in self.collected_definitions if k in self.constants],
            key=lambda x: x.lineno
        )

        for node in sorted_defs:
            segment = ast.get_source_segment("\n".join(self.source_lines), node)
            output.append(segment)
            output.append("") # Add spacing

        return "\n".join(output)

# ==========================================
# USAGE
# ==========================================
if __name__ == "__main__":
    # CONFIGURATION
    SOURCE_FILE = "/fs-computility-new/UPDZ02_sunhe/shared/auto_tutorial_flow/auto_flow/history_clean_up_code_claude2/attempt_1.py"  # <--- REPLACE THIS with your file name
    TARGET_FUNC = "evaluate_results"   # <--- The function you want to grab
    OUTPUT_FOLDER = "./function_extract/"
    OUTPUT_FILE = f"{TARGET_FUNC}.py"
    os.makedirs(OUTPUT_FOLDER, exist_ok =True)
    output_path = os.path.join(OUTPUT_FOLDER, OUTPUT_FILE)
    try:
        with open(SOURCE_FILE, "r", encoding="utf-8") as f:
            code = f.read()

        extractor = DependencyExtractor(code)
        extractor.get_dependencies(TARGET_FUNC)
        
        new_code = extractor.generate_code()
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(new_code)
            
        print(f"Successfully extracted '{TARGET_FUNC}' and its dependencies to {OUTPUT_FILE}")
        
    except FileNotFoundError:
        print(f"Error: Could not find file '{SOURCE_FILE}'")
    except Exception as e:
        print(f"An error occurred: {e}")
def auto_extract_4_functions(source_file, output_folder):
    SOURCE_FILE = source_file
    OUTPUT_FOLDER = output_folder
    os.makedirs(OUTPUT_FOLDER, exist_ok =True)
    for TARGET_FUNC in ["load_and_preprocess_data", "forward_operator", "run_inversion","evaluate_results" ]:
        OUTPUT_FILE = f"{TARGET_FUNC}.py"
        output_path = os.path.join(OUTPUT_FOLDER, OUTPUT_FILE)
        try:
            with open(SOURCE_FILE, "r", encoding="utf-8") as f:
                code = f.read()

            extractor = DependencyExtractor(code)
            extractor.get_dependencies(TARGET_FUNC)
            
            new_code = extractor.generate_code()
            
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(new_code)
                
            print(f"Successfully extracted '{TARGET_FUNC}' and its dependencies to {OUTPUT_FILE}")
            
        except FileNotFoundError:
            print(f"Error: Could not find file '{SOURCE_FILE}'")
        except Exception as e:
            print(f"An error occurred: {e}")
