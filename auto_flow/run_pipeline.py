import argparse
import os
import sys
import yaml
# from extract_pdf import extract_pdf_to_md
from clean_up_code import clean_up
from refactor_code import refactor_all_code
from tutorial_writer_csy_2 import tutorial_write_and_verified
from extract_function import auto_extract_4_functions

# from critic import run_critic

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', default=None, help='Path to PDF')
    parser.add_argument('--paper_md', default=None, help='Path to paper md')
    parser.add_argument('--output_dir', default='output/', help='Output directory')
    parser.add_argument('--command', required = True, help='the command to run the code, might contain some parameters info')
    parser.add_argument('--code',required=True,help='Path to Code')
    parser.add_argument("--working_folder", required=True, help = "the working folder to test the clean_up_code")
    parser.add_argument("--working_folder_file", required=True, help = "the working file in the working folder to write in the clean up code")
    parser.add_argument("--saving_folder", required=True, help = "the folder to contain all the historical clean-up code")
    # parser.add_argument("--eval_working_folder", required=True, help = "the folder to run the eval code")
    parser.add_argument("--tutorial_name", required=True, help = "the name of the written tutorial")
    parser.add_argument("--function_folder", required=True, help = "the folder contains the seperated functions: load_and_preprocess_data, forward_operator...")
    args = parser.parse_args()

    os.makedirs(args.saving_folder, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    config = yaml.safe_load(open('config.yaml'))


    
        # Step 1: PDF to MD
        # if args.paper_md == None:
        #     md_path = extract_pdf_to_md(args.pdf)
        # else:
    md_path = args.paper_md

        # Step 2: Code seperating
    # refactored_path = clean_up(args.code, args.command,config, args.output_dir, args.working_folder, args.working_folder_file, args.saving_folder)
    # assert 1==0
        # step 2.6: eval function producing: using testify command

    # unitest2.py
        # step 2.7: using true command
    # unitest3.py

    # final_eval_function_lists = unitest3
        # Step 3: Tutorial writer
    #
    eval_working_folder = "/fs-computility-new/UPDZ02_sunhe/shared/DPI/DPItorch/"
    final_eval_function_lists = ['Loss_angle_diff', 'Loss_logca_diff2', 'Loss_vis_diff', 'Loss_logamp_diff', 'Loss_l1', 'Loss_TSV', 'Loss_flux', 'Loss_center', 'Loss_cross_entropy', 'torch_complex_mul', 'get_rmse_numpy', 'Order_inverse', 'Obs_params_torch', 'load_and_preprocess_data', 'forward_operator', 'run_inversion', 'evaluate_results']
    tutorial_path = tutorial_write_and_verified(md_path, args.function_folder, config, args.output_dir, args.tutorial_name, final_eval_function_lists, eval_working_folder)
    print(f"finish tutorial: {tutorial_path}")
        # # Step 4: Critic
        # critic_report = ""
        # critic_report = run_critic(tutorial_path, args.pdf, config, args.output_dir)

    # print(f"Pipeline complete. Tutorial: {tutorial_path}, Critic: {critic_report}")
    # except Exception as e:
    #     print(f"Error in pipeline: {e}")

if __name__ == "__main__":
    main()