import pickle
import torch
import copy

# Import your working function and the data you typically use
# from your_script import forward_operator, data, args, device 

def generate_golden_data(data, args, device):
    """
    Runs the ground truth operator and saves inputs/outputs to a pickle file.
    """
    print("Generating Golden Data...")
    
    # 1. Prepare Inputs (Move to CPU to ensure portability)
    # We use deepcopy to ensure we don't modify your running variables
    data_cpu = copy.deepcopy(data)
    
    # Ensure nested objects in data are on CPU if they are tensors
    # (Assuming data['simim'] and data['obs'] are ehtim objects, they are usually numpy based, which is fine)
    
    # 2. Run the Ground Truth Forward Operator
    # We keep the original device for execution, then move results to CPU
    ground_truth_op = forward_operator(data, args, device)
    
    # 3. Create a deterministic random image for testing
    npix = data['npix']
    # Create a batch of 1, 1 channel, npix, npix
    test_image_input = torch.randn(1, 1, npix, npix, device=device, dtype=torch.float32)
    
    # 4. Run the inner function (the actual math we want to test)
    func = ground_truth_op['eht_obs_torch']
    
    # Get outputs
    with torch.no_grad():
        vis_torch, vis_amp, cphase, logcamp = func(test_image_input)
    
    # 5. Pack everything into a dictionary (Move tensors to CPU)
    golden_record = {
        "inputs": {
            "data": data_cpu, # Contains obs, simim, npix
            "args": args,     # Contains ttype
        },
        "test_image": test_image_input.cpu(),
        "expected_outputs": {
            "vis_torch": vis_torch.cpu(),
            "vis_amp": vis_amp.cpu(),
            "cphase": cphase.cpu(),
            "logcamp": logcamp.cpu()
        }
    }
    
    # 6. Save to file
    with open("forward_op_test_case.pkl", "wb") as f:
        pickle.dump(golden_record, f)
    
    print("Success! 'forward_op_test_case.pkl' created.")

# === RUN THIS ONCE ===
# generate_golden_data(data, args, device)