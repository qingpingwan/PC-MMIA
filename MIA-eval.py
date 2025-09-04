import os
import json
import argparse
import numpy as np
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration
import torch
import torchvision.transforms as transforms


def parse_args():
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(description="Process Llava model with input JSON and optional Gaussian noise.")

    parser.add_argument(
        "--model_id_index", type=int, default=0,
        help="The model ID index in the predefined model list (0 corresponds to llava-1.5-7b-hf)."
    )
    parser.add_argument(
        "--device", type=int, default=0,
        help="CUDA device ID to load the model on (e.g., 0, 1, 2...)."
    )
    parser.add_argument(
        "--use_gaussian_noise", action="store_true",
        help="If used, Gaussian noise will be applied to images."
    )
    parser.add_argument(
        "--input_json_id", type=int, default=0,
        help="Path id to the input JSON file containing data."
    )
    parser.add_argument(
        "--std", type=float, default=0.1, 
        help="Standard deviation for Gaussian noise."
    )

    return parser.parse_args()


def add_gaussian_noise(image, mean=0.0, std=0.1):  
    """
    Add Gaussian noise to the input image.
    """
    img_array = np.array(image).astype(np.float32) / 255.0  # Scale to [0, 1]
    noise = np.random.normal(mean, std, img_array.shape)   # Generate Gaussian noise
    noisy_img_array = np.clip(img_array + noise, 0.0, 1.0) # Add noise and clip to [0, 1]
    noisy_img = Image.fromarray((noisy_img_array * 255).astype(np.uint8))
    return noisy_img


def messages_to_formatted_string(data):
    """
    Convert messages to formatted string form.
    """
    messages = data.get("messages", [])
    result = []
    for i, msg in enumerate(messages):
        role = msg.get("role", "").upper()
        content = msg.get("content", "")
        if role == "USER":
            result.append(f"USER: {content} ASSISTANT:")
        elif role == "ASSISTANT":
            result.append(f"{content}")
    return " ".join(result)


def process_data_item(model, processor, item, use_gaussian_noise, device, std):
    """
    Process a single data item.
    """
    item_id = item.get("id", None)
    raw_image = Image.open(item["images"][0])

    # Optionally add Gaussian noise to the image
    if use_gaussian_noise:
        raw_image = add_gaussian_noise(raw_image, mean=0.0, std=std) 

    prompt = messages_to_formatted_string(item)
    inputs = processor(images=raw_image, text=prompt, return_tensors='pt').to(device, torch.float16)

    # Get Assistant's output content
    assistant_output = item["messages"][-1]["content"]
    assistant_token_ids = processor(text=assistant_output, return_tensors='pt')['input_ids'][0]
    num_assistant_tokens = len(assistant_token_ids)

    # Inference and obtain logits
    with torch.no_grad():
        output = model(**inputs, output_hidden_states=True, return_dict=True)
        logits = output.logits

    # Extract input token IDs
    input_tokens = inputs['input_ids'][0]

    # Store candidate information for all tokens
    input_token_candidates = []
    for i, token_id in enumerate(input_tokens):
        current_token_id = token_id.item()
        next_logits = logits[0, i - 1]
        softmax_probs = torch.softmax(next_logits, dim=-1)
        prob = softmax_probs[current_token_id].item()
        input_token_candidates.append({
            "input_token_id": current_token_id,
            "input_token": processor.decode([current_token_id]),
            "probability": prob
        })

    # Extract the Assistant part
    assistant_token_candidates = input_token_candidates[-num_assistant_tokens + 1:]


    # # Filter to retain only the first token of each word
    # # Tokenizer helper function: obtain text tokens from Assistant token ids
    # assistant_token_ids = [candidate["input_token_id"] for candidate in assistant_token_candidates]
    # token_texts = processor.tokenizer.convert_ids_to_tokens(assistant_token_ids)  # Obtain text for all tokens
    # first_token_mask = [not token.startswith("▁") for token in token_texts]  # Mark which tokens are word beginnings

    # filtered_tokens = []
    # for i, candidate in enumerate(assistant_token_candidates):
    #     if first_token_mask[i]:  # Discard tokens that are not word beginnings
    #         continue
    #     filtered_tokens.append(candidate)

    # # Return result
    # return {
    #     "id": item_id,
    #     "assistant_tokens": filtered_tokens  # Return filtered tokens
    # }


    return {
        "id": item_id,
        "assistant_tokens": assistant_token_candidates  # Return filtered tokens
    }

def main():
    # Parse run parameters
    args = parse_args()

    # Predefined model list
    model_list = [
        "/gfshome/MLLM_Tuning/outputs_data/llava1_5-7b/full/member_1",
        # Other model paths can be added to the list...
    ]

    data_list = [
        "/gfshome/MLLM_Tuning/Process_tuning/NoCaps_member.json",
        "/gfshome/MLLM_Tuning/Process_tuning/NoCaps_nonmember.json",
        "/gfshome/MLLM_Tuning/Process_tuning/flickr_member.json",
        "/gfshome/MLLM_Tuning/Process_tuning/flickr_nonmemeber.json",
        "/gfshome/MLLM_Tuning/Process_tuning/pixmo_member.json",
        "/gfshome/MLLM_Tuning/Process_tuning/pixmo_nomember.json",
        # Other model paths can be added to the list...
    ]
    
    
    # Get model_id
    model_id = model_list[args.model_id_index]
    data_file = data_list[args.input_json_id]

    # Load the model and processor
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        low_cpu_mem_usage=True
    ).to(args.device)

    processor = AutoProcessor.from_pretrained(model_id)

    # Load input JSON file
    with open(data_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Data processing
    results = []
    for i, item in enumerate(data):
        # Add ID to each data item
        item["id"] = i
        result = process_data_item(model, processor, item, args.use_gaussian_noise, args.device, args.std)  
        results.append(result)

    # Construct output file name
    noise_suffix = "_gaussian" if args.use_gaussian_noise else "_clean"
    output_file_name = f"llava_model{args.model_id_index}{noise_suffix}_data{args.input_json_id}_{args.std}.json"
    results_dir = "./results/"
    os.makedirs(results_dir, exist_ok=True)
    output_file_path = os.path.join(results_dir, output_file_name)

    # Save results to JSON file
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\nResults have been saved to {output_file_path}")


if __name__ == "__main__":
    main()
